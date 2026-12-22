"""Checks of the opening finder, the recovery behaviour, and a short camera-driven stretch."""
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('MUJOCO_GL', 'egl')

from hybnetic_sim.camera_nav import CameraColonScene, NavConfig, Navigator  # noqa: E402
from hybnetic_sim.colon_scene import World  # noqa: E402
from hybnetic_sim.opening import Opening, OpeningFinder  # noqa: E402
from hybnetic_sim.tip_camera import TipView  # noqa: E402


def tunnel(u, v, size=128):
    """Bright near wall fading to dark at (u, v)."""
    y, x = (np.indices((size, size)) + 0.5) / size
    r = np.hypot(x - u, y - v)
    g = np.clip(30 + 260 * r, 0, 200)
    return np.dstack([g, 0.6 * g, 0.5 * g]).astype(np.uint8)


@pytest.mark.parametrize('u,v', [(0.5, 0.5), (0.3, 0.6), (0.7, 0.35)])
def test_finds_the_dark_opening(u, v):
    o = OpeningFinder().find(tunnel(u, v))
    assert o.confidence > 0.7 and math.hypot(o.u - u, o.v - v) < 0.06 and o.exit == 0


def test_wall_in_the_face_is_not_an_opening():
    y, x = np.indices((128, 128)) / 128
    glare = np.clip(255 - 60 * np.hypot(x - 0.5, y - 0.5), 0, 255)
    assert OpeningFinder().find(np.dstack([glare] * 3).astype(np.uint8)).confidence < 0.35
    slit = np.full((128, 128, 3), 180, np.uint8)
    cv2.line(slit, (0, 70), (127, 50), (20, 15, 15), 7)
    assert OpeningFinder().find(slit).confidence < 0.35


def test_daylight_is_seen_as_the_way_out():
    img = tunnel(0.4, 0.5)
    cv2.circle(img, (51, 64), 14, (250, 250, 250), -1)
    o = OpeningFinder().find(img)
    assert o.exit > 0.03 and o.confidence > 0.35 and abs(o.u - 0.4) < 0.05


def test_ray_points_through_the_image_position():
    f, rot = OpeningFinder(fovy=100.0), np.eye(3)
    assert f.ray(Opening(0.5, 0.5, 1, 0), rot) == pytest.approx([0, 0, -1])
    right = f.ray(Opening(1.0, 0.5, 1, 0), rot)
    assert math.degrees(math.atan2(right[0], -right[2])) == pytest.approx(50.0)


class Line:
    """A robot on a straight line along +Z that always goes where it is told."""

    speed = 0.01

    def __init__(self):
        self.s, self.heading, self.time = 0.03, np.array([0.0, 0.0, 1.0]), 0.0
        self.aims, self.goals = [], []

    def way_at(self, s, over=0.010): return np.array([0.0, 0.0, 1.0])
    def turn_to(self, d, share): self.heading = d
    def look(self): return None, None

    def move(self, dt, speed, goal, aim):
        self.time += dt
        self.goals.append(goal)
        if aim is not None:
            self.aims.append(aim)
        self.s += float(np.clip((goal - self.s) if goal is not None else speed * dt, -speed * dt, speed * dt))


class Eye:
    """Sees the opening straight ahead when `when(robot)` is true."""

    def __init__(self, robot, when, ray=(0.0, 0.0, 1.0)): self.robot, self.when, self.d = robot, when, np.array(ray)
    def find(self, image): return Opening(0.5, 0.5, 1.0 if self.when(self.robot) else 0.0, 0.1)
    def ray(self, o, rot): return self.d


def _nav(when, **kw):
    bot = Line()
    nav = Navigator(bot, bot, NavConfig(**kw.pop('cfg', {})), Eye(bot, when, **kw))
    return bot, nav


def test_pulls_back_until_it_sees_the_opening_again():
    bot, nav = _nav(lambda b: b.time < 1.0 or b.time > 2.5)
    modes = [nav.tick() for _ in range(60)]
    assert 'pull back' in modes and modes[-1] == 'follow' and nav.recoveries == 1


def test_looks_around_then_asks_a_person():
    bot, nav = _nav(lambda b: False, cfg=dict(max_tries=2))
    modes = [nav.tick() for _ in range(300)]
    assert 'look around' in modes and modes[-1] == 'ask'
    a = np.array(bot.aims)
    assert np.ptp(a[:, 0]) > 0.8 and np.ptp(a[:, 1]) > 0.8           # it looked to all sides
    s = bot.s
    nav.tick()
    assert bot.s == pytest.approx(s)                                 # and waits there


def test_the_way_back_is_not_followed():
    bot, nav = _nav(lambda b: True, ray=(0.0, 0.0, -1.0))
    for _ in range(5):
        nav.tick()
    assert bot.heading[2] > 0


def test_seeing_an_opening_but_not_moving_is_not_trusted():
    bot, nav = _nav(lambda b: True, cfg=dict(stuck_after=1.0))
    bot.speed = 0.0
    assert 'pull back' in [nav.tick() for _ in range(15)]


def test_drives_a_stretch_without_the_map(monkeypatch):
    """The tube's shape is blocked while the camera driver works, then used once to check the result."""
    rng = np.random.default_rng(0)
    scene = CameraColonScene(World(), rng, lesions=0)
    ph, start = scene.phantom, scene.progress()

    def no(*a, **k): raise AssertionError('the camera driver used the map')
    with monkeypatch.context() as m:
        for name in ('project', 'point_at', 'route_line', '_frame'):
            m.setattr(ph, name, no)
        scene.explore(5.0)
    assert scene.progress() > start + 0.03
    # Handing over to the map-based approach and back keeps working.
    s = scene.progress()
    scene.approach(camera_nav_place(s), 0.005, 0.2)
    assert scene.steer is scene.by_map
    scene.explore(1.0)
    assert scene.steer is scene.by_camera and scene.problem() is None
    scene.close()


def camera_nav_place(s):
    from hybnetic_sim.colon_scene import Place
    return Place(s + 0.02, 0.0, 0.02)


def test_medium_changes_the_picture_only_with_fog_on():
    scene = CameraColonScene(World(), np.random.default_rng(0), lesions=0)
    look = dict(fog_start=0.002, led_intensity=1.0, noise_std=0.0)
    for fog in (True, False):
        scene.camera.fog = fog
        pics = []
        for end in (0.01, 0.2):
            scene.camera.view = TipView(fog_end=end, fog_rgb=(0.0, 0.0, 1.0), **look)
            pics.append(scene.see().astype(int))
        assert (np.abs(pics[0] - pics[1]).mean() > 10) == fog
    scene.close()


def test_plugs_into_the_inspection_loop():
    from types import SimpleNamespace
    from hybnetic_sim.inspect_loop import InspectConfig, Inspector
    scene = CameraColonScene(World(), np.random.default_rng(0), lesions=0)
    start = scene.progress()
    ins = Inspector(scene, SimpleNamespace(detect=lambda image, threshold: []), None, InspectConfig(max_seconds=2.0))
    ins.run()
    assert ins.outcome == 'time limit' and scene.progress() > start + 0.005
    assert scene.steer is scene.by_camera and {r['phase'] for r in ins.log} == {'explore'}
    scene.close()
