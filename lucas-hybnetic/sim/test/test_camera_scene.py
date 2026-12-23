"""The inspection loop in a colon whose shape nobody knows."""
import os

import numpy as np
import pytest

os.environ.setdefault('MUJOCO_GL', 'egl')

from hybnetic_sim.camera_scene import Ring, SeenPlace, UnknownColonScene, nearest_point  # noqa: E402
from hybnetic_sim.colon_scene import World  # noqa: E402
from hybnetic_sim.colon_shapes import random_shape  # noqa: E402
from hybnetic_sim.spotter import Detection  # noqa: E402


def test_views_from_several_positions_correct_a_wrong_first_guess():
    lesion = np.array([0.012, 0.0, 0.040])
    rays = []
    for z in np.linspace(0.0, 0.025, 10):
        c = np.array([0.0, 0.003, z])
        d = (lesion - c) / np.linalg.norm(lesion - c)
        rays.append((c, d, 1.4 * np.linalg.norm(lesion - c)))          # a tube 40% wider than assumed
    assert np.linalg.norm(nearest_point(rays[:1]) - lesion) > 0.012     # one picture: only the guess
    assert np.linalg.norm(nearest_point(rays) - lesion) < 0.002


def test_a_narrowing_is_placed_by_its_nearest_views():
    r = Ring(0.0, 0.0)
    for s, distance in ((0.140, 0.06), (0.125, 0.04), (0.111, 0.015), (0.109, 0.015)):
        r.add(s, distance)
    assert r.s == pytest.approx(0.110, abs=0.001)


def test_moves_to_a_lesion_and_back_without_the_map(monkeypatch):
    """Everything the loop asks of the scene, with the tube's shape blocked, then checked against it."""
    rng = np.random.default_rng(4)
    scene = UnknownColonScene(World(), rng, lesions=0, shape=random_shape(4))
    ph = scene.phantom

    def no(*a, **k): raise AssertionError('the robot used the map')

    def blocked(f, *a):
        with monkeypatch.context() as m:
            for name in ('project', 'point_at', 'route_line', '_frame'):
                m.setattr(ph, name, no)
            return f(*a)
    blocked(scene.explore, 3.0)
    det = Detection('bump', 0.9, 0.5, 0.75, 0.01)
    place = blocked(scene.locate, det)
    assert blocked(scene.locate, det) is place and scene.ahead(place) > 0.005
    for standoff in (0.008, 0.024):
        for _ in range(150):
            if blocked(scene.approach, place, standoff, 0.1):
                break
        assert scene.standoff(place) == pytest.approx(standoff, abs=0.007)
    before = scene.progress()
    for _ in range(20):
        blocked(scene.hold, place, 0.1)
        blocked(scene.hold, place, 0.1, None)
    for _ in range(10):
        blocked(scene.pause, before, 0.1)
    assert abs(scene.progress() - before) < 0.008
    blocked(scene.explore, 3.0)
    assert scene.progress() > before + 0.01 and scene.problem() is None
    scene.close()


def test_a_second_narrowing_is_not_taken_for_the_one_just_passed():
    """One narrowing was reported, the tip is through it, and a like one shows up ahead."""
    from types import SimpleNamespace
    scene = UnknownColonScene.__new__(UnknownColonScene)
    scene.nose, scene.entry_depth, scene.zero = 0.01, 0.0, 0.0
    axis = np.array([0.0, 0.0, 1.0])

    def at(s, distance, mark): return SeenPlace(s, 0.0, distance, True, s * axis, axis, mark)
    first, again = at(0.100, 0.015, Ring(0.100, 0.0)), at(0.125, 0.045, Ring(0.125, 0.0))
    for depth, same in ((0.080, True), (0.105, False)):
        scene.steer = SimpleNamespace(s=depth, heading=axis)
        assert scene.seen_before(again, first) is same
