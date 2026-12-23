"""Open-channel tracker on drawn pictures with a known camera and a known magnet."""
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hybnetic_tracking import open_channel as oc  # noqa: E402

SIZE = (1280, 960)


def make_camera(tilt_deg=15.0, height=330.0, focal=1450.0, half='gutter'):
    """Camera over the middle of the cast, long side along Z, tilted towards +Z."""
    t = math.radians(tilt_deg)
    R = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])
    R = cv2.Rodrigues(np.array([0.1, t, 0.0]))[0] @ R
    return oc.CameraFit(focal, (SIZE[0] / 2, SIZE[1] / 2), cv2.Rodrigues(R)[0].ravel(),
                        np.array([0, 0, height]), half)


def draw(camera, magnet=None, seed=0):
    """magnet: (X, Z, angle rad); lies on the bore wall."""
    rng = np.random.default_rng(seed)
    img = np.full((SIZE[1], SIZE[0], 3), (150, 190, 210), np.uint8)

    def fill(points, colour):
        cv2.fillPoly(img, [np.round(camera.project(points) * 16).astype(np.int32)], colour, cv2.LINE_AA, 4)
    a, _ = oc._edge(24, camera.half)
    b, _ = oc._edge(-24, camera.half)
    top = oc._face(np.vstack([a, b[::-1]]))
    for y in np.arange(-oc.CAST_THICKNESS, 0, 1.0):
        fill(top + [0, y, 0], (180, 182, 184))
    fill(top, (196, 198, 200))
    fill(oc._face(oc.channel_polygon(camera.half)), (186, 190, 193))
    ring = np.linspace(0, 2 * math.pi, 40)
    for xz in oc.holes(camera.half).values():
        fill(oc._face(np.asarray(xz) + 2 * np.column_stack([np.cos(ring), np.sin(ring)])), (110, 125, 140))
    if magnet is not None:
        x, z, ang = magnet
        line = np.arange(-112, 112, 0.1)
        off = np.min(np.hypot(oc.centreline(line, camera.half) - x, line - z))
        y = -math.sqrt(10.0 ** 2 - min(off, 9.0) ** 2)
        d, n = np.array([math.sin(ang), math.cos(ang)]), np.array([math.cos(ang), -math.sin(ang)])

        def quad(u0, u1, v0, v1):
            p = np.array([u * d + v * n for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]) + [x, z]
            return np.column_stack([p[:, 0], np.full(4, y), p[:, 1]])
        fill(quad(-4.3, -2.5, -0.8, 0.8), (60, 70, 70))        # crimp and string end
        fill(quad(-2.5, 2.5, -2, 2), (95, 100, 95))
        fill(quad(-2.4, 2.4, -0.7, 0.2), (240, 240, 240))      # reflection
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    return np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)


def on_line(z, side=0.0, half='gutter'):
    return float(oc.centreline(z, half)) + side, z


def clicks(camera, names, noise, seed=1):
    rng = np.random.default_rng(seed)
    return {k: camera.project(oc._face([oc.holes(camera.half)[k]]))[0] + rng.normal(0, noise, 2) for k in names}


@pytest.mark.parametrize('half, names', [('gutter', 'def'), ('gutter', 'abcdef'), ('ridged', 'bdf')])
def test_camera_fit_puts_points_in_the_right_place(half, names):
    true = make_camera(half=half)
    fit = oc.fit_camera(draw(true), clicks(true, names, 1.5), half=half, focal=true.focal)
    for z in (-90, -40, 0, 40, 90):
        p = np.array([oc.centreline(z, half), -10.0, z])
        assert np.linalg.norm(fit.on_height(true.project([p])[0], -10.0) - p) < 1.0


def test_camera_fit_without_focal_length():
    true = make_camera(tilt_deg=20)
    fit = oc.fit_camera(draw(true), clicks(true, 'bdf', 1.5))
    for z in (-60, 0, 60):
        p = np.array([oc.centreline(z), -10.0, z])
        assert np.linalg.norm(fit.on_height(true.project([p])[0], -10.0) - p) < 1.5


@pytest.mark.parametrize('z, side, deg', [(-95, 0, 20), (-50, 4, 90), (0, -5, 130), (44, 0, 170), (90, 3, -60)])
def test_magnet_position_and_nose(z, side, deg):
    cam = make_camera()
    x, z = on_line(z, side)
    m = oc.TopView(cam).detect(draw(cam, (x, z, math.radians(deg)), seed=z + 200))
    assert m is not None and m.directed
    assert np.linalg.norm(m.position[[0, 2]] - [x, z]) < 0.6
    assert abs((math.degrees(m.angle) - deg + 180) % 360 - 180) < 6
    assert m.size_mm == pytest.approx((5, 4), abs=1.0)      # blur widens the outline
    assert np.allclose(m.sim_position * 1000, m.position)


def test_nothing_found_in_empty_channel():
    cam = make_camera()
    assert oc.TopView(cam).detect(draw(cam)) is None


def test_tracker_never_guesses_and_finds_it_again():
    cam = make_camera()
    tr = oc.OpenChannelTracker(cam)
    empty = draw(cam)
    for i, z in enumerate(np.linspace(-40, -20, 10)):
        x, _ = on_line(z)
        m = tr.update(draw(cam, (x, z, 0.8)), i / 30)
        assert np.linalg.norm(m.position[[0, 2]] - [x, z]) < 0.6
    assert tr.update(empty, 10 / 30) is None
    x, z = on_line(80)
    far = draw(cam, (x, z, 0.8))
    assert tr.update(far, 11 / 30) is None             # too far to be the same magnet that soon
    assert tr.update(far, 2.0) is not None             # searched everywhere after the gap


def test_camera_file_round_trip(tmp_path):
    cam = make_camera(half='ridged')
    cam.save(tmp_path / 'c.json')
    back = oc.CameraFit.load(tmp_path / 'c.json')
    p = [[10, -5, 20.0]]
    assert back.half == 'ridged' and np.allclose(back.project(p), cam.project(p))


@pytest.mark.parametrize('half1_up, half', [(False, 'gutter'), (True, 'ridged')])
def test_same_frame_as_the_simulator(half1_up, half):
    pytest.importorskip('mujoco')
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'sim'))
    colon = pytest.importorskip('hybnetic_sim.colon')
    cfg = {'phantom': {'inner_radius': 0.012, 'wall': 0.002, 'half1_up': half1_up, 'ring_spacing': 0.002}}
    line, _ = colon.ColonPhantom(cfg).route_line('colon')
    assert np.allclose(oc.centreline(line[:, 2] * 1000, half), line[:, 0] * 1000, atol=0.1)
