"""The motor model, and that switching it off changes nothing."""
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('MUJOCO_GL', 'egl')

from hybnetic_sim.colon_scene import World  # noqa: E402
from hybnetic_sim.motors import HoldMotors, MotorPrefs  # noqa: E402


def _run(motors, target, seconds, angles=None, dt=5e-4):
    angles = np.zeros(4) if angles is None else angles
    out = []
    for _ in range(int(seconds / dt)):
        angles = motors.turn(target(angles) if callable(target) else target, angles, dt)
        out.append(angles.copy())
    return np.degrees(np.array(out))


def test_settles_on_the_target_by_the_shorter_side():
    path = _run(HoldMotors(), np.radians([30.0, -30.0, 350.0, 0.05]), 40.0)
    assert path[-1][:3] == pytest.approx([30.0, -30.0, -10.0], abs=1.0)
    assert path[-1][3] == 0.0                                 # inside the deadband


def test_never_faster_than_its_limits():
    p = MotorPrefs()
    m = HoldMotors(p)
    path = _run(m, lambda a: a + math.radians(170.0), 5.0)    # a target it never reaches
    speed = np.diff(path[:, 0]) / 5e-4 / 360.0
    assert speed.max() == pytest.approx(p.w_max, abs=1e-6)
    assert np.diff(speed).max() / 5e-4 <= p.ramp * 1.001


def test_a_nearer_target_is_followed_more_slowly():
    speeds = []
    for lead in (10.0, 30.0, 45.0):
        path = _run(HoldMotors(), lambda a, k=lead: a + math.radians(k), 2.0)
        speeds.append((path[-1, 0] - path[-2, 0]) / 5e-4)
    assert speeds[0] < speeds[1] < speeds[2]
    assert speeds[1] == pytest.approx(math.degrees(HoldMotors().cruise(math.radians(30.0))), rel=0.5)


def test_same_seed_same_robot_and_lesions_with_either_motors():
    a, b = np.random.default_rng(5), np.random.default_rng(5)
    flat, real = World.sample(a), World.sample(b, motors='real')
    assert (flat.magnet_mm, flat.friction, flat.latency) == (real.magnet_mm, real.friction, real.latency)
    assert a.random() == b.random()                           # what is drawn next is the same too
    assert 0.8 <= real.motor_scale <= 1.2 and flat.motors == 'flat'
