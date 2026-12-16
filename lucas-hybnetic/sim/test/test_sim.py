"""Fast checks of the Y-tube simulator (small field grid, a few seconds of physics)."""
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('MUJOCO_GL', 'egl')

from hybnetic_sim.controller import BranchSteering, allocate, field_and_force  # noqa: E402
from hybnetic_sim.field_grid import PhasorFieldGrid, field_direct  # noqa: E402
from hybnetic_sim.sim import YTubeSim, load_config  # noqa: E402

SMALL = dict(x=[-0.03, 0.03], y=[-0.006, 0.006], z=[-0.04, 0.03], spacing=0.003)


@pytest.fixture(scope='module')
def grid():
    return PhasorFieldGrid.build(**SMALL, verbose=False)


@pytest.fixture(scope='module')
def sim(grid):
    s = YTubeSim(load_config(), grid=grid)
    yield s
    s.close()


def test_grid_matches_repository_field_model(grid):
    rng = np.random.default_rng(0)
    for _ in range(10):
        p = rng.uniform([-0.025, -0.004, -0.035], [0.025, 0.004, 0.025])
        a = rng.uniform(-math.pi, math.pi, 4)
        b, _ = grid.field_and_gradient(a, p)
        ref = field_direct(a, p)
        assert np.linalg.norm(b - ref) < 2e-3 * np.linalg.norm(ref)


def test_allocation_points_field_along_heading(grid):
    p = np.array([0.0, 0.0, -0.01])
    for deg in (0.0, 30.0, -30.0):
        d = np.array([math.sin(math.radians(deg)), 0.0, math.cos(math.radians(deg))])
        a = allocate(grid, p, d, np.zeros(4), 0.055, field=0.012)
        b, _ = field_and_force(grid, p, a, d, 0.055)
        assert math.degrees(math.acos(b @ d / np.linalg.norm(b))) < 10.0
        assert np.linalg.norm(b) > 0.006


def test_scene_tip_starts_in_trunk(sim):
    sim.reset()
    st = sim.tip_state()
    assert abs(st.position[0]) < 1e-3 and abs(st.angle) < 1e-3
    assert -0.03 < st.position[2] < 0.0


def test_magnetic_torque_turns_tip(sim):
    """With the field 30 deg off the tip axis, the tip rotates toward the field."""
    steer = BranchSteering(sim)
    steer.reset_sim()
    st = sim.tip_state()
    d = np.array([math.sin(math.radians(30)), 0.0, math.cos(math.radians(30))])
    sim.set_magnet_targets(allocate(sim.grid, st.position, d, sim.magnet_angles, sim.moment))
    sim.step(0.5)
    assert sim.tip_state().angle > math.radians(3)


def test_camera_tracker_recovers_tip_pose(sim):
    pytest.importorskip('cv2')
    from hybnetic_sim.vision import SimTipTracker
    sim.reset()
    tracker = SimTipTracker(sim, detector_params={'threshold': 110}, smooth=False)
    pose = tracker.track(sim.render(), 0.0)
    assert pose is not None
    st = sim.tip_state()
    assert abs(pose[0] - st.position[0]) < 1e-3 and abs(pose[1] - st.position[2]) < 1e-3
    assert abs(pose[2] - st.angle) < math.radians(3)
