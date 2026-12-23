import math

import numpy as np

from hybnetic_sim.tracking import Tracker


class Still:
    """A tip that does not move."""
    time = 0.0

    def tip_state(self):
        from hybnetic_sim.sim import TipState
        return TipState(np.zeros(3), np.array([0.0, 0.0, 1.0]), 0.0, None, None, None)


def errors(position, direction, seed, **kw):
    sim = Still()
    tracker, off, turn = Tracker(sim, position, direction, seed=seed, **kw), [], []
    for k in range(4000):
        sim.time = 0.025 * k
        tip = tracker.tip()
        off.append(np.linalg.norm(tip.position))
        turn.append(math.acos(min(tip.axis[2], 1.0)))
    return np.sqrt(np.mean(np.square(off))), np.sqrt(np.mean(np.square(turn)))


def test_the_error_has_the_size_asked_for():
    got = np.mean([errors(0.002, 0.06, s, smooth=1e-6) for s in range(6)], axis=0)
    assert 0.0016 < got[0] < 0.0024
    assert 0.04 < got[1] < 0.06                            # a turn about the axis itself does not show


def test_smoothing_takes_out_part_of_it_and_no_error_means_the_truth():
    assert errors(0.002, 0.06, 0)[0] < errors(0.002, 0.06, 0, smooth=1e-6)[0]
    assert errors(0.0, 0.0, 0) == (0.0, 0.0)


def test_camera_and_tip_share_one_error():
    sim = Still()
    tracker = Tracker(sim, 0.003, 0.1, seed=1)
    tip = tracker.tip()
    rot, pos = tracker.camera(np.eye(3), np.array([0.0, 0.0, 0.01]))
    assert np.allclose(rot[:, 2], tip.axis)
    assert np.allclose(pos, tip.position + 0.01 * tip.axis)
