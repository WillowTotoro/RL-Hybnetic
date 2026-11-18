"""EMA response, sampling gaps, angle wrap and runtime tuning checks."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from hybnetic_tracking.tip_tracking import TipPoseSmoother
from hybnetic_tracking.flir_tracker_node import FlirTrackerNode


def test_first_detection_is_not_blended_with_zero():
    smoother = TipPoseSmoother()
    pos, angle = smoother.update([120, 250], 0.7, 1.0)
    np.testing.assert_array_equal(pos, [120, 250])
    assert angle == pytest.approx(0.7)


def test_time_constant_has_expected_step_response():
    smoother = TipPoseSmoother(position_tau=0.1, angle_tau=0.1)
    smoother.update([0, 0], 0, 1.0)
    pos, angle = smoother.update([10, 20], 1.0, 1.1)
    np.testing.assert_allclose(pos, np.array([10, 20]) * (1-math.exp(-1)))
    assert angle == pytest.approx(1-math.exp(-1))


def test_irregular_frame_intervals_preserve_response():
    a = TipPoseSmoother(position_tau=0.1, angle_tau=0.1)
    b = TipPoseSmoother(position_tau=0.1, angle_tau=0.1)
    for smoother in (a, b):
        smoother.update([0, 0], 0, 1.0)
    expected_pos, expected_angle = a.update([10, 20], 1, 1.1)
    b.update([10, 20], 1, 1.03)
    actual_pos, actual_angle = b.update([10, 20], 1, 1.1)
    np.testing.assert_allclose(actual_pos, expected_pos)
    assert actual_angle == pytest.approx(expected_angle)


def test_angle_crosses_wrap_without_rotating_through_zero():
    smoother = TipPoseSmoother(angle_tau=0.1)
    smoother.update([1, 2], math.radians(179), 1.0)
    _, angle = smoother.update([1, 2], math.radians(-179), 1.1)
    assert math.degrees(angle) == pytest.approx(-179.7357588823)


@pytest.mark.parametrize('stamp', [1.3, 0.9, 1.0])
def test_long_gap_or_clock_discontinuity_reinitializes(stamp):
    smoother = TipPoseSmoother(reset_gap=0.2)
    smoother.update([1, 2], 0, 1.0)
    pos, angle = smoother.update([100, 200], 1, stamp)
    np.testing.assert_array_equal(pos, [100, 200])
    assert angle == pytest.approx(1)


def test_disabling_smoothing_passes_samples_through():
    smoother = TipPoseSmoother(position_tau=0, angle_tau=0)
    smoother.update([1, 2], 0, 1.0)
    pos, angle = smoother.update([100, 200], 1, 1.01)
    np.testing.assert_array_equal(pos, [100, 200])
    assert angle == pytest.approx(1)


def test_short_gap_smooths_without_freezing_next_detection():
    smoother = TipPoseSmoother()
    smoother.update([0, 0], 0, 1.0)
    pos, _ = smoother.update([10, 10], 0, 1.1)
    assert 0 < pos[0] < 10


def test_stationary_jitter_is_reduced():
    smoother = TipPoseSmoother()
    noise = np.random.default_rng(42).normal(0, 2, (300, 2))
    filtered = [smoother.update(pos, 0, i/30)[0] for i, pos in enumerate(noise)]
    assert np.std(filtered[30:]) < 0.6 * np.std(noise[30:])


def tracker_settings():
    return SimpleNamespace(
        _association_settings={'marker_grace_s': 0.15, 'association_max_jump_px': 40.0,
                               'association_reset_gap': 0.2},
        _smoothing={'position_smoothing_tau': 0.08, 'angle_smoothing_tau': 0.05,
                    'smoothing_reset_gap': 0.2},
        _tip_smoother=TipPoseSmoother(), _tip_settings={}, _window_ready=False,
        _validate_tip_settings=lambda settings: None)


@pytest.mark.parametrize('name,value', [('position_smoothing_tau', -1.0),
                                        ('angle_smoothing_tau', float('nan')),
                                        ('smoothing_reset_gap', 0.0)])
def test_invalid_runtime_tuning_does_not_mutate_filter(name, value):
    tracker = tracker_settings()
    before = tracker._tip_smoother
    result = FlirTrackerNode._on_set_parameters(tracker, [SimpleNamespace(name=name, value=value)])
    assert not result.successful
    assert tracker._tip_smoother is before


def test_runtime_tuning_resets_filter_and_accepts_zero():
    tracker = tracker_settings()
    tracker._tip_smoother.update([1, 2], 0, 1.0)
    result = FlirTrackerNode._on_set_parameters(
        tracker, [SimpleNamespace(name='position_smoothing_tau', value=0.0)])
    assert result.successful
    assert tracker._tip_smoother.position_tau == 0
    pos, _ = tracker._tip_smoother.update([10, 20], 0, 1.01)
    np.testing.assert_array_equal(pos, [10, 20])
