"""Check position recovery, frame conventions, and rejection behavior."""

import numpy as np
import pytest

from hybnetic_probelocalization.estimator import (
    EstimatorConfig, PositionTracker, hybnetic_predictor, sensor_to_model,
)


def test_quaternion_direction_and_normalization():
    q = np.array([0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)])
    np.testing.assert_allclose(sensor_to_model([1, 0, 0], 2 * q), [0, 1, 0], atol=1e-14)
    np.testing.assert_allclose(sensor_to_model([1, 0, 0], -q), [0, 1, 0], atol=1e-14)


def test_recovers_known_position_with_rotated_sensor():
    matrix = np.array([[0.2, 0.03, 0], [0.03, -0.3, 0.02], [0, 0.02, 0.1]])
    target = np.array([0.001, -0.002, 0.0015])
    model = lambda p: matrix @ p + np.array([0.001, 0.002, 0.003])
    q = [0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)]
    sensor = sensor_to_model(model(target), [0, 0, -q[2], q[3]])
    tracker = PositionTracker([0, 0, 0])
    for _ in range(10):
        estimate = tracker.update(sensor, q, model)
        assert estimate.accepted
        assert np.linalg.norm(estimate.step_m) <= tracker.config.max_step_m + 1e-14
        assert estimate.residual_after_t <= estimate.residual_before_t
    np.testing.assert_allclose(tracker.position_m, target, atol=1e-7)


@pytest.mark.parametrize('matrix', [np.zeros((3, 3)), np.diag([1, 1, 0]),
                                    np.eye(3) * 1e-8, np.diag([1, 1, 1e-4])])
def test_unobservable_or_ill_conditioned_field_holds_position(matrix):
    tracker = PositionTracker([0, 0, 0])
    result = tracker.update([0.001, 0, 0], [0, 0, 0, 1], lambda p: matrix @ p)
    assert result.status == 'poor_conditioning'
    assert not result.accepted
    np.testing.assert_array_equal(tracker.position_m, [0, 0, 0])


def test_large_residual_holds_position():
    tracker = PositionTracker([0, 0, 0])
    result = tracker.update([1, 0, 0], [0, 0, 0, 1], lambda p: p)
    assert result.status == 'large_residual'
    np.testing.assert_array_equal(tracker.position_m, [0, 0, 0])


def test_workspace_boundary_and_total_step_limit():
    cfg = EstimatorConfig(lower_m=(-0.001,) * 3, upper_m=(0.001,) * 3)
    tracker = PositionTracker([0.001, 0, 0], cfg)

    def model(p):
        assert np.all(p >= cfg.lower_m) and np.all(p <= cfg.upper_m)
        return p

    result = tracker.update([0.002, 0, 0], [0, 0, 0, 1], model)
    assert result.status == 'no_improvement'
    np.testing.assert_array_equal(tracker.position_m, [0.001, 0, 0])


def test_backtracking_reduces_nonlinear_residual():
    cfg = EstimatorConfig(max_step_m=0.01, max_residual_t=1)
    tracker = PositionTracker([0.0001, 0, 0], cfg)
    model = lambda p: np.array([1000 * p[0]**2, p[1], p[2]])
    result = tracker.update([0.001, 0, 0], [0, 0, 0, 1], model)
    assert result.accepted
    assert result.residual_after_t < result.residual_before_t
    assert result.step_m[0] < 0.0049  # Full Newton step overshoots.


@pytest.mark.parametrize('field,q', [([np.nan, 0, 0], [0, 0, 0, 1]),
                                    ([0, 0, 0], [0, 0, 0, 0])])
def test_invalid_measurement_does_not_change_state(field, q):
    tracker = PositionTracker([0, 0, 0])
    with pytest.raises(ValueError):
        tracker.update(field, q, lambda p: p)
    np.testing.assert_array_equal(tracker.position_m, [0, 0, 0])


def test_invalid_predictor_does_not_change_state():
    tracker = PositionTracker([0, 0, 0])
    with pytest.raises(ValueError):
        tracker.update([0, 0, 0], [0, 0, 0, 1], lambda p: [np.inf, 0, 0])
    np.testing.assert_array_equal(tracker.position_m, [0, 0, 0])


def test_real_model_tracks_synthetic_moving_tip_and_actuators():
    tracker = PositionTracker([0, 0, 0])
    for t in np.linspace(0, 1, 30):
        angles = np.array([0.2, 1.1, -0.7, 2.0]) + t * 0.2
        predictor = hybnetic_predictor(angles, 0.4 + t * 0.1)
        target = np.array([0.001, -0.0007, 0.0005]) * t
        estimate = tracker.update(predictor(target), [0, 0, 0, 1], predictor)
        assert estimate.accepted, estimate.status
    np.testing.assert_allclose(tracker.position_m, target, atol=2e-5)


def test_predictor_copies_actuator_state():
    angles = np.zeros(4)
    predictor = hybnetic_predictor(angles, 0.2)
    before = predictor(np.zeros(3))
    angles[:] = 1
    np.testing.assert_array_equal(predictor(np.zeros(3)), before)


@pytest.mark.parametrize('kwargs', [{'max_step_m': 0}, {'damping_t_per_m': np.nan},
                                   {'max_condition': 0.5},
                                   {'upper_m': (-0.3,) * 3}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        EstimatorConfig(**kwargs)
