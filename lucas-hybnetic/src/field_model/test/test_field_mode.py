"""Measured-angle coil compensation and its field-mode fallback paths."""
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from field_model import field_mode as mode
from field_model.field_models import calculate_total_field


@pytest.fixture
def controller():
    params = {}
    node = Mock()
    node.hw_mode = False
    node.declare_parameter.side_effect = lambda key, value: params.setdefault(key, value)
    node.get_parameter.side_effect = lambda key: SimpleNamespace(value=params[key])
    ctrl = mode.FieldModeController(node, Mock(), Mock(), Mock())
    ctrl.on_joint_states([0.0] * 6, [0.3, -0.7, 1.2, 2.4])
    return ctrl


@pytest.mark.parametrize('planned_current', [-1.0, 0.0, 1.0])
def test_current_correction_reaches_desired_z(controller, planned_current):
    controller._desired_field[2] = 0.003
    current, status = controller._compensate_coil(planned_current)
    assert status == 'Coil compensation active'
    field = calculate_total_field(controller._measured_magnet_angles, current, [0, 0, 0])
    assert field[2] == pytest.approx(controller._desired_field[2], abs=1e-12)


@pytest.mark.parametrize('target,expected', [(1.0, 10.0), (-1.0, -10.0)])
def test_compensation_respects_current_bounds(controller, target, expected):
    controller._desired_field[2] = target
    current, status = controller._compensate_coil(0.42)
    assert current == expected
    assert 'limited' in status


@pytest.mark.parametrize('case', ['disabled', 'missing', 'stale', 'invalid'])
def test_compensation_falls_back_to_solver(controller, case):
    if case == 'disabled':
        controller.on_param('field.coil_feedback_compensation', False)
    elif case == 'missing':
        controller._angles_received_at = None
    elif case == 'stale':
        controller._angles_received_at = time.monotonic() - 1.0
    elif case == 'invalid':
        controller.on_joint_states([0.0] * 6, [float('nan')] * 4)
    assert controller._compensate_coil(0.42)[0] == 0.42


def test_tick_keeps_angle_solution_and_planned_current_seed(controller, monkeypatch):
    angles = np.array([1.0, 2.0, 3.0, 4.0])
    solve = Mock(return_value=(angles, 0.42))
    monkeypatch.setattr(mode, 'calculate_next_angle_field', solve)
    monkeypatch.setattr(controller, '_compensate_coil', lambda current: (1.25, 'active'))
    controller.tick()
    message = controller._magnetic_inputs_pub.publish.call_args.args[0]
    np.testing.assert_allclose(message.magnet_angles, angles)
    assert message.coil_current == 1.25
    controller.tick()
    assert solve.call_args.args[1] == 0.42


def test_off_axis_current_minimizes_desired_xyz_error(controller):
    position = np.array([0.05, 0.02, 0.0])
    controller.on_field_position(position)
    current, status = controller._compensate_coil(0.42)
    assert status == 'Coil compensation active'
    def error(amps):
        field = calculate_total_field(controller._measured_magnet_angles, amps, position)
        return np.linalg.norm(controller._desired_field - field)
    assert error(current) < error(current - 0.1)
    assert error(current) < error(current + 0.1)


@pytest.mark.parametrize('coil', [[0., 0., 0.], [float('nan'), 0., 1.]])
def test_unusable_coil_field_falls_back(controller, monkeypatch, coil):
    monkeypatch.setattr(mode, 'calculate_field_coil', lambda *args: np.array(coil))
    assert controller._compensate_coil(0.42)[0] == 0.42


def test_zero_prediction_error_leaves_hybrid_current_unchanged(controller):
    controller._desired_field = calculate_total_field(
        controller._measured_magnet_angles, 0.42, controller._field_position)
    assert controller._compensate_coil(0.42)[0] == pytest.approx(0.42)


@pytest.mark.parametrize('position', [[0., 0., 0.], [0.05, 0.02, 0.]])
@pytest.mark.parametrize('planned_current', [-2., 0., 3.])
def test_undamped_correction_matches_previous_direct_allocation(
        controller, position, planned_current):
    controller.on_field_position(np.array(position))
    coil = mode.calculate_field_coil(1., position)
    magnets = calculate_total_field(controller._measured_magnet_angles, 0., position)
    expected = np.clip(coil @ (controller._desired_field - magnets) / (coil @ coil), -10, 10)
    actual, _ = controller._compensate_coil(planned_current)
    assert actual == pytest.approx(expected, abs=1e-12)


def test_disabled_tick_preserves_solver_current(controller, monkeypatch):
    controller.on_param('field.coil_feedback_compensation', False)
    monkeypatch.setattr(mode, 'calculate_next_angle_field',
                        lambda *args: (np.zeros(4), 0.42))
    controller.tick()
    assert controller._magnetic_inputs_pub.publish.call_args.args[0].coil_current == 0.42
