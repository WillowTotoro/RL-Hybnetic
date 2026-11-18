"""Torque polarity, limits, PI windup and manual-pose controller checks."""
import math
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from field_model import tip_control_node as tip
from field_model.tip_control_math import allocate_field, axis_from_angle, wrap_angle


@pytest.mark.parametrize('angle', [0.0, math.pi / 2, -2.1, math.pi])
@pytest.mark.parametrize('moment_magnitude', [0.01, -0.01])
def test_signed_axial_dipole_produces_requested_torque(angle, moment_magnitude):
    moment = moment_magnitude * axis_from_angle(angle)
    torque = np.array([0.0, 1e-4, 0.0])
    field, allocated, saturated = allocate_field(moment, torque, 0.003, 0.02)
    np.testing.assert_allclose(np.cross(moment, field), torque, atol=1e-15)
    np.testing.assert_allclose(allocated, torque, atol=1e-15)
    assert np.dot(field, moment / np.linalg.norm(moment)) == pytest.approx(0.003)
    assert not saturated


def test_3d_allocation_projects_unachievable_roll_and_limits_field():
    moment = np.array([0.01, -0.02, 0.03])
    torque = np.array([0.005, 0.002, -0.001])
    field, allocated, saturated = allocate_field(moment, torque, 0.004, 0.01)
    assert saturated
    assert np.linalg.norm(field) == pytest.approx(0.01)
    assert np.dot(allocated, moment) == pytest.approx(0.0, abs=1e-15)
    np.testing.assert_allclose(allocated, np.cross(moment, field))


def test_angle_error_uses_shortest_directed_rotation():
    assert math.degrees(wrap_angle(math.radians(-179 - 179))) == pytest.approx(2.0)
    np.testing.assert_allclose(axis_from_angle(math.pi / 2), [1, 0, 0], atol=1e-15)


@pytest.mark.parametrize('name,value', [
    ('tip.dipole_local', [0.0, 0.0, 0.0]),
    ('tip.dipole_local', [0.01, 0.001, 0.0]),
    ('tip.position', [0.0, float('nan'), 0.0]),
    ('tip.angle', float('inf')),
    ('tip.ki', -1.0),
    ('tip.field_max', 0.0),
    ('tip.parallel_field', 1.0),
    ('tip.current_max', 11.0),
    ('tip.input_mode', 'invalid'),
])
def test_invalid_configuration_is_rejected(name, value):
    values = dict(tip.DEFAULTS)
    values[name] = value
    with pytest.raises(ValueError):
        tip.validate_parameters(values)


@pytest.fixture
def controller():
    node = Mock()
    node.hw_mode = False
    values = {}
    node.declare_parameter.side_effect = lambda name, value: values.setdefault(name, value)
    node.get_parameter.side_effect = lambda name: SimpleNamespace(value=values[name])
    node.get_clock().now.return_value = SimpleNamespace(nanoseconds=0)
    ctrl = tip.TipModeController(node, Mock(), Mock(), Mock())
    # Fixed experiment inputs keep behavioural tests independent of tuning defaults.
    ctrl.params.update({'tip.position': [0.0, 0.0, 0.05],
                        'tip.dipole_local': [0.01, 0.0, 0.0], 'tip.field_max': 0.02})
    return ctrl


def test_pi_freezes_until_field_tracks_and_stops_integrating_into_saturation(controller):
    ctrl = controller
    ctrl.params.update({'tip.kp': 0.0, 'tip.ki': 0.001})
    moment = np.array([0.0, 0.0, 0.01])
    ctrl._update_outer(0.0, moment, 1.0)
    ctrl._update_outer(0.05, moment, 1.0)
    assert ctrl._integral == 0.0  # inverse field has not converged
    ctrl._field_residual = 0.0
    ctrl._update_outer(0.1, moment, 1.0)
    assert ctrl._integral == pytest.approx(0.05)
    for t in np.arange(0.15, 3.0, 0.05):
        ctrl._update_outer(t, moment, 1.0)
    assert ctrl._integral <= 0.2 + 1e-12
    previous = ctrl._integral
    ctrl._update_outer(3.1, moment, -1.0)
    assert ctrl._integral < previous


def test_mode_activation_uses_actual_angles_and_latest_coil_command(controller):
    ctrl = controller
    ctrl.on_joint_states([0.0] * 6, [0.1, 0.2, 0.3, 0.4])
    ctrl.on_magnetic_inputs(SimpleNamespace(coil_current=2.0))
    ctrl._integral = 1.0
    ctrl.on_activate()
    np.testing.assert_allclose(ctrl._solution, [0.1, 0.2, 0.3, 0.4, 2.0])
    assert ctrl._integral == 0.0


def test_tick_limits_actuator_steps_and_reports_modelled_torque(controller, monkeypatch):
    ctrl = controller
    ctrl.on_joint_states([0.0] * 6, [0.1] * 4)
    ctrl.on_activate()
    monkeypatch.setattr(tip, 'calculate_total_field', lambda *args: np.array([0.01, 0.0, 0.0]))
    monkeypatch.setattr(tip, 'calculate_next_angle_field',
                        lambda *args: (np.array([20.0] * 4), 10.0))
    ctrl.tick()
    np.testing.assert_allclose(ctrl._solution[:4], [0.11] * 4)
    assert ctrl._solution[4] == pytest.approx(0.05)
    status = ctrl.node.publish_status.call_args.kwargs
    assert status['mode'] == 'tip_control'
    torque = ctrl._achieved_torque_pub.publish.call_args.args[0]
    assert torque.y == pytest.approx(1e-4)
    assert len(ctrl._motor_pub.publish.call_args.args[0].data) == 14


def test_direct_torque_ignores_orientation_error(controller):
    ctrl = controller
    ctrl.params.update({'tip.input_mode': 'torque', 'tip.desired_torque': -1e-4})
    field, requested, allocated, _ = ctrl._allocate(100, 2, np.array([0, 0, 0.01]))
    assert field[0] == pytest.approx(-0.01)
    assert requested[1] == pytest.approx(-1e-4)
    assert allocated[1] == pytest.approx(-1e-4)


@pytest.mark.parametrize('polarity', [1.0, -1.0])
def test_aligned_orientation_keeps_holding_field_without_torque(controller, polarity):
    """Zero orientation error retains a field along the signed dipole axis."""
    ctrl = controller
    angle = math.pi / 3
    ctrl.params.update({'tip.angle': angle, 'tip.desired_angle': angle,
                        'tip.dipole_local': [polarity * 0.01, 0.0, 0.0]})
    moment = polarity * 0.01 * axis_from_angle(angle)
    ctrl._update_outer(0.0, moment, 0.0)
    np.testing.assert_allclose(ctrl._requested_torque, np.zeros(3))
    np.testing.assert_allclose(ctrl._allocated_torque, np.zeros(3), atol=1e-15)
    np.testing.assert_allclose(ctrl._desired_field,
                               polarity * 0.005 * axis_from_angle(angle), atol=1e-15)
    assert np.linalg.norm(ctrl._desired_field) == pytest.approx(0.005)


def test_holding_field_reserves_headroom_within_total_field_limit(controller):
    """Torque saturation preserves the holding component within the field limit."""
    ctrl = controller
    ctrl.params.update({'tip.input_mode': 'torque', 'tip.desired_torque': 0.001,
                        'tip.torque_max': 0.001, 'tip.field_max': 0.01,
                        'tip.parallel_field': 0.005})
    field, _, allocated, saturated = ctrl._allocate(0, 0, np.array([0, 0, 0.01]))
    assert saturated
    assert field[2] == pytest.approx(0.005)
    assert np.linalg.norm(field) == pytest.approx(0.01)
    assert allocated[1] == pytest.approx(0.01 * math.sqrt(0.01 ** 2 - 0.005 ** 2))


def test_complete_parameter_update_validated_without_mutating_state(controller):
    ctrl = controller
    params = [SimpleNamespace(name='tip.field_max', value=0.001),
              SimpleNamespace(name='tip.parallel_field', value=0.0005)]
    ctrl.validate_updates(params)
    assert ctrl.params['tip.field_max'] == 0.02
    with pytest.raises(ValueError):
        ctrl.validate_updates([SimpleNamespace(name='tip.unknown', value=1.0)])


def test_real_inverse_field_converges_with_simulated_actuator_feedback(controller):
    """Exercise the actual field model and inverse solver in the full tip loop."""
    ctrl = controller
    ctrl.on_joint_states([0.0] * 6, [0.0, 0.0, math.pi, math.pi])
    ctrl.params.update({'tip.input_mode': 'torque', 'tip.desired_torque': -1e-4,
                        'tip.dipole_local': [-0.01, 0.0, 0.0]})
    ctrl.on_activate()
    for step in range(600):
        ctrl.node.get_clock().now.return_value = SimpleNamespace(nanoseconds=(step + 1) * 10000000)
        ctrl.tick()
        # Ideal simulated actuator response; no tether pose integration.
        ctrl.on_joint_states([0.0] * 6, ctrl._solution[:4])
    assert ctrl._field_residual < 1e-4
    torque = ctrl._achieved_torque_pub.publish.call_args.args[0]
    assert torque.y == pytest.approx(-1e-4, abs=1e-6)


def camera_message(stamp=1.0, angle=0.0):
    from geometry_msgs.msg import PoseStamped
    msg = PoseStamped()
    msg.header.frame_id = 'T'
    msg.header.stamp.sec = int(stamp)
    msg.header.stamp.nanosec = int(round((stamp-int(stamp))*1e9))
    msg.pose.position.x = 0.012
    msg.pose.position.z = 0.034
    msg.pose.orientation.y = math.sin(angle/2)
    msg.pose.orientation.w = math.cos(angle/2)
    return msg


def enable_camera(ctrl):
    ctrl.params.update({'tip.pose_source': 'camera', 'tip.camera_polarity_confirmed': True})
    ctrl.node.get_clock().now.return_value = SimpleNamespace(nanoseconds=1_000_000_000)


def test_camera_tick_uses_measured_position_and_directed_angle(controller, monkeypatch):
    ctrl = controller
    enable_camera(ctrl)
    ctrl.on_camera_pose(camera_message(angle=math.pi/2))
    ctrl.params['tip.desired_angle'] = math.pi/2
    field_call = Mock(return_value=np.zeros(3))
    monkeypatch.setattr(tip, 'calculate_total_field', field_call)
    monkeypatch.setattr(tip, 'calculate_next_angle_field', lambda *args: (np.zeros(4), 0.0))
    ctrl.tick()
    np.testing.assert_allclose(field_call.call_args.args[2], [0.012, 0, 0.034])
    np.testing.assert_allclose(ctrl._desired_field, [0.005, 0, 0], atol=1e-15)
    np.testing.assert_allclose(ctrl._requested_torque, [0, 0, 0], atol=1e-15)


def test_camera_loss_stops_before_command_and_resets_integral(controller):
    ctrl = controller
    enable_camera(ctrl)
    ctrl.on_camera_pose(camera_message())
    ctrl._integral = 1.0
    ctrl.node.get_clock().now.return_value = SimpleNamespace(nanoseconds=2_100_000_000)
    with pytest.raises(ValueError, match='stale'):
        ctrl.tick()
    ctrl._motor_pub.publish.assert_not_called()
    ctrl._inputs_pub.publish.assert_not_called()
    assert ctrl._integral == 0


def test_camera_receipt_timeout_works_when_ros_clock_paused(controller, monkeypatch):
    ctrl = controller
    enable_camera(ctrl)
    ctrl.on_camera_pose(camera_message())
    monkeypatch.setattr(tip.time, 'monotonic', lambda: ctrl._camera_received + 1.1)
    with pytest.raises(ValueError, match='stale'):
        ctrl._device_pose(1.0)


@pytest.mark.parametrize('corrupt', ['frame', 'quaternion', 'nonfinite', 'old', 'future'])
def test_invalid_camera_pose_is_rejected(controller, corrupt):
    ctrl = controller
    enable_camera(ctrl)
    msg = camera_message()
    if corrupt == 'frame':
        msg.header.frame_id = 'camera'
    elif corrupt == 'quaternion':
        msg.pose.orientation.x = 0.5
    elif corrupt == 'nonfinite':
        msg.pose.position.x = float('nan')
    elif corrupt == 'old':
        msg.header.stamp.sec = -1
    else:
        msg.header.stamp.sec = 2
    ctrl.on_camera_pose(msg)
    with pytest.raises(ValueError, match='stale'):
        ctrl._device_pose(1.0)


def test_replayed_camera_pose_does_not_refresh_watchdog(controller):
    ctrl = controller
    enable_camera(ctrl)
    ctrl.on_camera_pose(camera_message())
    received = ctrl._camera_received
    ctrl.on_camera_pose(camera_message())
    assert ctrl._camera_received == received


def test_camera_requires_explicit_polarity(controller):
    ctrl = controller
    enable_camera(ctrl)
    ctrl.params['tip.camera_polarity_confirmed'] = False
    ctrl.on_camera_pose(camera_message())
    with pytest.raises(ValueError, match='polarity'):
        ctrl.tick()
    ctrl._motor_pub.publish.assert_not_called()


def test_tracking_loss_latches_control_mode_off_until_explicit_restart(controller):
    from field_model.control_mode_node import ControlModeNode
    ctrl = controller
    enable_camera(ctrl)
    node = Mock()
    node._mode = 'tip_control'
    node._controllers = {'tip_control': ctrl}
    node._should_tick.return_value = True
    def set_mode(params):
        node._mode = params[0].value
        ctrl.on_deactivate()
    node.set_parameters.side_effect = set_mode
    ControlModeNode._tick(node)
    assert node._mode == 'off'
    assert node.publish_status.call_args.kwargs['sub_state'] == 'failed'
    # Fresh tracking alone cannot reactivate the controller.
    ctrl.on_camera_pose(camera_message())
    ControlModeNode._tick(node)
    ctrl._motor_pub.publish.assert_not_called()
    assert node._mode == 'off'


def test_camera_pose_uses_applied_manual_y_without_mutating_tracking(controller):
    ctrl = controller
    enable_camera(ctrl)
    ctrl.params['tip.position'] = [0.8, 0.017, 0.9]
    msg = camera_message(angle=0.7)
    msg.pose.position.y = 0.099  # Tracker depth must not override panel Y.
    ctrl.on_camera_pose(msg)
    position, angle = ctrl._device_pose(1.0)
    np.testing.assert_allclose(position, [0.012, 0.017, 0.034])
    assert angle == pytest.approx(0.7)
    assert ctrl._camera_pose[0][1] == pytest.approx(0.099)
    ctrl.on_param('tip.position', [0.8, -0.023, 0.9])
    np.testing.assert_allclose(ctrl._device_pose(1.0)[0], [0.012, -0.023, 0.034])


def test_manual_pose_still_uses_all_three_position_entries(controller):
    ctrl = controller
    ctrl.params['tip.position'] = [0.01, 0.02, 0.03]
    ctrl.params['tip.angle'] = -0.4
    position, angle = ctrl._device_pose(1.0)
    np.testing.assert_allclose(position, [0.01, 0.02, 0.03])
    assert angle == -0.4


def ready_hardware(ctrl):
    from builtin_interfaces.msg import Time
    ctrl.node.hw_mode = True
    ctrl.node.get_clock().now.return_value = SimpleNamespace(
        nanoseconds=1_000_000_000, to_msg=lambda: Time(sec=1))
    ctrl.on_joint_states([0.0]*6, [0.1, 0.2, 0.3, 0.4])
    ctrl.on_coil_feedback(SimpleNamespace(data=0.7))
    ctrl.on_activate()


def test_hardware_commands_use_joint_mapping_and_measured_current(controller, monkeypatch):
    from field_model import joint_commands
    ctrl = controller
    ready_hardware(ctrl)
    assert ctrl._solution[4] == pytest.approx(0.7)
    monkeypatch.setattr(tip, 'calculate_total_field', lambda *args: np.zeros(3))
    monkeypatch.setattr(tip, 'calculate_next_angle_field', lambda *args: (np.ones(4), 5.0))
    ctrl.tick()
    cmd = ctrl._motor_pub.publish.call_args.args[0]
    assert cmd.name == joint_commands.HW_JOINT_NAMES
    assert cmd.header.stamp.sec == 1
    np.testing.assert_allclose(cmd.position, [0.11, 0.21, 0.31, 0.41])
    assert not cmd.velocity
    assert ctrl._inputs_pub.publish.call_args.args[0].coil_current == pytest.approx(0.75)


@pytest.mark.parametrize('missing', ['motors', 'coil'])
def test_hardware_missing_feedback_cannot_publish(controller, missing):
    ctrl = controller
    ready_hardware(ctrl)
    if missing == 'motors':
        ctrl._angle_received[2] = None
    else:
        ctrl._current_received = None
    with pytest.raises(ValueError, match='feedback missing/stale'):
        ctrl.tick()
    ctrl._motor_pub.publish.assert_not_called()
    ctrl._inputs_pub.publish.assert_not_called()


def test_hardware_stale_feedback_cannot_publish(controller, monkeypatch):
    ctrl = controller
    ready_hardware(ctrl)
    received = ctrl._angle_received[0]
    monkeypatch.setattr(tip.time, 'monotonic', lambda: received + 0.6)
    with pytest.raises(ValueError, match='Motor feedback'):
        ctrl.tick()
    ctrl._motor_pub.publish.assert_not_called()


def test_partial_or_unrelated_joint_messages_do_not_refresh_other_motors(controller, monkeypatch):
    ctrl = controller
    ready_hardware(ctrl)
    before = ctrl._angle_received[:]
    monkeypatch.setattr(tip.time, 'monotonic', lambda: before[0] + 0.2)
    ctrl.on_joint_state_message(SimpleNamespace(name=['joint_1'], position=[1.0]), [1.0]*6)
    assert ctrl._angle_received == before
    ctrl.on_joint_state_message(SimpleNamespace(name=['magnet_2_joint'], position=[0.8]), [1.0]*6)
    assert ctrl._angle_received[1] == before[0] + 0.2
    assert ctrl._angle_received[0] == before[0]
    assert ctrl._actual_angles[1] == pytest.approx(0.8)


def test_hardware_tip_mode_can_be_selected():
    from field_model.control_mode_node import ControlModeNode
    node = Mock()
    node.hw_mode = True
    node._mode = 'off'
    controller = Mock()
    node._controllers = {'tip_control': controller}
    result = ControlModeNode._parameter_callback(
        node, [SimpleNamespace(name='mode', value='tip_control')])
    assert result.successful
    assert node._mode == 'tip_control'
    controller.on_activate.assert_called_once()


def test_command_ramp_advances_even_when_motor_feedback_lags(controller, monkeypatch):
    ctrl = controller
    ctrl.on_joint_states([0.0]*6, [0.0]*4)
    ctrl.on_activate()
    monkeypatch.setattr(tip, 'calculate_total_field', lambda *args: np.zeros(3))
    monkeypatch.setattr(tip, 'calculate_next_angle_field', lambda *args: (np.ones(4), 0.0))
    previous = np.zeros(4)
    for step in range(100):
        ctrl.node.get_clock().now.return_value = SimpleNamespace(nanoseconds=(step+1)*10_000_000)
        ctrl.tick()
        command = ctrl._solution[:4].copy()
        assert np.max(np.abs(command - previous)) <= 0.010000001
        previous = command
    # A 1 rad/s command trajectory reaches 1 rad in 1 second even with lagging motors.
    # The old feedback-anchored limiter remained at 0.01 rad indefinitely here.
    np.testing.assert_allclose(previous, np.ones(4), atol=1e-9)


def test_command_ramp_uses_shortest_rotation_across_wrap(controller, monkeypatch):
    ctrl = controller
    ctrl.on_joint_states([0.0]*6, [math.radians(359)]*4)
    ctrl.on_activate()
    monkeypatch.setattr(tip, 'calculate_total_field', lambda *args: np.zeros(3))
    monkeypatch.setattr(tip, 'calculate_next_angle_field',
                        lambda *args: (np.full(4, math.radians(1)), 0.0))
    ctrl.tick()
    np.testing.assert_allclose(ctrl._solution[:4], math.radians(359) + 0.01)


def test_command_reversal_respects_speed_limit(controller, monkeypatch):
    ctrl = controller
    ctrl.on_joint_states([0.0]*6, [0.0]*4)
    ctrl.on_activate()
    monkeypatch.setattr(tip, 'calculate_total_field', lambda *args: np.zeros(3))
    target = np.ones(4)
    monkeypatch.setattr(tip, 'calculate_next_angle_field', lambda *args: (target.copy(), 0.0))
    ctrl.tick()
    target[:] = -1
    ctrl.node.get_clock().now.return_value = SimpleNamespace(nanoseconds=10_000_000)
    ctrl.tick()
    np.testing.assert_allclose(ctrl._solution[:4], np.zeros(4), atol=1e-12)


def joy_sample(ctrl, value, stamp):
    ctrl.node.get_clock().now.return_value = SimpleNamespace(nanoseconds=int(stamp * 1e9))
    return SimpleNamespace(
        axes=[0.0, 0.0, value],
        header=SimpleNamespace(stamp=SimpleNamespace(
            sec=int(stamp), nanosec=int(round((stamp % 1) * 1e9)))))


def test_joystick_rate_centre_hold_reverse_and_integral(controller):
    ctrl = controller
    ctrl.on_param('tip.desired_angle', math.pi)
    ctrl.on_param('tip.joystick_enabled', True)
    start = ctrl._target_angle
    ctrl.on_joy(joy_sample(ctrl, 1.0, 1.0))
    ctrl._advance_joystick(0.1)
    assert ctrl._target_angle == start  # Must centre first.
    ctrl.on_joy(joy_sample(ctrl, 0.0, 2.0))
    ctrl.on_joy(joy_sample(ctrl, 1.0, 3.0))
    ctrl._integral = 0.17
    ctrl._advance_joystick(0.1)
    assert ctrl._target_angle == pytest.approx(start + math.pi / 60)
    assert ctrl._integral == 0.17
    ctrl.on_joy(joy_sample(ctrl, 0.05, 4.0))
    held = ctrl._target_angle
    ctrl._advance_joystick(0.1)
    assert ctrl._target_angle == held
    ctrl.on_joy(joy_sample(ctrl, -1.0, 5.0))
    ctrl._advance_joystick(0.1)
    assert ctrl._target_angle == pytest.approx(start)


def test_joystick_timeout_and_restart_require_centre(controller, monkeypatch):
    ctrl = controller
    clock = [10.0]
    monkeypatch.setattr(tip.time, 'monotonic', lambda: clock[0])
    ctrl.on_param('tip.desired_angle', math.pi)
    ctrl.on_param('tip.joystick_enabled', True)
    ctrl.on_joy(joy_sample(ctrl, 0.0, 1.0))
    ctrl.on_joy(joy_sample(ctrl, 1.0, 2.0))
    start = ctrl._target_angle
    clock[0] += 0.3
    ctrl._advance_joystick(0.1)
    assert ctrl._target_angle == start
    ctrl.on_joy(joy_sample(ctrl, 1.0, 3.0))
    ctrl._advance_joystick(0.1)
    assert ctrl._target_angle == start
    ctrl.on_joy(joy_sample(ctrl, 0.0, 4.0))
    ctrl.on_activate()
    ctrl.on_joy(joy_sample(ctrl, 1.0, 5.0))
    ctrl._advance_joystick(0.1)
    assert ctrl._target_angle == start


def test_joystick_invalid_and_replayed_samples(controller):
    ctrl = controller
    ctrl.on_param('tip.desired_angle', math.pi)
    ctrl.on_param('tip.joystick_enabled', True)
    ctrl.on_joy(joy_sample(ctrl, 0.0, 1.0))
    ctrl.on_joy(joy_sample(ctrl, 1.0, 1.0))
    assert ctrl._joy_value == 0.0
    ctrl.on_joy(joy_sample(ctrl, float('nan'), 2.0))
    assert not ctrl._joy_centred
    msg = joy_sample(ctrl, 0.0, 3.0)
    msg.axes = []
    ctrl.on_joy(msg)
    assert ctrl._joy_received is None
    msg = joy_sample(ctrl, 0.0, 4.0)
    ctrl.node.get_clock().now.return_value = SimpleNamespace(nanoseconds=5000000000)
    ctrl.on_joy(msg)
    assert not ctrl._joy_centred


def test_joystick_torque_mode_inversion_and_continuity_at_180(controller):
    ctrl = controller
    ctrl.on_param('tip.desired_angle', math.pi)
    ctrl.on_param('tip.joystick_enabled', True)
    ctrl.on_param('tip.joystick_sign', -1.0)
    ctrl.on_joy(joy_sample(ctrl, 0.0, 1.0))
    ctrl.on_joy(joy_sample(ctrl, -1.0, 2.0))
    ctrl._target_angle = math.pi - 0.01
    ctrl._advance_joystick(0.1)
    assert ctrl._target_angle == pytest.approx(math.pi - 0.01 + math.pi / 60)
    ctrl.on_param('tip.input_mode', 'torque')
    start = ctrl._target_angle
    ctrl.on_joy(joy_sample(ctrl, 0.0, 3.0))
    ctrl.on_joy(joy_sample(ctrl, -1.0, 4.0))
    ctrl._advance_joystick(0.1)
    assert ctrl._target_angle == start


@pytest.mark.parametrize('name,value', [
    ('tip.joystick_deadband', 1.0), ('tip.joystick_axis', -1),
    ('tip.joystick_axis', 2.5), ('tip.joystick_sign', 0.0),
    ('tip.joystick_timeout', 0.0), ('tip.joystick_max_rate', float('nan')),
    ('tip.joystick_enabled', 1),
    ('tip.joystick_angle_min', math.radians(330)),
    ('tip.joystick_angle_max', math.radians(29)),
    ('tip.joystick_angle_max', 5 * math.pi / 2),
    ('tip.joystick_angle_min', float('nan')),
])
def test_invalid_joystick_parameters_rejected(name, value):
    values = dict(tip.DEFAULTS, **{name: value})
    with pytest.raises(ValueError):
        tip.validate_parameters(values)


@pytest.mark.parametrize('direction,limit', [(1.0, 330.0), (-1.0, 30.0)])
def test_joystick_stops_at_limit_and_reverses_without_windup(controller, direction, limit):
    ctrl = controller
    ctrl.on_param('tip.desired_angle', math.pi)
    ctrl.on_param('tip.joystick_enabled', True)
    ctrl.on_joy(joy_sample(ctrl, 0.0, 1.0))
    for i in range(100):
        ctrl.on_joy(joy_sample(ctrl, direction, i + 2.0))
        ctrl._advance_joystick(0.1)
        assert math.radians(30) <= ctrl._target_angle <= math.radians(330)
    assert math.degrees(ctrl._target_angle) == pytest.approx(limit)
    ctrl.on_joy(joy_sample(ctrl, 0.0, 103.0))
    ctrl._advance_joystick(0.1)
    assert math.degrees(ctrl._target_angle) == pytest.approx(limit)
    ctrl.on_joy(joy_sample(ctrl, -direction, 104.0))
    ctrl._advance_joystick(0.1)
    assert math.degrees(ctrl._target_angle) == pytest.approx(limit - direction * 3)


@pytest.mark.parametrize('initial,expected', [(-180.0, 180.0), (15.0, 30.0), (345.0, 330.0)])
def test_joystick_initial_target_is_bounded_without_input(controller, initial, expected):
    ctrl = controller
    ctrl.on_param('tip.desired_angle', math.radians(initial))
    ctrl.on_param('tip.joystick_enabled', True)
    ctrl._advance_joystick(0.1)
    assert math.degrees(ctrl._target_angle) == pytest.approx(expected)


def test_changed_joystick_bounds_clamp_existing_target(controller):
    ctrl = controller
    ctrl.on_param('tip.desired_angle', math.radians(260))
    ctrl.on_param('tip.joystick_enabled', True)
    ctrl.on_param('tip.joystick_angle_max', math.radians(225))
    ctrl._advance_joystick(0.1)
    assert math.degrees(ctrl._target_angle) == pytest.approx(225)
    ctrl.on_param('tip.joystick_enabled', False)
    ctrl._advance_joystick(0.1)
    assert math.degrees(ctrl._target_angle) == pytest.approx(260)


def test_camera_pose_is_retained_for_one_second(controller, monkeypatch):
    ctrl = controller
    enable_camera(ctrl)
    ctrl.on_camera_pose(camera_message())
    received = ctrl._camera_received
    for age in (0.3, 0.9, 1.0):
        monkeypatch.setattr(tip.time, 'monotonic', lambda: received + age)
        position, angle = ctrl._device_pose(1.0 + age)
        np.testing.assert_allclose(position, [0.012, 0.0, 0.034])
    monkeypatch.setattr(tip.time, 'monotonic', lambda: received + 1.01)
    with pytest.raises(ValueError, match='stale'):
        ctrl._device_pose(2.01)
