"""Manual or camera-pose tip control, hosted by ControlModeNode.

The controller drives simulated or hardware actuators with manual or camera
pose. Hardware operation requires fresh motor and coil feedback. Modelled torque uses measured actuator angles and commanded current.
"""
import math
import time

import numpy as np
from geometry_msgs.msg import Vector3
from std_msgs.msg import Float64

from field_model import joint_commands
from field_model.field_models import calculate_next_angle_field, calculate_total_field
from field_model.tip_control_math import allocate_field, axis_from_angle, wrap_angle


DEFAULTS = {
    'tip.joystick_enabled': False,
    'tip.joystick_axis': 2,
    'tip.joystick_sign': 1.0,
    'tip.joystick_deadband': 0.1,
    'tip.joystick_max_rate': math.pi / 10,
    'tip.joystick_timeout': 0.25,
    'tip.joystick_angle_min': math.radians(15),
    'tip.joystick_angle_max': math.radians(345),
    'tip.pose_source': 'manual',
    'tip.tracking_timeout': 1.0,
    'tip.feedback_timeout': 0.5,
    'tip.camera_polarity_confirmed': False,
    'tip.position': [0.0, -0.05, 0.05],
    'tip.angle': 0.0,
    'tip.desired_angle': math.pi / 4,
    'tip.input_mode': 'orientation',
    'tip.desired_torque': 0.0001,
    'tip.dipole_local': [-0.01, 0.0, 0.0],
    'tip.kp': 0.0001,
    'tip.ki': 0.00005,
    'tip.integral_limit': 2.0,
    'tip.torque_max': 0.0002,
    'tip.field_max': 0.080,
    'tip.parallel_field': 0.005,
    'tip.current_max': 10.0,
    'tip.motor_speed_max': 1.0,
    'tip.current_slew_max': 5.0,
    'tip.field_tolerance': 0.001,
}


def validate_parameters(values):
    """Reject nonfinite, nonaxial, or inconsistent experiment parameters."""
    for name in ('tip.position', 'tip.dipole_local'):
        vector = np.asarray(values[name], dtype=float)
        if vector.shape != (3,) or not np.isfinite(vector).all():
            raise ValueError(f'{name} must be a finite three-element vector')
    dipole = np.asarray(values['tip.dipole_local'])
    if abs(dipole[0]) <= 1e-12 or np.any(dipole[1:] != 0.0):
        raise ValueError('tip.dipole_local must be [nonzero axial moment, 0, 0] in A m²')
    if values['tip.pose_source'] not in ('manual', 'camera'):
        raise ValueError('tip.pose_source must be manual or camera')
    if type(values['tip.camera_polarity_confirmed']) is not bool:
        raise ValueError('tip.camera_polarity_confirmed must be boolean')
    if values['tip.input_mode'] not in ('orientation', 'torque'):
        raise ValueError('tip.input_mode must be orientation or torque')
    if type(values['tip.joystick_enabled']) is not bool:
        raise ValueError('tip.joystick_enabled must be boolean')
    if type(values['tip.joystick_axis']) is not int or values['tip.joystick_axis'] < 0:
        raise ValueError('tip.joystick_axis must be a nonnegative integer')
    if values['tip.joystick_sign'] not in (-1.0, 1.0):
        raise ValueError('tip.joystick_sign must be -1 or +1')
    if not 0 <= values['tip.joystick_deadband'] < 1:
        raise ValueError('tip.joystick_deadband must be in [0, 1)')
    for name, value in values.items():
        if name in ('tip.position', 'tip.dipole_local', 'tip.input_mode', 'tip.pose_source',
                    'tip.camera_polarity_confirmed'):
            continue
        if not np.isfinite(float(value)):
            raise ValueError(f'{name} must be finite')
    span = values['tip.joystick_angle_max'] - values['tip.joystick_angle_min']
    if not 0 < span < 2 * math.pi:
        raise ValueError('Joystick angle limits must increase and span less than 360 degrees')
    for suffix in ('joystick_max_rate', 'joystick_timeout', 'feedback_timeout', 'tracking_timeout', 'integral_limit', 'torque_max', 'field_max', 'current_max',
                   'motor_speed_max', 'current_slew_max', 'field_tolerance'):
        if values[f'tip.{suffix}'] <= 0.0:
            raise ValueError(f'tip.{suffix} must be positive')
    for suffix in ('kp', 'ki', 'parallel_field'):
        if values[f'tip.{suffix}'] < 0.0:
            raise ValueError(f'tip.{suffix} must be nonnegative')
    if values['tip.parallel_field'] > values['tip.field_max']:
        raise ValueError('tip.parallel_field must not exceed tip.field_max')
    if values['tip.current_max'] > 10.0:
        raise ValueError('tip.current_max must not exceed the inverse solver limit (10 A)')


class TipModeController:
    """Allocate orientation PI or direct torque requests to actuators."""

    ctrl_hz = 100.0
    outer_period = 1.0 / 30.0

    def __init__(self, node, magnetic_inputs_pub, motor_pub, desired_field_vector_pub):
        """Declare parameters and initialize bounded manual-pose control state."""
        self.node = node
        self._inputs_pub = magnetic_inputs_pub
        self._motor_pub = motor_pub
        self._field_pub = desired_field_vector_pub
        self._requested_torque_pub = node.create_publisher(
            Vector3, '/hybnetic/tip/requested_torque', 1)
        self._achieved_torque_pub = node.create_publisher(
            Vector3, '/hybnetic/tip/modelled_torque', 1)
        self._target_pub = node.create_publisher(Float64, '/hybnetic/tip/desired_angle', 1)
        self.params = {}
        for name, default in DEFAULTS.items():
            node.declare_parameter(name, default)
            self.params[name] = node.get_parameter(name).value
        validate_parameters(self.params)
        self._joy_value = 0.0
        self._joy_received = None
        self._joy_stamp = None
        self._joy_centred = False
        self._target_angle = self._get('desired_angle')
        self._camera_pose = None
        self._camera_received = None
        self._camera_stamp = None
        self._actual_angles = None
        self._angle_received = [None] * 4
        self._joint_feedback_values = [None] * 4
        self._measured_current = None
        self._current_received = None
        self._arm_positions = [0.0] * 6
        self._solution = np.array([0.0, 0.0, math.pi, math.pi, 0.0])
        self._last_commanded_current = 0.0
        self._integral = 0.0
        self._last_tick = None
        self._last_outer = None
        self._desired_field = np.zeros(3)
        self._requested_torque = np.zeros(3)
        self._allocated_torque = np.zeros(3)
        self._field_residual = math.inf
        self._saturated = False

    def validate_updates(self, params):
        """Validate an entire prospective parameter batch without mutation."""
        values = dict(self.params)
        for p in params:
            if p.name.startswith('tip.'):
                if p.name not in values:
                    raise ValueError(f'unknown tip parameter: {p.name}')
                values[p.name] = p.value
        validate_parameters(values)

    def on_param(self, name, value):
        """Apply a prevalidated tip parameter and reset PI state."""
        if name not in self.params:
            return False
        self.params[name] = value
        if name == 'tip.desired_angle':
            self._target_angle = value
        if name.startswith('tip.joystick_') or name == 'tip.input_mode':
            self._joy_centred = False
            self._joy_received = None
        self._integral = 0.0
        self._last_outer = None
        return True

    def on_activate(self):
        """Start at the latest actuator feedback and coil command."""
        self._joy_centred = False
        self._joy_received = None
        if self._actual_angles is not None and np.isfinite(self._actual_angles).all():
            self._solution[:4] = self._actual_angles
        self._solution[4] = (self._measured_current
                             if self.node.hw_mode and self._measured_current is not None
                             else self._last_commanded_current)
        self._integral = 0.0
        self._last_tick = None
        self._last_outer = None
        self._field_residual = math.inf

    def on_deactivate(self):
        """Discard orientation integral and timing state."""
        self._integral = 0.0
        self._last_tick = None
        self._last_outer = None
        self._joy_centred = False
        self._joy_received = None

    def on_joy(self, msg):
        """Accept fresh input; a centre sample arms each new input session."""
        now = time.monotonic()
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        ros_now = self.node.get_clock().now().nanoseconds * 1e-9
        axis = self._get('joystick_axis')
        timeout = self._get('joystick_timeout')
        if (axis >= len(msg.axes) or not math.isfinite(msg.axes[axis])
                or not 0 <= ros_now - stamp <= timeout):
            self._joy_received = None
            self._joy_centred = False
            return
        if self._joy_stamp is not None and stamp <= self._joy_stamp:
            return
        if self._joy_received is None or now - self._joy_received > timeout:
            self._joy_centred = False
        self._joy_stamp = stamp
        self._joy_received = now
        self._joy_value = float(np.clip(msg.axes[axis], -1.0, 1.0))
        if abs(self._joy_value) <= self._get('joystick_deadband'):
            self._joy_centred = True

    def _advance_joystick(self, dt):
        if not self._get('joystick_enabled'):
            self._target_angle = self._get('desired_angle')
            return
        if self._get('input_mode') != 'orientation':
            return
        lower, upper = self._get('joystick_angle_min'), self._get('joystick_angle_max')
        # Put initial/manual equivalents such as -180 degrees on the bounded
        # branch around the tether neutral, then clamp even without fresh input.
        centre = (lower + upper) / 2
        self._target_angle = float(np.clip(
            centre + wrap_angle(self._target_angle - centre), lower, upper))
        if (self._joy_received is None
                or time.monotonic() - self._joy_received > self._get('joystick_timeout')):
            self._joy_centred = False
            return
        if not self._joy_centred:
            return
        deadband = self._get('joystick_deadband')
        value = self._joy_value
        rate = math.copysign(max(0.0, abs(value) - deadband) / (1 - deadband), value)
        # Clamp the stored integrator itself: no hidden overshoot accumulates
        # at a stop, so reversing the stick moves away immediately.
        self._target_angle = float(np.clip(
            self._target_angle + rate * dt * self._get('joystick_max_rate')
            * self._get('joystick_sign'), lower, upper))

    def on_camera_pose(self, msg):
        """Accept a synchronized magnet centre and directed planar axis in T.

        Camera timestamps must use the same ROS clock as this node. Receipt
        time also bounds freshness when a simulation clock stops advancing.
        """
        p, q = msg.pose.position, msg.pose.orientation
        values = [p.x, p.y, p.z, q.x, q.y, q.z, q.w]
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        now = self.node.get_clock().now().nanoseconds * 1e-9
        if (msg.header.frame_id != 'T' or not np.isfinite(values).all()
                or abs(q.x) > 1e-6 or abs(q.z) > 1e-6
                or abs(q.y*q.y + q.w*q.w - 1.0) > 1e-3
                or not 0.0 <= now - stamp <= self._get('tracking_timeout')):
            self._camera_pose = None
            return
        if self._camera_stamp is not None and stamp <= self._camera_stamp:
            # A replayed or reordered sample must not refresh the watchdog.
            return
        self._camera_pose = (np.array([p.x, p.y, p.z]), wrap_angle(2 * math.atan2(q.y, q.w)))
        self._camera_stamp = stamp
        self._camera_received = time.monotonic()

    def _device_pose(self, now):
        if self._get('pose_source') == 'manual':
            return np.asarray(self._get('position'), dtype=float), self._get('angle')
        if not self._get('camera_polarity_confirmed'):
            raise ValueError('Confirm signed dipole polarity before using camera pose')
        timeout = self._get('tracking_timeout')
        if (self._camera_pose is None or self._camera_stamp is None
                or not 0.0 <= now - self._camera_stamp <= timeout
                or time.monotonic() - self._camera_received > timeout):
            self._integral = 0.0
            self._last_outer = None
            raise ValueError('Camera pose missing or stale; check tracking, then Apply & Start again')
        position, angle = self._camera_pose
        position = position.copy()
        # The camera measures the X–Z plane; the panel supplies depth Y.
        position[1] = self._get('position')[1]
        return position, angle

    def on_field_position(self, position):
        """Keep the manual tip position independent of other modes' targets."""
        pass  # Manual tip.position owns this experiment's evaluation point.

    def on_magnetic_inputs(self, msg):
        """Remember the latest coil command for a continuous mode handoff."""
        if math.isfinite(msg.coil_current):
            self._last_commanded_current = float(msg.coil_current)

    def on_coil_feedback(self, msg):
        """Remember measured coil current for hardware handoff and freshness."""
        if math.isfinite(msg.data):
            self._measured_current = float(msg.data)
            self._current_received = time.monotonic()
        else:
            self._current_received = None

    def on_joint_state_message(self, msg, arm_positions):
        """Timestamp only joints present in this message, never cached values."""
        self._arm_positions = list(arm_positions)
        positions = dict(zip(msg.name, msg.position))
        for i, name in enumerate(joint_commands.MAGNET_JS_NAMES):
            if name in positions:
                value = positions[name]
                self._joint_feedback_values[i] = value
                self._angle_received[i] = time.monotonic() if math.isfinite(value) else None
        if all(v is not None and math.isfinite(v) for v in self._joint_feedback_values):
            self._actual_angles = np.asarray(self._joint_feedback_values, dtype=float)

    def on_joint_states(self, arm_positions, magnet_angles):
        """Accept a complete feedback sample (also used by model tests)."""
        self._arm_positions = list(arm_positions)
        if all(a is not None and math.isfinite(a) for a in magnet_angles):
            self._actual_angles = np.asarray(magnet_angles, dtype=float)
            self._joint_feedback_values = list(magnet_angles)
            self._angle_received = [time.monotonic()] * 4
        else:
            self._angle_received = [None] * 4

    def _check_hardware_feedback(self):
        if not self.node.hw_mode:
            return
        now = time.monotonic()
        timeout = self._get('feedback_timeout')
        if (self._actual_angles is None or not np.isfinite(self._actual_angles).all()
                or any(t is None or now - t > timeout for t in self._angle_received)):
            raise ValueError('Motor feedback missing/stale; check /joint_states, then Apply again')
        if self._current_received is None or now - self._current_received > timeout:
            raise ValueError('Coil feedback missing/stale; check /hybnetic/actual_coil_current, then Apply again')

    def _get(self, suffix):
        return self.params[f'tip.{suffix}']

    def _allocate(self, integral, error, moment):
        scalar = (self._get('desired_torque') if self._get('input_mode') == 'torque'
                  else self._get('kp') * error + self._get('ki') * integral)
        requested = np.array([0.0, scalar, 0.0])
        limit = self._get('torque_max')
        limited = np.array([0.0, np.clip(scalar, -limit, limit), 0.0])
        field, allocated, saturated = allocate_field(
            moment, limited, self._get('parallel_field'), self._get('field_max'))
        return field, requested, allocated, saturated or limited[1] != scalar

    def _update_outer(self, now, moment, error):
        if self._last_outer is not None and now - self._last_outer < self.outer_period:
            return
        dt = 0.0 if self._last_outer is None else min(now - self._last_outer, 0.1)
        self._last_outer = now
        candidate = self._integral
        if self._get('input_mode') == 'orientation':
            candidate = float(np.clip(candidate + error * dt,
                                      -self._get('integral_limit'),
                                      self._get('integral_limit')))
        result = self._allocate(candidate, error, moment)
        # Integrate only when the actuator field follows the target and when
        # doing so does not push further into torque/field saturation.
        pushing = error * (result[1][1] - result[2][1]) > 0.0
        if (self._get('input_mode') == 'orientation'
                and self._field_residual <= self._get('field_tolerance')
                and not (result[3] and pushing)):
            self._integral = candidate
        self._desired_field, self._requested_torque, self._allocated_torque, self._saturated = (
            self._allocate(self._integral, error, moment))

    @staticmethod
    def _publish_vector(pub, vector):
        pub.publish(Vector3(x=float(vector[0]), y=float(vector[1]), z=float(vector[2])))

    def tick(self):
        """Advance PI and inverse field control, then publish model diagnostics."""
        self._check_hardware_feedback()
        now = self.node.get_clock().now().nanoseconds * 1e-9
        dt = 1.0 / self.ctrl_hz if self._last_tick is None else min(now - self._last_tick, 0.1)
        if dt <= 0.0:
            self._last_outer = None
            self._integral = 0.0
            self._last_tick = now
            return
        self._last_tick = now
        position, angle = self._device_pose(now)
        moment = self._get('dipole_local')[0] * axis_from_angle(angle)
        self._advance_joystick(dt)
        self._target_pub.publish(Float64(data=float(self._target_angle)))
        error = wrap_angle(self._target_angle - angle)
        self._update_outer(now, moment, error)
        angles = self._solution[:4] if self._actual_angles is None else self._actual_angles
        current = float(self._solution[4])
        modelled_field = calculate_total_field(angles, current, position)
        modelled_torque = np.cross(moment, modelled_field)
        self._field_residual = float(np.linalg.norm(self._desired_field - modelled_field))
        next_angles, next_current = calculate_next_angle_field(
            angles, current, position, self._desired_field)
        max_angle_step = self._get('motor_speed_max') * dt
        # Slew the command trajectory, not a tiny offset from measured feedback.
        # Re-anchoring at feedback every tick starves the driver's position PID:
        # its error stays near speed_max * dt, so the actual speed remains tiny.
        previous_command = self._solution[:4]
        command_error = (next_angles - previous_command + math.pi) % (2.0 * math.pi) - math.pi
        next_angles = previous_command + np.clip(command_error, -max_angle_step, max_angle_step)
        max_current_step = self._get('current_slew_max') * dt
        current_step = np.clip(next_current - current, -max_current_step, max_current_step)
        next_current = float(np.clip(current + current_step,
                                     -self._get('current_max'), self._get('current_max')))
        if not np.isfinite(next_angles).all() or not math.isfinite(next_current):
            raise ValueError('inverse field solver produced nonfinite actuator commands')
        self._solution = np.concatenate((next_angles, [next_current]))
        self._inputs_pub.publish(joint_commands.build_magnetic_inputs(next_angles, next_current))
        if self.node.hw_mode:
            self._motor_pub.publish(joint_commands.build_hw_position_cmd(
                self.node.get_clock().now().to_msg(), next_angles))
        else:
            self._motor_pub.publish(joint_commands.build_sim_cmd(self._arm_positions, next_angles))
        self._publish_vector(self._field_pub, self._desired_field)
        self._publish_vector(self._requested_torque_pub, self._requested_torque)
        self._publish_vector(self._achieved_torque_pub, modelled_torque)
        self.node.publish_status(
            mode='tip_control', sub_state=self._get('input_mode'),
            status_text=(f'Target={math.degrees(self._target_angle):+.2f}°  '
                         f'Joystick={"off" if not self._get("joystick_enabled") else ("ready" if self._joy_centred else "centre / waiting")}  '
                         f'error={math.degrees(error):+.2f}°  '
                         f'allocated τy={self._allocated_torque[1] * 1000:+.3f} N·mm\n'
                         f'field residual={self._field_residual * 1000:.3f} mT  '
                         f'integral={self._integral:+.3f} rad s  '
                         f'{"SATURATED" if self._saturated else "tracking"}'),
            achieved_field=modelled_field, achieved_force=np.zeros(3),
            cost=self._field_residual ** 2, magnet_angles=next_angles,
            coil_current=next_current)
