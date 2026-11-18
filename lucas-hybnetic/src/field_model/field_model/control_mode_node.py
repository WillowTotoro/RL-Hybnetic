#!/usr/bin/env python3
"""
control_mode_node
==================
Merges what used to be 3 separate, always-running control-mode nodes
(inverse_field_mapping.py / force_control_node.py / rotating_field_node.py)
into one node with an internal `mode` parameter
(off/field/force/rotating/tip_control).

Because there is exactly one publisher object per output topic in this single
node, cross-mode command racing (two modes both commanding actuators at once)
is structurally impossible, rather than policed by GUI convention as before.

Per-mode compute logic/state lives in field_mode.py / force_mode.py /
rotating_mode.py — this file is a thin ROS-facing orchestrator: it owns
parameters, the single set of publishers/subscriptions, the shared timer, and
dispatches each tick to whichever mode controller is currently active.
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rcl_interfaces.msg import SetParametersResult
from geometry_msgs.msg import Point, Vector3, PoseStamped
from sensor_msgs.msg import JointState, Joy
from std_msgs.msg import Float64, Float64MultiArray
from hybnetic_interfaces.msg import MagneticInputs, ControlStatus

from field_model import joint_commands
from field_model.field_mode import FieldModeController
from field_model.force_mode import ForceModeController
from field_model.rotating_mode import RotatingModeController
from field_model.tip_control_node import TipModeController

_VALID_MODES = ('off', 'field', 'force', 'rotating', 'tip_control')
_FORCE_TICK_PERIOD = 0.05  # 20 Hz, matches the old force_control_node hold-timer cadence


class ControlModeNode(Node):
    def __init__(self):
        super().__init__('control_mode')

        self.declare_parameter('mode', 'off')
        self.declare_parameter('hardware_mode', False)
        self._mode = self.get_parameter('mode').value
        # Launch-time only, like all 3 old nodes' hardware_mode — not handled in
        # the parameter callback below, so runtime SetParameters calls on it are
        # accepted but have no effect (matches original behavior exactly).
        self.hw_mode = bool(self.get_parameter('hardware_mode').value)

        self._magnetic_inputs_pub = self.create_publisher(
            MagneticInputs, '/hybnetic/magnetic_inputs', 1)
        if self.hw_mode:
            self._motor_pub = self.create_publisher(JointState, '/el6_canopen/cmd', 1)
        else:
            self._motor_pub = self.create_publisher(
                Float64MultiArray, '/arm_controller/commands', 1)
        self._desired_field_vector_pub = self.create_publisher(
            Vector3, '/hybnetic/desired_field_vector', 1)
        self._achieved_force_pub = self.create_publisher(
            Vector3, '/hybnetic/achieved_force', 1)
        self._desired_direction_pub = self.create_publisher(
            Vector3, '/hybnetic/desired_force_direction', 1)
        self._status_pub = self.create_publisher(
            ControlStatus, '/hybnetic/control_status', 1)

        self._controllers = {
            'field': FieldModeController(
                self, self._magnetic_inputs_pub, self._motor_pub,
                self._desired_field_vector_pub),
            'force': ForceModeController(
                self, self._magnetic_inputs_pub, self._motor_pub,
                self._achieved_force_pub, self._desired_direction_pub),
            'rotating': RotatingModeController(
                self, self._magnetic_inputs_pub, self._motor_pub),
            'tip_control': TipModeController(
                self, self._magnetic_inputs_pub, self._motor_pub,
                self._desired_field_vector_pub),
        }
        if self._mode not in _VALID_MODES:
            raise ValueError(f'invalid mode {self._mode!r}')
        if self._mode == 'tip_control':
            self._controllers['tip_control'].on_activate()

        # Shared feedback state, forwarded to every controller so each stays
        # current even while inactive (matches how each old node kept its own
        # copy fresh regardless of its own enabled flag).
        self._arm_joint_positions = [0.0] * 6
        self._actual_magnet_angles = [None] * 4

        self.create_subscription(
            Joy, '/joy', self._controllers['tip_control'].on_joy,
            qos_profile_sensor_data)
        self.create_subscription(
            PoseStamped, '/hybnetic/tracker/tip_pose',
            self._controllers['tip_control'].on_camera_pose, 1)
        self.create_subscription(
            Point, '/hybnetic/field_position', self._on_field_position, 1)
        self.create_subscription(
            MagneticInputs, '/hybnetic/magnetic_inputs',
            self._controllers['tip_control'].on_magnetic_inputs, 1)
        self.create_subscription(
            JointState, '/joint_states', self._on_joint_states, 1)
        self.create_subscription(
            Vector3, '/hybnetic/rotation_axis', self._on_rotation_axis, 1)
        self.create_subscription(
            Float64, '/hybnetic/actual_coil_current',
            self._controllers['tip_control'].on_coil_feedback, 1)
        self.create_subscription(
            Float64, '/hybnetic/omega', self._on_omega, 1)
        self.create_subscription(
            Float64, '/hybnetic/B_mag', self._on_B_mag, 1)

        self._force_last_tick = None
        self._rot_last_tick = None
        self._tip_last_tick = None

        # Single timer at field mode's native 500 Hz (the tightest control-loop
        # requirement); force/rotating branches internally throttle back down
        # to their own old cadences so external publish behavior is unchanged.
        self.create_timer(0.002, self._tick)
        self.add_on_set_parameters_callback(self._parameter_callback)

        self.get_logger().info(
            f'ControlModeNode ready  hw={self.hw_mode}  mode={self._mode}')

    @property
    def mode(self):
        return self._mode

    # ---- parameter handling ------------------------------------------------

    def _parameter_callback(self, params):
        # Validate the complete tip update before changing any controller state,
        # including mode. The panel uses SetParametersAtomically for Apply.
        try:
            self._controllers['tip_control'].validate_updates(params)
            for p in params:
                if p.name == 'mode':
                    if p.value not in _VALID_MODES:
                        raise ValueError(f'invalid mode {p.value!r}')
        except (ValueError, TypeError) as exc:
            return SetParametersResult(successful=False, reason=str(exc))
        for p in params:
            if p.name == 'mode':
                new_mode = p.value
                if new_mode not in _VALID_MODES:
                    return SetParametersResult(
                        successful=False, reason=f"invalid mode {new_mode!r}")
                old_mode = self._mode
                if new_mode != old_mode:
                    if old_mode in self._controllers:
                        self._controllers[old_mode].on_deactivate()
                    self._mode = new_mode
                    if new_mode in self._controllers:
                        self._controllers[new_mode].on_activate()
                    self.get_logger().info(f"control_mode: {old_mode} -> {new_mode}")
            elif p.name == 'hardware_mode':
                pass  # launch-time only, see __init__ comment
            else:
                for controller in self._controllers.values():
                    if controller.on_param(p.name, p.value):
                        break
        return SetParametersResult(successful=True)

    # ---- shared feedback subscriptions, forwarded to every controller -----

    def _on_field_position(self, msg: Point):
        p = np.array([msg.x, msg.y, msg.z])
        for controller in self._controllers.values():
            controller.on_field_position(p)

    def _on_joint_states(self, msg: JointState):
        positions = dict(zip(msg.name, msg.position))
        for i, name in enumerate(joint_commands.ARM_JOINT_NAMES):
            if name in positions:
                self._arm_joint_positions[i] = positions[name]
        for i, name in enumerate(joint_commands.MAGNET_JS_NAMES):
            if name in positions:
                self._actual_magnet_angles[i] = float(positions[name])
        for name, controller in self._controllers.items():
            if name == 'tip_control':
                controller.on_joint_state_message(msg, self._arm_joint_positions)
            else:
                controller.on_joint_states(self._arm_joint_positions, self._actual_magnet_angles)

    def _on_rotation_axis(self, msg: Vector3):
        self._controllers['rotating'].on_rotation_axis(np.array([msg.x, msg.y, msg.z]))

    def _on_omega(self, msg: Float64):
        self._controllers['rotating'].on_omega(float(msg.data))

    def _on_B_mag(self, msg: Float64):
        self._controllers['rotating'].on_B_mag(float(msg.data))

    # ---- unified status publish, called by whichever controller ticks ----

    def publish_status(self, *, mode, status_text, sub_state,
                        achieved_field, achieved_force, cost,
                        magnet_angles, coil_current, active=None):
        msg = ControlStatus()
        msg.mode = mode
        msg.active = mode != 'off' if active is None else active
        msg.status_text = status_text
        msg.sub_state = sub_state
        msg.achieved_field.x, msg.achieved_field.y, msg.achieved_field.z = (
            float(v) for v in achieved_field)
        msg.achieved_force.x, msg.achieved_force.y, msg.achieved_force.z = (
            float(v) for v in achieved_force)
        msg.cost = float(cost)
        msg.magnet_angles = [float(a) for a in magnet_angles]
        msg.coil_current = float(coil_current)
        self._status_pub.publish(msg)

    # ---- dispatch tick ------------------------------------------------------

    def _should_tick(self, attr, period):
        now = self.get_clock().now()
        last = getattr(self, attr)
        if last is None or (now - last).nanoseconds * 1e-9 >= period:
            setattr(self, attr, now)
            return True
        return False

    def _tick(self):
        if self._mode == 'field':
            self._controllers['field'].tick()
        elif self._mode == 'force':
            if self._should_tick('_force_last_tick', _FORCE_TICK_PERIOD):
                self._controllers['force'].tick()
        elif self._mode == 'rotating':
            rot = self._controllers['rotating']
            if self._should_tick('_rot_last_tick', 1.0 / rot.ctrl_hz):
                rot.tick()
        elif self._mode == 'tip_control':
            tip = self._controllers['tip_control']
            if self._should_tick('_tip_last_tick', 1.0 / tip.ctrl_hz):
                try:
                    tip.tick()
                except (ValueError, np.linalg.LinAlgError) as exc:
                    self.get_logger().error(f'tip_control solve failed: {exc}',
                                           throttle_duration_sec=2.0)
                    # Keep the ROS parameter consistent with the dispatch state.
                    self.set_parameters([rclpy.parameter.Parameter('mode', value='off')])
                    self.publish_status(
                        mode='tip_control', active=False,
                        status_text=f'Stopped: {exc}', sub_state='failed',
                        achieved_field=np.zeros(3), achieved_force=np.zeros(3), cost=0.0,
                        magnet_angles=tip._solution[:4], coil_current=tip._solution[4])
        # 'off': nothing — no publish call fires for an inactive mode, ever.

    def destroy_node(self):
        self._controllers['rotating'].shutdown()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ControlModeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
