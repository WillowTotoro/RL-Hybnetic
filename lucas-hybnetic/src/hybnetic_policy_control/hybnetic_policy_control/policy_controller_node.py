#!/usr/bin/env python3
"""HybNetic policy controller: tracker pose + target -> control_mode commands.

A drop-in, pluggable replacement for ``position_controller``. The control law
is a :class:`~hybnetic_policy_control.policy.Policy` loaded by import path,
so a P controller, a trained RL network, or an LLM planner can be swapped in
without touching ROS code. A :class:`~hybnetic_policy_control.supervisor.Supervisor`
wraps the policy with a watchdog and lets a human take over at any time.

Tasks (parameter ``task``):

``rotating`` (default) — rolls the capsule via control_mode's rotating mode.
  Subscribes  /hybnetic/tracker/pose      Pose2D [px]
              /hybnetic/position_target   Pose2D [px]   (panel click, planner)
              /hybnetic/position_enabled  Bool          (panel Start/Pause)
  Publishes   /hybnetic/field_position, /hybnetic/rotation_axis,
              /hybnetic/omega, /hybnetic/B_mag (only if the policy sets it)
  Same topics as position_controller: run one or the other, never both.

``tip`` — steers the tethered tip via control_mode's tip_control mode.
  Subscribes  /hybnetic/tracker/tip_pose  PoseStamped [m, frame T]
              /hybnetic/policy/tip_target Float64 [rad]
              /hybnetic/policy/enabled    Bool
  Writes      tip.input_mode + tip.desired_angle or tip.desired_torque on
              /control_mode (SetParametersAtomically), only on change.

Both tasks:
  Polls       /control_mode 'mode' param  — acts only in the task's mode
  Subscribes  /hybnetic/policy/override   Bool  — panel takeover (True = human)
              /joy                        Joy   — joystick takeover / teleop
  Publishes   /hybnetic/policy/status     String — "STATE | reason | policy"

Key parameters: ``policy`` ('pkg.module:Class', '' = task default),
``policy_params`` (JSON object of constructor kwargs), ``control_rate`` [Hz],
watchdog timeouts, and joystick takeover settings. See README.md.
"""
import math

import rclpy
from geometry_msgs.msg import Point, Pose2D, PoseStamped, Vector3
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import GetParameters, SetParametersAtomically
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Joy
from std_msgs.msg import Bool, Float64, String

from hybnetic_policy_control.policies import DEFAULT_POLICIES, wrap_angle
from hybnetic_policy_control.policy import RollAction, load_policy
from hybnetic_policy_control.supervisor import Stop, Supervisor, SupervisorConfig

TOPIC_DEFAULTS = {
    'rotating': {
        'pose_topic': '/hybnetic/tracker/pose',
        'target_topic': '/hybnetic/position_target',
        'enable_topic': '/hybnetic/position_enabled',
    },
    'tip': {
        'pose_topic': '/hybnetic/tracker/tip_pose',
        'target_topic': '/hybnetic/policy/tip_target',
        'enable_topic': '/hybnetic/policy/enabled',
    },
}
# Gamepad axes 2/5 are often triggers resting at +1, so only sticks by default.
JOY_TAKEOVER_AXES = {'rotating': [0, 1], 'tip': [2]}


def _double(name, value):
    return Parameter(name=name, value=ParameterValue(
        type=ParameterType.PARAMETER_DOUBLE, double_value=float(value)))


def _string(name, value):
    return Parameter(name=name, value=ParameterValue(
        type=ParameterType.PARAMETER_STRING, string_value=value))


class PolicyControllerNode(Node):

    def __init__(self):
        super().__init__('policy_controller')
        task = self.declare_parameter('task', 'rotating').value
        if task not in TOPIC_DEFAULTS:
            raise ValueError(f"task must be 'rotating' or 'tip', got {task!r}")
        self.task = task

        spec = self.declare_parameter('policy', '').value or DEFAULT_POLICIES[task]
        policy_params = self.declare_parameter('policy_params', '{}').value
        self.declare_parameter('control_rate', 10.0)
        # Calibration (rotating task) — must match the tracker, as in position_controller.
        self.declare_parameter('px_per_m', 2611.5)
        self.declare_parameter('oct_cx', 508.0)
        self.declare_parameter('oct_cy', 494.0)
        self.declare_parameter('workspace_y', 0.135)
        # control_mode's 'mode' parameter is polled: rotating mode publishes no
        # status until its first solve, which itself needs our axis.
        self.declare_parameter('mode_poll_rate', 5.0)
        # Tip task: how often and how finely to rewrite control_mode parameters.
        self.declare_parameter('tip_param_rate', 20.0)
        self.declare_parameter('tip_angle_tolerance', 1e-3)    # rad
        self.declare_parameter('tip_torque_tolerance', 1e-7)   # N m
        for name, default in TOPIC_DEFAULTS[task].items():
            self.declare_parameter(name, default)

        d = SupervisorConfig()
        cfg = SupervisorConfig(
            task=task,
            pose_timeout=self.declare_parameter('pose_timeout', d.pose_timeout).value,
            target_timeout=self.declare_parameter('target_timeout', d.target_timeout).value,
            status_timeout=self.declare_parameter('status_timeout', d.status_timeout).value,
            joy_timeout=self.declare_parameter('joy_timeout', d.joy_timeout).value,
            max_compute_time=self.declare_parameter(
                'max_compute_time', d.max_compute_time).value,
            max_overruns=self.declare_parameter('max_overruns', d.max_overruns).value,
            omega_max=self.declare_parameter('omega_max', d.omega_max).value,
            B_mag_max=self.declare_parameter('B_mag_max', d.B_mag_max).value,
            torque_max=self.declare_parameter('torque_max', d.torque_max).value,
            joy_takeover_axes=list(self.declare_parameter(
                'joy_takeover_axes', JOY_TAKEOVER_AXES[task]).value),
            joy_takeover_threshold=self.declare_parameter(
                'joy_takeover_threshold', d.joy_takeover_threshold).value,
            joy_takeover_button=self.declare_parameter(
                'joy_takeover_button', d.joy_takeover_button).value,
            teleop_enabled=self.declare_parameter('teleop_enabled', d.teleop_enabled).value,
            teleop_axis_x=self.declare_parameter('teleop_axis_x', d.teleop_axis_x).value,
            teleop_axis_y=self.declare_parameter('teleop_axis_y', d.teleop_axis_y).value,
            teleop_sign_x=self.declare_parameter('teleop_sign_x', d.teleop_sign_x).value,
            teleop_sign_y=self.declare_parameter('teleop_sign_y', d.teleop_sign_y).value,
            teleop_deadband=self.declare_parameter('teleop_deadband', d.teleop_deadband).value,
            teleop_omega_max=self.declare_parameter(
                'teleop_omega_max', d.teleop_omega_max).value,
        )
        policy = load_policy(spec, policy_params)
        self.supervisor = Supervisor(policy, cfg)
        self._policy_label = f'{policy.name} ({task})'

        topic = self.get_parameter
        if task == 'rotating':
            self.create_subscription(
                Pose2D, topic('pose_topic').value, self._cb_pose_px, 10)
            self.create_subscription(
                Pose2D, topic('target_topic').value, self._cb_target_px, 1)
            self._pub_axis = self.create_publisher(Vector3, '/hybnetic/rotation_axis', 1)
            self._pub_omega = self.create_publisher(Float64, '/hybnetic/omega', 1)
            self._pub_pos = self.create_publisher(Point, '/hybnetic/field_position', 1)
            self._pub_B_mag = self.create_publisher(Float64, '/hybnetic/B_mag', 1)
        else:
            self.create_subscription(
                PoseStamped, topic('pose_topic').value, self._cb_tip_pose, 1)
            self.create_subscription(
                Float64, topic('target_topic').value, self._cb_tip_target, 1)
            self._tip_client = self.create_client(
                SetParametersAtomically, '/control_mode/set_parameters_atomically')
            self._tip_sent = None          # ('orientation', angle) or ('torque', value)
            self._tip_sent_t = None
            self._tip_future = None
            self._tip_angle = None         # last measured tip angle, for hold-on-stop
        self.create_subscription(Bool, topic('enable_topic').value, self._cb_enabled, 1)
        self.create_subscription(Bool, '/hybnetic/policy/override', self._cb_override, 1)
        self._mode_client = self.create_client(GetParameters, '/control_mode/get_parameters')
        self._mode_future = None
        self.create_timer(1.0 / float(topic('mode_poll_rate').value), self._poll_mode)
        self.create_subscription(Joy, '/joy', self._cb_joy, qos_profile_sensor_data)
        self._pub_status = self.create_publisher(String, '/hybnetic/policy/status', 1)

        self._last_state = None
        self.create_timer(1.0 / float(topic('control_rate').value), self._tick)
        self.get_logger().info(f'Policy controller ready: {self._policy_label}')

    # ── helpers ───────────────────────────────────────────────────────────

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _px_to_m(self, px_x, px_y):
        """Image pixels -> physical (x, z) [m]; same convention as position_controller."""
        scale = self.get_parameter('px_per_m').value
        cx = self.get_parameter('oct_cx').value
        cy = self.get_parameter('oct_cy').value
        return -(px_y - cy) / scale, (px_x - cx) / scale

    # ── subscriptions ─────────────────────────────────────────────────────

    def _cb_pose_px(self, msg: Pose2D):
        self.supervisor.on_pose(self._px_to_m(msg.x, msg.y), msg.theta, self._now())

    def _cb_target_px(self, msg: Pose2D):
        self.supervisor.on_target(self._px_to_m(msg.x, msg.y), self._now())

    def _cb_tip_pose(self, msg: PoseStamped):
        if msg.header.frame_id != 'T':
            return
        p, q = msg.pose.position, msg.pose.orientation
        angle = wrap_angle(2.0 * math.atan2(q.y, q.w))
        if math.isfinite(angle):
            self._tip_angle = angle
        self.supervisor.on_pose((p.x, p.z), angle, self._now())

    def _cb_tip_target(self, msg: Float64):
        self.supervisor.on_target(float(msg.data), self._now())

    def _cb_enabled(self, msg: Bool):
        self.supervisor.set_enabled(msg.data)

    def _cb_override(self, msg: Bool):
        self.supervisor.set_override(msg.data)

    def _poll_mode(self):
        if self._mode_future is not None and not self._mode_future.done():
            return
        if not self._mode_client.service_is_ready():
            return   # Freshness lapses, so the supervisor stops/waits.
        self._mode_future = self._mode_client.call_async(
            GetParameters.Request(names=['mode']))
        self._mode_future.add_done_callback(self._on_mode)

    def _on_mode(self, future):
        try:
            values = future.result().values
        except Exception:  # noqa: BLE001 — treated as stale
            return
        if values and values[0].type == ParameterType.PARAMETER_STRING:
            self.supervisor.on_status(values[0].string_value, self._now())

    def _cb_joy(self, msg: Joy):
        self.supervisor.on_joy(msg.axes, msg.buttons, self._now())

    # ── control tick ──────────────────────────────────────────────────────

    def _tick(self):
        decision = self.supervisor.step(self._now())
        if decision.state != self._last_state:
            log = (self.get_logger().error if decision.state.value == 'FAULT'
                   else self.get_logger().info)
            log(f'{self._last_state.value if self._last_state else "START"} -> '
                f'{decision.state.value}: {decision.reason}')
            self._last_state = decision.state
        if self.task == 'rotating':
            self._apply_rotating(decision)
        else:
            self._apply_tip(decision.command)
        self._pub_status.publish(String(
            data=f'{decision.state.value} | {decision.reason} | {self._policy_label}'))

    def _apply_rotating(self, decision):
        command = decision.command
        if decision.field_position is not None and command is not None:
            x, z = decision.field_position
            self._pub_pos.publish(Point(
                x=float(x), y=float(self.get_parameter('workspace_y').value), z=float(z)))
        if isinstance(command, Stop):
            self._pub_omega.publish(Float64(data=0.0))
        elif isinstance(command, RollAction):
            if command.axis is not None:
                ax, ay, az = command.axis
                self._pub_axis.publish(Vector3(x=ax, y=ay, z=az))
            self._pub_omega.publish(Float64(data=command.omega))
            if command.B_mag is not None:
                self._pub_B_mag.publish(Float64(data=command.B_mag))

    def _apply_tip(self, command):
        if command is None:
            return
        if isinstance(command, Stop):
            # The built-in PI already holds an angle setpoint; only a torque
            # policy has to be replaced by "hold where the tip is now".
            if self._tip_sent is not None and self._tip_sent[0] == 'torque':
                params = [_string('tip.input_mode', 'orientation')]
                if self._tip_angle is not None:
                    params.append(_double('tip.desired_angle', self._tip_angle))
                self._send_tip(params, ('orientation', self._tip_angle), force=True)
            return
        if command.torque is not None:
            want = ('torque', command.torque)
            tol = self.get_parameter('tip_torque_tolerance').value
            params = [_double('tip.desired_torque', command.torque)]
        else:
            want = ('orientation', command.desired_angle)
            tol = self.get_parameter('tip_angle_tolerance').value
            params = [_double('tip.desired_angle', command.desired_angle)]
        sent = self._tip_sent
        mode_change = sent is None or sent[0] != want[0]
        if mode_change:
            params.insert(0, _string('tip.input_mode', want[0]))
        elif sent[1] is not None and abs(want[1] - sent[1]) <= tol:
            return   # Unchanged: rewriting tip params would reset its PI integral.
        self._send_tip(params, want, force=mode_change)

    def _send_tip(self, params, sent, force=False):
        now = self._now()
        if not force:
            if self._tip_future is not None and not self._tip_future.done():
                return
            rate = self.get_parameter('tip_param_rate').value
            if self._tip_sent_t is not None and now - self._tip_sent_t < 1.0 / rate:
                return
        if not self._tip_client.service_is_ready():
            self.supervisor.fault('control_mode parameter service unavailable')
            return
        future = self._tip_client.call_async(SetParametersAtomically.Request(parameters=params))
        future.add_done_callback(self._on_tip_result)
        self._tip_future, self._tip_sent, self._tip_sent_t = future, sent, now

    def _on_tip_result(self, future):
        try:
            result = future.result().result
        except Exception as exc:  # noqa: BLE001
            self.supervisor.fault(f'control_mode parameter call failed: {exc!r}')
            return
        if not result.successful:
            self._tip_sent = None
            self.supervisor.fault(f'control_mode rejected command: {result.reason}')


def main(args=None):
    rclpy.init(args=args)
    node = PolicyControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
