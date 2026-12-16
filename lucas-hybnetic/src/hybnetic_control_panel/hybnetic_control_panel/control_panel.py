#!/usr/bin/env python3
"""
HybNetic Control Panel
======================
A GUI node for testing the forward and inverse field models.

MODE 1 – Manual:
  You set magnet angles (deg) and coil current (A).
  The robot moves in simulation. The field model computes
  the resulting field and displays it.

MODE 2 – Inverse:
  You set a desired field (T) and target position (m).
  The inverse model computes the required magnet angles and
  coil current. The robot moves to those angles in simulation.

Threading:
  tkinter (the GUI library) needs to run in the main thread.
  rclpy.spin() (ROS2's heartbeat loop) needs to run continuously.
  Both are infinite loops, so we run ROS2 in a background thread.
  They share data through a threading.Lock — like a traffic light
  that prevents both threads from reading/writing at the same time.
"""

import csv
import math
import threading
import time
import tkinter as tk
from collections import deque
from datetime import datetime
from pathlib import Path
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image as PILImage, ImageTk

import rclpy
from rclpy.node import Node
from rcl_interfaces.srv import SetParameters, SetParametersAtomically
from rcl_interfaces.msg import Parameter, ParameterValue, ParameterType

from std_msgs.msg import Bool, Float64, Float64MultiArray
from sensor_msgs.msg import Image, JointState
from geometry_msgs.msg import Point, Pose2D, Vector3, PoseStamped
from hybnetic_interfaces.msg import MagneticInputs, ControlStatus
from .tip_control_tab import TipControlTab
from .policy_bar import PolicyBar


# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

# arm_controller/commands expects exactly 14 values:
#   indices 0-5  → arm joints joint_1 … joint_6 (we keep these at 0)
#   indices 6-9  → magnet_1 … magnet_4 angles (radians)
#   indices 10-13→ dummy joints (must mirror indices 6-9)
N_ARM_JOINTS = 6
N_MAGNETS = 4

COIL_MIN = -15.0   # Amperes
COIL_MAX =  15.0

PUBLISH_RATE_HZ = 20   # How often the GUI node sends commands (times/second)


# ──────────────────────────────────────────────────────────────────────────────
# ROS2 Node
# ──────────────────────────────────────────────────────────────────────────────

class ControlPanelNode(Node):
    """
    A ROS2 node that bridges the GUI and the simulation.

    In ROS2, a Node is the basic unit of computation. It can:
      - publish messages to topics  (sending data)
      - subscribe to topics         (receiving data)
      - call services               (request/response, like a function call)
      - read/write parameters       (configuration values)

    This node does all four.
    """

    def __init__(self):
        # 'control_panel' becomes the node's name visible in ros2 node list
        super().__init__('control_panel')

        self.declare_parameter('hardware_mode', False)
        self.hardware_mode = self.get_parameter('hardware_mode').value

        # ── Shared state (read by GUI thread, written by ROS2 thread) ──────
        # The lock ensures the two threads don't corrupt data by accessing
        # it simultaneously. Always acquire the lock before touching these.
        #
        # IMPORTANT: these must be initialized HERE (in the node), not in the
        # GUI. The timer starts firing immediately after the node is created,
        # before the GUI exists. If _timer_publish() runs before the GUI sets
        # these, it raises AttributeError and the process aborts.
        self.lock = threading.Lock()
        self.actual_field = [0.0, 0.0, 0.0]   # Bx, By, Bz in Tesla
        self.computed_angles = [0.0] * 4        # magnet angles from inverse model
        self.computed_current = 0.0             # coil current from inverse model
        self.mode = 'manual'                    # 'manual', 'inverse', or 'rotating'

        # Pending safety actions — set by GUI thread, executed by ROS timer thread
        self._pending_halt       = False
        self._pending_go_safe    = False
        self._pending_coil_enable  = False
        self._pending_coil_disable = False

        # Coil state (hardware mode only)
        self._coil_enabled        = False
        self._actual_coil_current = 0.0

        # ── Monitoring rolling buffers (10 s at up to 100 Hz = 1000 samples) ──
        # Written by ROS callbacks, read by MonitorWindow. Separate lock so
        # monitor reads don't stall the main control lock.
        _N = 1000
        self._monitor_lock = threading.Lock()
        self._m_t   = deque(maxlen=_N)                            # monotonic timestamps
        self._m_ang = [deque(maxlen=_N) for _ in range(4)]       # degrees
        self._m_vel = [deque(maxlen=_N) for _ in range(4)]       # rad/s (from JointState)
        self._m_eff = [deque(maxlen=_N) for _ in range(4)]       # effort (from JointState)
        self._c_t   = deque(maxlen=_N)                            # coil timestamps
        self._c_cur = deque(maxlen=_N)                            # coil current amperes

        # Rotating mode status (updated from /hybnetic/control_status)
        self.rotating_status = 'idle'
        self.tip_camera_pose = None
        self.tip_camera_received = None
        self.tip_pose_source = 'manual'
        self.tip_status = 'idle'
        self.tip_failed = False
        self.tip_target_angle = None
        self.tip_requested_torque = [0.0] * 3
        self.tip_modelled_torque = [0.0] * 3
        self.tip_desired_field = [0.0] * 3
        self.tip_modelled_field = [0.0] * 3

        # In hardware mode: don't publish until we've read real motor positions
        self.hw_initialized = False

        # Actual magnet angles read from /joint_states (hardware feedback)
        self.actual_magnet_angles_deg = [0.0, 0.0, 0.0, 0.0]

        # Defaults used by the timer before the GUI connects its sliders
        self.manual_angles_deg = [0.0, 0.0, 0.0, 0.0]
        self.manual_current = 0.0
        self.target_position = [0.0, 0.0, 0.05]
        # Current arm joint positions read from /joint_states.
        # Used to pass arm positions through unchanged in manual mode
        # so the arm stays at whatever pose it was given at startup.
        # self.arm_joint_positions = [0.0] * N_ARM_JOINTS
        self.arm_joint_positions = [0.0, -1.5707963, 2.356, -3.1416, 0.785,-1.5707963]
        # Joint names as reported by joint_state_broadcaster (needed to map
        # positions to the right indices — order is not guaranteed)
        self._arm_joint_names = [
            'joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6']

        # ── Publishers ───────────────────────────────────────────────────────
        # A publisher sends messages to a topic at any time we choose.
        # Queue size of 1 means: keep only the latest message if the
        # receiver is slow. Fine for real-time control commands.

        # In sim mode: Float64MultiArray to /arm_controller/commands
        # In hardware mode: JointState to /el6_canopen/cmd
        if self.hardware_mode:
            self.pub_commands = self.create_publisher(
                JointState, '/el6_canopen/cmd', 1)
        else:
            self.pub_commands = self.create_publisher(
                Float64MultiArray, '/arm_controller/commands', 1)

        # Sends magnet angles + coil current to the field model
        # (so forward_field_mapping knows what inputs to compute field for)
        self.pub_magnetic_inputs = self.create_publisher(
            MagneticInputs, '/hybnetic/magnetic_inputs', 1)

        # Sends the target position where we want to know/control the field
        self.pub_position = self.create_publisher(
            Point, '/hybnetic/field_position', 1)

        # ── Subscribers ──────────────────────────────────────────────────────
        # A subscriber registers a callback function that ROS2 calls
        # automatically whenever a new message arrives on that topic.

        # Receives the field computed by forward_field_mapping
        self.create_subscription(
            Vector3, '/hybnetic/actual_field_vector',
            self._cb_actual_field, 1)

        # Receives the commands the inverse model is sending to the arm.
        # In inverse mode, we read these to display what angles were computed.
        self.create_subscription(
            MagneticInputs, '/hybnetic/magnetic_inputs',
            self._cb_magnetic_inputs, 1)

        # Reads current joint positions from the controller.
        # We use the arm joint positions (joint_1-6) to pass them through
        # unchanged when publishing in manual mode — arm stays at home pose.
        self.create_subscription(
            JointState, '/joint_states',
            self._cb_joint_states, 1)

        # Receives measured coil current from coil_canopen_node (hardware only).
        self.create_subscription(
            Float64, '/hybnetic/actual_coil_current',
            self._cb_actual_coil_current, 10)

        # Receives achieved force from control_mode_node (force mode)
        self.achieved_force = [0.0, 0.0, 0.0]
        self.force_status = 'idle'
        self.create_subscription(
            Vector3, '/hybnetic/achieved_force',
            self._cb_achieved_force, 1)

        # Receives the merged control_mode node's unified status — replaces the
        # old separate /hybnetic/rotating_field_status + /hybnetic/force_control_status
        # String topics (field/inverse mode had no status of any kind before).
        self.create_subscription(
            ControlStatus, '/hybnetic/control_status',
            self._cb_control_status, 1)

        # ── Safety service clients (always created; no-ops in sim if services absent) ──
        from std_srvs.srv import Trigger
        self.halt_client         = self.create_client(Trigger, '/el6_canopen/halt')
        self.go_safe_client      = self.create_client(Trigger, '/el6_canopen/go_safe')
        self.freeze_client       = self.create_client(Trigger, '/el6_canopen/freeze_now')
        self.disable_all_client  = self.create_client(Trigger, '/el6_canopen/disable_all')
        self.coil_enable_client  = self.create_client(Trigger, '/coil_canopen/enable')
        self.coil_disable_client = self.create_client(Trigger, '/coil_canopen/disable')

        # ── Service clients for parameter control ─────────────────────────
        # One merged node now owns field/force/rotating control; the `mode`
        # parameter selects which is active (mutual exclusion is structural,
        # not GUI-enforced), so there is only one param client + one solve
        # trigger client instead of 3 + 1.
        self.control_param_client = self.create_client(
            SetParameters, '/control_mode/set_parameters')
        self.control_atomic_param_client = self.create_client(
            SetParametersAtomically, '/control_mode/set_parameters_atomically')
        self.create_subscription(
            Float64, '/hybnetic/tip/desired_angle', self._cb_tip_target_angle, 1)
        self.create_subscription(
            PoseStamped, '/hybnetic/tracker/tip_pose', self._cb_tip_camera_pose, 1)
        self.create_subscription(
            Vector3, '/hybnetic/tip/requested_torque', self._cb_tip_requested_torque, 1)
        self.create_subscription(
            Vector3, '/hybnetic/tip/modelled_torque', self._cb_tip_modelled_torque, 1)
        self.create_subscription(
            Vector3, '/hybnetic/desired_field_vector', self._cb_tip_desired_field, 1)
        self.control_force_solve_client = self.create_client(
            Trigger, '/control_mode/force_solve')

        # ── Position controller integration ───────────────────────────────
        self._debug_image: np.ndarray | None = None
        self._raw_image:   np.ndarray | None = None
        self._debug_image_lock = threading.Lock()
        self._tracker_pose: Pose2D | None = None
        self._tracked_pos_mm: Point | None = None
        self._pos_tab_active       = False  # set by GUI; skips image processing on other tabs
        self._pos_ctrl_enabled     = False  # set by GUI; suppresses timer field_position publish
        self._force_tracked_active = False  # set by GUI; lets FLIR tracker own field_position

        self.create_subscription(
            Image,  '/hybnetic/tracker/debug_image', self._cb_debug_image, 1)
        self.create_subscription(
            Image,  '/hybnetic/tracker/raw_image',   self._cb_raw_image,   1)
        self.create_subscription(
            Pose2D, '/hybnetic/tracker/pose',        self._cb_tracker_pose, 10)
        self.create_subscription(
            Point,  '/hybnetic/tracker/position_mm', self._cb_tracked_pos, 10)

        self._pos_target_pub  = self.create_publisher(Pose2D,  '/hybnetic/position_target',  1)
        self._pos_enabled_pub = self.create_publisher(Bool,    '/hybnetic/position_enabled', 1)
        self._pos_B_mag_pub   = self.create_publisher(Float64, '/hybnetic/B_mag',            1)

        # Parameter service client for live tracker tuning
        self._tracker_param_client = self.create_client(
            SetParameters, '/camera_tracker/set_parameters')
        self._flir_tracker_param_client = self.create_client(
            SetParameters, '/flir_tracker/set_parameters')

        # Controller state (rotation axis + omega from position_controller)
        self._rotation_axis: tuple = (0.0, 0.0, 1.0)
        self._omega: float = 0.0
        self.create_subscription(
            Vector3, '/hybnetic/rotation_axis', self._cb_rotation_axis, 1)
        self.create_subscription(
            Float64, '/hybnetic/omega',          self._cb_omega,          1)

        # Commanded motor velocities (from rotating_field_node → /el6_canopen/cmd)
        # Stored in solver index order [0,1,2,3].
        self._cmd_vel_hw: list[float] = [0.0] * 4
        self.create_subscription(
            JointState, '/el6_canopen/cmd', self._cb_cmd_vel, 1)

        # Commanded field magnitude (from /hybnetic/B_mag publisher)
        self._B_mag_cmd: float = 5e-3
        self.create_subscription(
            Float64, '/hybnetic/B_mag', self._cb_B_mag_cmd, 1)

        self._pos_ctrl_param_client = self.create_client(
            SetParameters, '/position_controller/set_parameters')

        # ── Timer: publishes commands at a fixed rate in manual mode ──────
        # create_timer(period_seconds, callback_function)
        # Every 1/PUBLISH_RATE_HZ seconds, _timer_publish() is called.
        period = 1.0 / PUBLISH_RATE_HZ
        self.create_timer(period, self._timer_publish)

        self.get_logger().info('Control panel node started.')

    # ── Subscriber callbacks ─────────────────────────────────────────────────

    def _cb_actual_field(self, msg: Vector3):
        """Called automatically when a new field vector arrives."""
        with self.lock:
            self.actual_field = [msg.x, msg.y, msg.z]

    def _cb_magnetic_inputs(self, msg: MagneticInputs):
        """Called automatically when magnetic_inputs is published.
        In inverse mode, this tells us what the inverse model computed."""
        with self.lock:
            if len(msg.magnet_angles) == 4:
                self.computed_angles = list(msg.magnet_angles)
                self.computed_current = msg.coil_current

    def _cb_actual_coil_current(self, msg: Float64):
        with self.lock:
            self._actual_coil_current = msg.data
        with self._monitor_lock:
            self._c_t.append(time.monotonic())
            self._c_cur.append(msg.data)

    def _cb_achieved_force(self, msg: Vector3):
        with self.lock:
            self.achieved_force = [msg.x, msg.y, msg.z]

    def _cb_control_status(self, msg: ControlStatus):
        """Unified status from control_mode_node — status_text is only relevant
        for whichever mode it names, so only update the matching display field
        (keeps the last-known text visible for a mode after it goes inactive,
        matching the old per-mode String topics' behavior)."""
        with self.lock:
            if msg.mode == 'rotating':
                self.rotating_status = msg.status_text
            elif msg.mode == 'force':
                self.force_status = msg.status_text
            elif msg.mode == 'tip_control':
                self.tip_status = msg.status_text
                self.tip_failed = msg.sub_state == 'failed'
                self.tip_modelled_field = [msg.achieved_field.x, msg.achieved_field.y,
                                          msg.achieved_field.z]

    def _cb_tip_camera_pose(self, msg):
        p, q = msg.pose.position, msg.pose.orientation
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        age = self.get_clock().now().nanoseconds * 1e-9 - stamp
        if (msg.header.frame_id != 'T'
                or not all(math.isfinite(v) for v in (p.x, p.y, p.z, q.x, q.y, q.z, q.w))
                or abs(q.x) > 1e-6 or abs(q.z) > 1e-6
                or abs(q.y*q.y + q.w*q.w - 1.0) > 1e-3
                or not 0.0 <= age <= 1.0):
            with self.lock:
                self.tip_camera_pose = None
            return
        with self.lock:
            self.tip_camera_pose = ([p.x, p.y, p.z], 2 * math.atan2(q.y, q.w), stamp)
            self.tip_camera_received = time.monotonic()

    def _cb_tip_target_angle(self, msg):
        if math.isfinite(msg.data):
            with self.lock:
                self.tip_target_angle = msg.data

    def _cb_tip_requested_torque(self, msg):
        with self.lock:
            self.tip_requested_torque = [msg.x, msg.y, msg.z]

    def _cb_tip_modelled_torque(self, msg):
        with self.lock:
            self.tip_modelled_torque = [msg.x, msg.y, msg.z]

    def _cb_tip_desired_field(self, msg):
        with self.lock:
            if self.mode == 'tip_control':
                self.tip_desired_field = [msg.x, msg.y, msg.z]

    def _cb_debug_image(self, msg: Image):
        if not self._pos_tab_active:
            return   # skip 3 MB processing on every frame while on other tabs
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        bgr = arr.reshape(msg.height, msg.width, 3).copy()
        with self._debug_image_lock:
            self._debug_image = bgr

    def _cb_raw_image(self, msg: Image):
        if not self._pos_tab_active:
            return
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        bgr = arr.reshape(msg.height, msg.width, 3).copy()
        with self._debug_image_lock:
            self._raw_image = bgr

    def _cb_tracker_pose(self, msg: Pose2D):
        with self.lock:
            self._tracker_pose = msg

    def _cb_tracked_pos(self, msg: Point):
        with self.lock:
            self._tracked_pos_mm = msg

    def _cb_rotation_axis(self, msg: Vector3):
        with self.lock:
            self._rotation_axis = (msg.x, msg.y, msg.z)

    def _cb_omega(self, msg: Float64):
        with self.lock:
            self._omega = msg.data

    def _cb_cmd_vel(self, msg: JointState):
        # Map hardware joint names → solver index order
        _name_to_solver = {'joint1': 0, 'joint3': 1, 'joint2': 2, 'joint4': 3}
        vel_map = dict(zip(msg.name, msg.velocity)) if msg.velocity else {}
        with self.lock:
            for name, idx in _name_to_solver.items():
                if name in vel_map:
                    self._cmd_vel_hw[idx] = vel_map[name]

    def _cb_B_mag_cmd(self, msg: Float64):
        with self.lock:
            self._B_mag_cmd = float(msg.data)

    def set_tracker_param(self, name: str, value):
        """Push a single parameter to the camera_tracker node."""
        if not self._tracker_param_client.service_is_ready():
            return
        from rcl_interfaces.msg import Parameter, ParameterValue, ParameterType
        p = Parameter()
        p.name = name
        pv = ParameterValue()
        if isinstance(value, bool):
            pv.type = ParameterType.PARAMETER_BOOL
            pv.bool_value = value
        elif isinstance(value, int):
            pv.type = ParameterType.PARAMETER_INTEGER
            pv.integer_value = value
        elif isinstance(value, float):
            pv.type = ParameterType.PARAMETER_DOUBLE
            pv.double_value = value
        p.value = pv
        from rcl_interfaces.srv import SetParameters
        req = SetParameters.Request()
        req.parameters = [p]
        self._tracker_param_client.call_async(req)

    def set_flir_tracker_param(self, name: str, value):
        """Push a single parameter to the flir_tracker node."""
        if not self._flir_tracker_param_client.service_is_ready():
            self.get_logger().warn('flir_tracker param service not ready')
            return
        p = Parameter()
        p.name = name
        pv = ParameterValue()
        if isinstance(value, bool):
            pv.type = ParameterType.PARAMETER_BOOL
            pv.bool_value = value
        elif isinstance(value, int):
            pv.type = ParameterType.PARAMETER_INTEGER
            pv.integer_value = value
        elif isinstance(value, float):
            pv.type = ParameterType.PARAMETER_DOUBLE
            pv.double_value = value
        p.value = pv
        req = SetParameters.Request()
        req.parameters = [p]
        self._flir_tracker_param_client.call_async(req)

    def set_position_ctrl_param(self, name: str, value):
        """Push a single parameter to the position_controller node."""
        if not self._pos_ctrl_param_client.service_is_ready():
            return
        p = Parameter()
        p.name = name
        pv = ParameterValue()
        if isinstance(value, bool):
            pv.type = ParameterType.PARAMETER_BOOL
            pv.bool_value = value
        elif isinstance(value, int):
            pv.type = ParameterType.PARAMETER_INTEGER
            pv.integer_value = value
        elif isinstance(value, float):
            pv.type = ParameterType.PARAMETER_DOUBLE
            pv.double_value = value
        p.value = pv
        req = SetParameters.Request()
        req.parameters = [p]
        self._pos_ctrl_param_client.call_async(req)

    def publish_position_target(self, x: float, y: float):
        msg = Pose2D()
        msg.x, msg.y = x, y
        self._pos_target_pub.publish(msg)

    def publish_position_enabled(self, enabled: bool):
        self._pos_ctrl_enabled = enabled
        msg = Bool()
        msg.data = enabled
        self._pos_enabled_pub.publish(msg)

    def publish_pos_B_mag(self, value: float):
        msg = Float64()
        msg.data = value
        self._pos_B_mag_pub.publish(msg)

    def _cb_joint_states(self, msg: JointState):
        """Read current arm joint positions so we can echo them back unchanged.
        /joint_states contains ALL joints in arbitrary order, so we look up
        each arm joint by name rather than assuming a fixed index.
        In hardware mode, also initialize magnet angles from real feedback."""
        positions  = dict(zip(msg.name, msg.position))
        velocities = dict(zip(msg.name, msg.velocity))  if msg.velocity else {}
        efforts    = dict(zip(msg.name, msg.effort))    if msg.effort    else {}

        with self.lock:
            for i, name in enumerate(self._arm_joint_names):
                if name in positions:
                    self.arm_joint_positions[i] = positions[name]

            # Always update actual angles from feedback
            magnet_map = {
                'magnet_1_joint': 0, 'magnet_2_joint': 1,
                'magnet_3_joint': 2, 'magnet_4_joint': 3,
            }
            for joint_name, idx in magnet_map.items():
                if joint_name in positions:
                    self.actual_magnet_angles_deg[idx] = math.degrees(positions[joint_name]) % 360.0

            # On first joint state, sync manual target angles to real positions
            if not self.hw_initialized:
                self.manual_angles_deg = list(self.actual_magnet_angles_deg)
                self.hw_initialized = True

        # Feed monitoring buffers — accept both URDF names (simulation) and
        # short names published by el6_canopen_node in hardware mode.
        _urdf_names = ['magnet_1_joint', 'magnet_2_joint',
                       'magnet_3_joint', 'magnet_4_joint']
        _hw_names   = ['joint1', 'joint2', 'joint3', 'joint4']
        magnet_names = (_urdf_names
                        if any(n in positions for n in _urdf_names)
                        else _hw_names)
        t = time.monotonic()
        with self._monitor_lock:
            self._m_t.append(t)
            for i, name in enumerate(magnet_names):
                self._m_ang[i].append(math.degrees(positions.get(name, 0.0)))
                self._m_vel[i].append(velocities.get(name, 0.0))
                self._m_eff[i].append(efforts.get(name, 0.0))

    # ── Timer callback: the heartbeat of manual mode ─────────────────────────

    def _timer_publish(self):
        """
        Called PUBLISH_RATE_HZ times per second.
        In manual mode: send current slider values to the robot.
        In both modes: send the current position target.
        In inverse mode: the inverse_field_mapping node handles commands.
        """
        with self.lock:
            mode = self.mode
            position = self.target_position[:]
            pending_halt         = self._pending_halt
            pending_go_safe      = self._pending_go_safe
            pending_coil_enable  = self._pending_coil_enable
            pending_coil_disable = self._pending_coil_disable
            if pending_halt:         self._pending_halt = False
            if pending_go_safe:      self._pending_go_safe = False
            if pending_coil_enable:  self._pending_coil_enable = False
            if pending_coil_disable: self._pending_coil_disable = False

        from std_srvs.srv import Trigger

        # Safety actions — executed here so service calls happen in the ROS thread.
        # In sim the services don't exist; call_async is harmless (future never resolves).
        if pending_halt:
            self.set_mode('off')
            self.halt_client.call_async(Trigger.Request())
            self.coil_disable_client.call_async(Trigger.Request())
            with self.lock:
                self._coil_enabled = False
            return
        if pending_go_safe:
            self.set_mode('off')
            self.go_safe_client.call_async(Trigger.Request())
            return
        if pending_coil_enable:
            self.coil_enable_client.call_async(Trigger.Request())
            with self.lock:
                self._coil_enabled = True
        if pending_coil_disable:
            self.coil_disable_client.call_async(Trigger.Request())
            with self.lock:
                self._coil_enabled = False

        # Publish field_position — this node is the sole publisher of the topic.
        # In Force+Tracked mode forward the camera position; otherwise use the
        # manual target.  Suppress entirely when position_controller is active
        # (it owns field_position) or when the Position tab is shown (avoids
        # publishing a stale manual value while the tab is animating).
        if not self._pos_ctrl_enabled and not self._pos_tab_active:
            pos_msg = Point()
            if mode == 'tip_control' and self.tip_pose_source == 'camera':
                with self.lock:
                    pose = self.tip_camera_pose
                    received = self.tip_camera_received
                now = self.get_clock().now().nanoseconds * 1e-9
                if (pose is not None and received is not None
                        and 0.0 <= now - pose[2] <= 1.0
                        and time.monotonic() - received <= 1.0):
                    pos_msg.x, _, pos_msg.z = pose[0]
                    pos_msg.y = position[1]  # Applied manual depth for camera tip control.
                    self.pub_position.publish(pos_msg)
            elif self._force_tracked_active:
                with self.lock:
                    tracked = self._tracked_pos_mm
                if tracked is not None:
                    pos_msg.x = tracked.x / 1000.0
                    pos_msg.y = tracked.y / 1000.0
                    pos_msg.z = tracked.z / 1000.0
                    self.pub_position.publish(pos_msg)
                # if no tracked pos yet, publish nothing (avoid stale manual pos)
            else:
                pos_msg.x, pos_msg.y, pos_msg.z = position
                self.pub_position.publish(pos_msg)

        if mode == 'manual':
            if self.hardware_mode:
                # Hardware: only publish motor commands on user interaction.
                # Only publish magnetic_inputs when this panel enabled the coil —
                # if another node (e.g. characterization) owns the coil, stay silent
                # so we don't flood the coil driver with 0 A commands.
                # Also stay silent when position_controller owns the coil via
                # rotating_field_node — publishing 0 A here would fight it.
                with self.lock:
                    angles_rad = [math.radians(a) for a in self.manual_angles_deg]
                    current = self.manual_current
                    coil_enabled = self._coil_enabled
                if coil_enabled and not self._pos_ctrl_enabled:
                    mi = MagneticInputs()
                    mi.magnet_angles = angles_rad
                    mi.coil_current = current
                    self.pub_magnetic_inputs.publish(mi)
            else:
                # Sim: suppress manual commands while position controller is active —
                # rotating_field_node owns both motors and coil in that case.
                if not self._pos_ctrl_enabled:
                    self._publish_manual_commands()

    def _publish_manual_commands(self):
        """
        Build and send commands from current slider state.
        Also send the MagneticInputs so forward_field_mapping can compute field.
        """
        with self.lock:
            angles_rad = [math.radians(a) for a in self.manual_angles_deg]
            current = self.manual_current
            arm_positions = self.arm_joint_positions[:]

        if self.hardware_mode:
            # Hardware: send JointState to /el6_canopen/cmd
            cmd = JointState()
            cmd.header.stamp = self.get_clock().now().to_msg()
            # New global numbering: Magnet1→joint1, Magnet2→joint3, Magnet3→joint2, Magnet4→joint4
            cmd.name = ['joint1', 'joint3', 'joint2', 'joint4']
            cmd.position = angles_rad
            self.pub_commands.publish(cmd)
        else:
            # Sim: send 14-element Float64MultiArray to /arm_controller/commands
            # [j1,j2,j3,j4,j5,j6, m1,m2,m3,m4, m1,m2,m3,m4]
            cmd = Float64MultiArray()
            cmd.data = arm_positions + angles_rad + angles_rad
            self.pub_commands.publish(cmd)

        # Always publish MagneticInputs so the field model is informed
        mi = MagneticInputs()
        mi.magnet_angles = angles_rad
        mi.coil_current = current
        self.pub_magnetic_inputs.publish(mi)

    def halt_hardware(self):
        with self.lock:
            self._pending_halt = True

    def go_safe_hardware(self):
        with self.lock:
            self._pending_go_safe = True

    def toggle_coil(self):
        with self.lock:
            if self._coil_enabled:
                self._pending_coil_disable = True
            else:
                self._pending_coil_enable = True

    def publish_position_only(self, x, y, z):
        """Used by inverse mode when the user changes the target position."""
        if self._pos_ctrl_enabled:
            return  # position_controller owns field_position while active
        pos_msg = Point()
        pos_msg.x, pos_msg.y, pos_msg.z = float(x), float(y), float(z)
        self.pub_position.publish(pos_msg)

    # ── Parameter service calls ──────────────────────────────────────────────

    def set_mode(self, mode: str):
        """Set control_mode_node's `mode` parameter ('off'|'field'|'force'|'rotating').

        Replaces the old set_inverse_enabled/set_rotating_node_enabled/
        set_force_node_enabled trio — since the merged node holds a single mode
        enum, setting it to one value *is* the act of disabling the others; no
        more disable-A-disable-B-enable-C dance is needed at the call sites.
        """
        if not self.control_param_client.service_is_ready():
            self.get_logger().warn('control_mode param service not ready')
            return
        param = Parameter()
        param.name = 'mode'
        param.value = ParameterValue(
            type=ParameterType.PARAMETER_STRING, string_value=mode)
        request = SetParameters.Request()
        request.parameters = [param]
        future = self.control_param_client.call_async(request)
        future.add_done_callback(
            lambda f: self.get_logger().info(f"control_mode mode={mode}"))

    def set_field_desired_field(self, bx, by, bz):
        """Update the desired field parameter on control_mode_node (field mode)."""
        if not self.control_param_client.service_is_ready():
            return
        param = Parameter()
        param.name = 'field.desired_field'
        param.value = ParameterValue(
            type=ParameterType.PARAMETER_DOUBLE_ARRAY,
            double_array_value=[float(bx), float(by), float(bz)])
        request = SetParameters.Request()
        request.parameters = [param]
        self.control_param_client.call_async(request)

    # ── control_mode_node: rotating mode ─────────────────────────────────────

    def set_rotating_node_params(self, axis, B_mag: float, omega: float,
                                 k_phase: float):
        """Push axis, B_mag, omega, k_phase to control_mode_node's rotating mode."""
        if not self.control_param_client.service_is_ready():
            self.get_logger().warn('control_mode param service not ready')
            return
        params = []
        for name, ptype, val in [
            ('rotating.rotation_axis', ParameterType.PARAMETER_DOUBLE_ARRAY,
             [float(axis[0]), float(axis[1]), float(axis[2])]),
            ('rotating.B_mag',  ParameterType.PARAMETER_DOUBLE, float(B_mag)),
            ('rotating.omega',  ParameterType.PARAMETER_DOUBLE, float(omega)),
            ('rotating.k_phase', ParameterType.PARAMETER_DOUBLE, float(k_phase)),
        ]:
            p = Parameter()
            p.name = name
            if ptype == ParameterType.PARAMETER_DOUBLE_ARRAY:
                p.value = ParameterValue(
                    type=ptype, double_array_value=val)
            else:
                p.value = ParameterValue(
                    type=ptype, double_value=val)
            params.append(p)
        req = SetParameters.Request()
        req.parameters = params
        self.control_param_client.call_async(req)

    # ── control_mode_node: force mode ────────────────────────────────────────

    def set_force_ctrl_param(self, name: str, value):
        """Push a single parameter (target_position/desired_direction/target_source)
        to control_mode_node's force mode."""
        if not self.control_param_client.service_is_ready():
            self.get_logger().warn('control_mode param service not ready')
            return
        p = Parameter()
        p.name = f'force.{name}'
        pv = ParameterValue()
        if isinstance(value, bool):
            pv.type = ParameterType.PARAMETER_BOOL
            pv.bool_value = value
        elif isinstance(value, str):
            pv.type = ParameterType.PARAMETER_STRING
            pv.string_value = value
        elif isinstance(value, (list, tuple)):
            pv.type = ParameterType.PARAMETER_DOUBLE_ARRAY
            pv.double_array_value = [float(v) for v in value]
        elif isinstance(value, float):
            pv.type = ParameterType.PARAMETER_DOUBLE
            pv.double_value = value
        p.value = pv
        req = SetParameters.Request()
        req.parameters = [p]
        self.control_param_client.call_async(req)


# ──────────────────────────────────────────────────────────────────────────────
# Live Monitor Window
# ──────────────────────────────────────────────────────────────────────────────

class MonitorWindow:
    """Separate window showing 10-second rolling plots of magnet state + coil current."""

    COLORS = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']
    LABELS = ['M1', 'M2', 'M3', 'M4']
    UPDATE_MS = 150   # redraw every 150 ms (~6 Hz) — smooth without high CPU

    def __init__(self, parent, node: 'ControlPanelNode'):
        try:
            import matplotlib
            matplotlib.use('TkAgg')
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        except ImportError:
            from tkinter import messagebox
            messagebox.showerror('Missing package',
                'matplotlib is required.\n\npip3 install matplotlib')
            return

        self.node  = node
        self._alive = True

        self.win = tk.Toplevel(parent)
        self.win.title('Live Monitor — 10 s rolling window')
        self.win.geometry('1000x600')
        self.win.protocol('WM_DELETE_WINDOW', self._close)

        # ── 2×2 figure layout ─────────────────────────────────────────────────
        fig = Figure(figsize=(10, 6), tight_layout=True)

        self._ax_coil   = fig.add_subplot(2, 2, 1)   # top-left
        self._ax_angle  = fig.add_subplot(2, 2, 2)   # top-right
        self._ax_vel    = fig.add_subplot(2, 2, 3)   # bottom-left
        self._ax_effort = fig.add_subplot(2, 2, 4)   # bottom-right

        # Configure axes
        for ax, ylabel, title in [
            (self._ax_coil,   'Current (A)',   'Coil Current'),
            (self._ax_angle,  'Angle (°)',     'Magnet Angles'),
            (self._ax_vel,    'Velocity (rad/s)', 'Magnet Velocities'),
            (self._ax_effort, 'Torque (% rated)', 'Magnet Torque'),
        ]:
            ax.set_xlim(-10, 0)
            ax.set_ylabel(ylabel, fontsize=8)
            ax.set_xlabel('Time (s)', fontsize=7)
            ax.set_title(title, fontsize=8, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.tick_params(labelsize=7)

        self._ax_coil.axhline(0, color='gray', lw=0.5, zorder=0)

        # ── Create line objects (updated in place for smooth animation) ────────
        self._line_coil = self._ax_coil.plot(
            [], [], color='purple', lw=1.5, label='coil')[0]

        self._lines_angle  = [
            self._ax_angle.plot([], [], color=c, label=l, lw=1)[0]
            for c, l in zip(self.COLORS, self.LABELS)]
        self._lines_vel    = [
            self._ax_vel.plot([], [], color=c, lw=1)[0]
            for c in self.COLORS]
        self._lines_effort = [
            self._ax_effort.plot([], [], color=c, lw=1)[0]
            for c in self.COLORS]

        self._ax_angle.legend(loc='upper left', fontsize=7, ncol=4, framealpha=0.6)
        self._ax_coil.legend(loc='upper left', fontsize=7, framealpha=0.6)

        canvas = FigureCanvasTkAgg(fig, master=self.win)
        canvas.get_tk_widget().pack(fill='both', expand=True, padx=4, pady=4)
        self._canvas = canvas
        self._all_axes = [self._ax_coil, self._ax_angle,
                          self._ax_vel, self._ax_effort]

        self._update()

    def _update(self):
        if not self._alive:
            return

        # Snapshot monitoring buffers (hold lock briefly)
        with self.node._monitor_lock:
            m_t   = list(self.node._m_t)
            angles = [list(q) for q in self.node._m_ang]
            vels   = [list(q) for q in self.node._m_vel]
            efforts= [list(q) for q in self.node._m_eff]
            c_t   = list(self.node._c_t)
            coil  = list(self.node._c_cur)

        def rel(timestamps):
            """Convert absolute timestamps to seconds-before-now."""
            if not timestamps:
                return []
            t_now = timestamps[-1]
            return [t - t_now for t in timestamps]

        m_rel = rel(m_t)
        c_rel = rel(c_t)
        n_m   = len(m_rel)
        n_c   = min(len(c_rel), len(coil))

        # Update coil line
        self._line_coil.set_data(c_rel[:n_c], coil[:n_c])

        # Update magnet lines
        for i in range(4):
            self._lines_angle[i].set_data(m_rel, angles[i][:n_m])
            self._lines_vel[i].set_data(m_rel, vels[i][:n_m])
            self._lines_effort[i].set_data(m_rel, efforts[i][:n_m])

        # Rescale Y on each axis to fit data, keep X fixed at [-10, 0]
        for ax in self._all_axes:
            ax.relim()
            ax.autoscale_view(scalex=False)

        try:
            self._canvas.draw_idle()
        except Exception:
            pass

        self.win.after(self.UPDATE_MS, self._update)

    def _close(self):
        self._alive = False
        self.win.destroy()




# ──────────────────────────────────────────────────────────────────────────────
# GUI
# ──────────────────────────────────────────────────────────────────────────────

class ControlPanelGUI:
    """
    The tkinter GUI window.

    tkinter is Python's built-in GUI library. The key concepts:
      - tk.Tk()          → the main window
      - ttk.Notebook()   → a tabbed panel (our two modes)
      - tk.Scale()       → a slider widget
      - tk.Entry()       → a text input box
      - tk.Label()       → displays text
      - tk.StringVar()   → a variable that auto-updates labels when it changes
    """

    def __init__(self, node: ControlPanelNode):
        self.node = node

        # ── Main window ──────────────────────────────────────────────────────
        self.root = tk.Tk()
        self.root.title('HybNetic Control Panel')
        self.root.resizable(False, False)
        # X button → safe shutdown (go to safe position, then launch shuts everything down)
        self.root.protocol('WM_DELETE_WINDOW', self._on_window_close)
        # Ctrl+Shift+C → emergency stop (immediate disable, no motion)
        self.root.bind('<Control-C>', lambda _e: self._on_emergency_stop())

        # ── Tabs ─────────────────────────────────────────────────────────────
        self.notebook = ttk.Notebook(self.root)
        notebook = self.notebook
        notebook.pack(fill='both', expand=True, padx=10, pady=10)

        manual_frame   = ttk.Frame(notebook, padding=10)
        inverse_frame  = ttk.Frame(notebook, padding=10)
        rotating_frame = ttk.Frame(notebook, padding=10)
        pos_ctrl_frame = ttk.Frame(notebook, padding=10)
        force_frame    = ttk.Frame(notebook, padding=10)
        tip_frame      = ttk.Frame(notebook, padding=10)
        notebook.add(manual_frame,   text='  Manual Control  ')
        notebook.add(inverse_frame,  text='  Inverse Control  ')
        notebook.add(rotating_frame, text='  Rotating Field  ')
        notebook.add(pos_ctrl_frame, text='  Position Control  ')
        notebook.add(force_frame,    text='  Force Control  ')
        notebook.add(tip_frame,      text='  Tip Control  ')

        # Bind tab-switch event to enable/disable inverse_field_mapping
        notebook.bind('<<NotebookTabChanged>>',
                      lambda e: self._on_tab_changed(notebook))

        self._build_manual_tab(manual_frame)
        self._build_inverse_tab(inverse_frame)
        self._build_rotating_tab(rotating_frame)
        self._build_position_tab(pos_ctrl_frame)
        self._build_force_tab(force_frame)
        self._tip_tab = TipControlTab(tip_frame, self.node)

        # Safety buttons (always shown; no-ops in sim where services are absent)
        hw_frame = ttk.Frame(self.root)
        hw_frame.pack(pady=(0, 8))
        tk.Button(
            hw_frame, text='⛔  HALT ALL',
            font=('', 12, 'bold'), bg='#cc0000', fg='white',
            width=14, height=1,
            command=self._on_halt
        ).pack(side='left', padx=6)
        ttk.Button(
            hw_frame, text='Go Safe',
            width=12,
            command=self._on_go_safe
        ).pack(side='left', padx=6)
        tk.Button(
            hw_frame, text='⚡ Emergency Stop',
            font=('', 11, 'bold'), bg='#ff6600', fg='white',
            width=16, height=1,
            command=self._on_emergency_stop
        ).pack(side='left', padx=6)
        self._coil_btn = tk.Button(
            hw_frame, text='Coil OFF',
            font=('', 11, 'bold'), bg='#444444', fg='white',
            width=12, height=1,
            command=self.node.toggle_coil
        )
        self._coil_btn.pack(side='left', padx=6)
        ttk.Button(
            hw_frame, text='📊 Monitor',
            width=10,
            command=self._open_monitor
        ).pack(side='left', padx=6)
        self._monitor_win = None

        # Pluggable policy controller (hybnetic_policy_control): status + takeover
        self._policy_bar = PolicyBar(self.root, self.node)

        # Start the display refresh loop
        self._refresh_display()

    # ── Manual tab ───────────────────────────────────────────────────────────

    def _build_manual_tab(self, parent):
        # Issue 2 fix: store manual position entries separately so they don't
        # get overwritten when _build_position_section is called for inverse tab
        row = 0

        ttk.Label(parent, text='Magnet Angles (degrees)',
                  font=('', 10, 'bold')).grid(row=row, column=0, columnspan=3,
                                              pady=(0, 6), sticky='w')
        row += 1

        # Four magnet angle inputs.
        # A slider can only represent a bounded range — useless for continuous
        # rotation. Instead we use an Entry (type any value) plus step buttons
        # for ±1° and ±10° increments.
        #
        # Internally manual_angles_deg stores the ABSOLUTE angle (unbounded).
        # The display shows abs_angle % 360 so it always reads 0–360°.
        self.angle_displays = []        # StringVar for target angle entry
        self.actual_angle_vars = []     # StringVar for actual angle readback (hardware only)
        for i in range(4):
            ttk.Label(parent, text=f'Magnet {i+1}:').grid(
                row=row, column=0, sticky='e', padx=(0, 6))

            frame = ttk.Frame(parent)
            frame.grid(row=row, column=1, columnspan=2, sticky='w', padx=4)

            # Step buttons
            ttk.Button(frame, text='−10°', width=5,
                       command=lambda i=i: self._on_angle_step(i, -10)).pack(side='left')
            ttk.Button(frame, text='−1°', width=4,
                       command=lambda i=i: self._on_angle_step(i, -1)).pack(side='left', padx=(2, 6))

            # Target angle entry
            entry_var = tk.StringVar(value='0.0')
            entry = ttk.Entry(frame, textvariable=entry_var, width=7, justify='center')
            entry.pack(side='left')
            entry.bind('<Return>', lambda e, i=i: self._on_angle_entry(i))
            entry.bind('<FocusOut>', lambda e, i=i: self._on_angle_entry(i))

            ttk.Label(frame, text='°').pack(side='left', padx=(1, 6))
            ttk.Button(frame, text='+1°', width=4,
                       command=lambda i=i: self._on_angle_step(i, +1)).pack(side='left')
            ttk.Button(frame, text='+10°', width=5,
                       command=lambda i=i: self._on_angle_step(i, +10)).pack(side='left', padx=(2, 0))

            # Actual angle readback
            actual_var = tk.StringVar(value='—')
            self.actual_angle_vars.append(actual_var)
            ttk.Label(frame, text='  Actual:').pack(side='left', padx=(10, 2))
            ttk.Label(frame, textvariable=actual_var, width=7,
                      font=('Courier', 10), foreground='#006600').pack(side='left')
            ttk.Label(frame, text='°').pack(side='left')

            self.angle_displays.append(entry_var)
            row += 1

        ttk.Separator(parent, orient='horizontal').grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=8)
        row += 1

        ttk.Label(parent, text='Coil Current (A)',
                  font=('', 10, 'bold')).grid(row=row, column=0, columnspan=3,
                                              pady=(0, 6), sticky='w')
        row += 1

        ttk.Label(parent, text='Current cmd:').grid(row=row, column=0, sticky='e',
                                                padx=(0, 6))
        self.current_var = tk.DoubleVar(value=0.0)
        tk.Scale(parent, variable=self.current_var,
                 from_=COIL_MIN, to=COIL_MAX, orient='horizontal',
                 resolution=0.1, length=260,
                 command=lambda _: self._on_current_change()).grid(
            row=row, column=1, padx=4)
        self.current_label = ttk.Label(parent, text=' 0.0 A', width=7)
        self.current_label.grid(row=row, column=2, sticky='w')
        row += 1

        ttk.Label(parent, text='Actual:').grid(row=row, column=0, sticky='e',
                                               padx=(0, 6))
        self.actual_current_var = tk.StringVar(value='—')
        ttk.Label(parent, textvariable=self.actual_current_var,
                  foreground='#0077cc').grid(row=row, column=1,
                                             sticky='w', padx=4)
        row += 1

        ttk.Separator(parent, orient='horizontal').grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=8)
        row += 1

        row = self._build_position_section(parent, row, 'manual_pos_entries')

        ttk.Separator(parent, orient='horizontal').grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=8)
        row += 1

        ttk.Label(parent, text='Resulting Field at Position',
                  font=('', 10, 'bold')).grid(row=row, column=0, columnspan=3,
                                              pady=(0, 6), sticky='w')
        row += 1

        self.manual_field_vars = [tk.StringVar(value='0.000 T') for _ in range(3)]
        for label, var in zip(['Bx:', 'By:', 'Bz:'], self.manual_field_vars):
            ttk.Label(parent, text=label).grid(row=row, column=0, sticky='e',
                                               padx=(0, 6))
            ttk.Label(parent, textvariable=var, width=12,
                      font=('Courier', 10)).grid(row=row, column=1, sticky='w')
            row += 1

    # ── Inverse tab ──────────────────────────────────────────────────────────

    def _build_inverse_tab(self, parent):
        row = 0

        ttk.Label(parent, text='Desired Field (Tesla)',
                  font=('', 10, 'bold')).grid(row=row, column=0, columnspan=3,
                                              pady=(0, 6), sticky='w')
        row += 1

        self.desired_field_entries = []
        for label in ['Bx (T):', 'By (T):', 'Bz (T):']:
            ttk.Label(parent, text=label).grid(row=row, column=0, sticky='e',
                                               padx=(0, 6))
            entry = ttk.Entry(parent, width=12)
            entry.insert(0, '0.0')
            entry.grid(row=row, column=1, sticky='w', padx=4)
            self.desired_field_entries.append(entry)
            row += 1

        ttk.Button(parent, text='Set Desired Field',
                   command=self._on_set_desired_field).grid(
            row=row, column=0, columnspan=2, pady=6, sticky='w')
        row += 1

        ttk.Separator(parent, orient='horizontal').grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=8)
        row += 1

        row = self._build_position_section(parent, row, 'inverse_pos_entries')

        ttk.Separator(parent, orient='horizontal').grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=8)
        row += 1

        ttk.Label(parent, text='Computed Motor Commands',
                  font=('', 10, 'bold')).grid(row=row, column=0, columnspan=3,
                                              pady=(0, 6), sticky='w')
        row += 1

        self.computed_angle_vars = [tk.StringVar(value='0.000°') for _ in range(4)]
        for i, var in enumerate(self.computed_angle_vars):
            ttk.Label(parent, text=f'Magnet {i+1}:').grid(
                row=row, column=0, sticky='e', padx=(0, 6))
            ttk.Label(parent, textvariable=var, width=12,
                      font=('Courier', 10)).grid(row=row, column=1, sticky='w')
            row += 1

        ttk.Label(parent, text='Coil:').grid(row=row, column=0, sticky='e',
                                             padx=(0, 6))
        self.computed_current_var = tk.StringVar(value='0.000 A')
        ttk.Label(parent, textvariable=self.computed_current_var, width=12,
                  font=('Courier', 10)).grid(row=row, column=1, sticky='w')
        row += 1

        ttk.Separator(parent, orient='horizontal').grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=8)
        row += 1

        ttk.Label(parent, text='Actual Resulting Field',
                  font=('', 10, 'bold')).grid(row=row, column=0, columnspan=3,
                                              pady=(0, 6), sticky='w')
        row += 1

        self.inverse_field_vars = [tk.StringVar(value='0.000 T') for _ in range(3)]
        for label, var in zip(['Bx:', 'By:', 'Bz:'], self.inverse_field_vars):
            ttk.Label(parent, text=label).grid(row=row, column=0, sticky='e',
                                               padx=(0, 6))
            ttk.Label(parent, textvariable=var, width=12,
                      font=('Courier', 10)).grid(row=row, column=1, sticky='w')
            row += 1

    # ── Rotating field tab ────────────────────────────────────────────────────

    def _build_rotating_tab(self, parent):
        row = 0

        ttk.Label(parent, text='Velocity Rotating Field',
                  font=('', 10, 'bold')).grid(row=row, column=0, columnspan=3,
                                              pady=(0, 6), sticky='w')
        row += 1

        # ── Rotation axis ─────────────────────────────────────────────────
        ttk.Label(parent, text='Rotation Axis',
                  font=('', 9, 'italic')).grid(row=row, column=0, columnspan=3,
                                               sticky='w')
        row += 1

        self.rot_axis_entries = []
        for label, default in zip(['Axis X:', 'Axis Y:', 'Axis Z:'],
                                  ['0.0', '0.0', '1.0']):
            ttk.Label(parent, text=label).grid(row=row, column=0, sticky='e',
                                               padx=(0, 6))
            entry = ttk.Entry(parent, width=10)
            entry.insert(0, default)
            entry.grid(row=row, column=1, sticky='w', padx=4)
            self.rot_axis_entries.append(entry)
            row += 1

        ttk.Separator(parent, orient='horizontal').grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=6)
        row += 1

        # ── Field parameters ──────────────────────────────────────────────
        ttk.Label(parent, text='Magnitude (mT):').grid(row=row, column=0, sticky='e',
                                                       padx=(0, 6))
        self.rot_magnitude_entry = ttk.Entry(parent, width=10)
        self.rot_magnitude_entry.insert(0, '5.0')
        self.rot_magnitude_entry.grid(row=row, column=1, sticky='w', padx=4)
        ttk.Label(parent, text='→ T internally', foreground='#888888').grid(
            row=row, column=2, sticky='w')
        row += 1

        ttk.Label(parent, text='Frequency (Hz):').grid(row=row, column=0, sticky='e',
                                                       padx=(0, 6))
        self.rot_freq_entry = ttk.Entry(parent, width=10)
        self.rot_freq_entry.insert(0, '1.0')
        self.rot_freq_entry.grid(row=row, column=1, sticky='w', padx=4)
        ttk.Label(parent, text='→ ω = 2π·f rad/s', foreground='#888888').grid(
            row=row, column=2, sticky='w')
        row += 1

        ttk.Label(parent, text='Phase gain k:').grid(row=row, column=0, sticky='e',
                                                     padx=(0, 6))
        self.rot_kphase_entry = ttk.Entry(parent, width=10)
        self.rot_kphase_entry.insert(0, '5.0')
        self.rot_kphase_entry.grid(row=row, column=1, sticky='w', padx=4)
        row += 1

        ttk.Separator(parent, orient='horizontal').grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=6)
        row += 1

        # ── Target position (used by solver for p_T) ──────────────────────
        row = self._build_position_section(parent, row, 'rotating_pos_entries')

        ttk.Separator(parent, orient='horizontal').grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=6)
        row += 1

        # ── Start / Apply / Stop ──────────────────────────────────────────
        self._rotating_active = False
        btn_frame = ttk.Frame(parent)
        btn_frame.grid(row=row, column=0, columnspan=3, sticky='w', pady=4)
        ttk.Button(btn_frame, text='Solve & Start',
                   command=self._on_start_rotating).pack(side='left', padx=(0, 4))
        ttk.Button(btn_frame, text='Apply',
                   command=self._on_apply_rotating).pack(side='left', padx=(0, 4))
        ttk.Button(btn_frame, text='Stop',
                   command=self._on_stop_rotating).pack(side='left', padx=(0, 12))
        self._rot_csv_btn = tk.Button(
            btn_frame, text='⏺ CSV', font=('', 10), bg='#444', fg='white', width=8,
            command=self._rot_toggle_csv_record)
        self._rot_csv_btn.pack(side='left')

        self._rot_csv_recording = False
        self._rot_csv_file = None
        self._rot_csv_writer = None
        self._rot_csv_t0: float = 0.0
        row += 1

        # Solver status (from rotating_field_node)
        self.rot_status_var = tk.StringVar(value='Solver: idle')
        ttk.Label(parent, textvariable=self.rot_status_var,
                  foreground='#555555', font=('Courier', 9)).grid(
            row=row, column=0, columnspan=3, sticky='w')
        row += 1

        ttk.Separator(parent, orient='horizontal').grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=6)
        row += 1

        # ── Live state: mode + commanded/actual phases and coil current ───
        live_frame = ttk.LabelFrame(parent, text='Live State', padding=6)
        live_frame.grid(row=row, column=0, columnspan=3, sticky='ew', pady=(0, 4))
        row += 1

        # Mode indicator
        self._rot_mode_var = tk.StringVar(value='—')
        self._rot_mode_lbl = tk.Label(live_frame, textvariable=self._rot_mode_var,
                                       font=('', 10, 'bold'), fg='#888888',
                                       anchor='w', width=28)
        self._rot_mode_lbl.grid(row=0, column=0, columnspan=4, sticky='w', pady=(0, 4))

        # Header row
        for col, txt in enumerate(['', 'Cmd (°)', 'Actual (°)', 'Error (°)']):
            ttk.Label(live_frame, text=txt, font=('Courier', 8, 'bold'),
                      foreground='#444444').grid(row=1, column=col, padx=4)

        self._rot_cmd_phase_vars    = []
        self._rot_actual_phase_vars = []
        self._rot_err_phase_vars    = []
        for i in range(4):
            ttk.Label(live_frame, text=f'M{i+1}:',
                      font=('Courier', 9)).grid(row=2+i, column=0, sticky='e', padx=(0,4))
            cv = tk.StringVar(value='—')
            av = tk.StringVar(value='—')
            ev = tk.StringVar(value='—')
            ttk.Label(live_frame, textvariable=cv, width=9,
                      font=('Courier', 9)).grid(row=2+i, column=1, padx=4)
            ttk.Label(live_frame, textvariable=av, width=9,
                      font=('Courier', 9), foreground='#006600').grid(row=2+i, column=2, padx=4)
            ttk.Label(live_frame, textvariable=ev, width=9,
                      font=('Courier', 9), foreground='#cc4400').grid(row=2+i, column=3, padx=4)
            self._rot_cmd_phase_vars.append(cv)
            self._rot_actual_phase_vars.append(av)
            self._rot_err_phase_vars.append(ev)

        # Coil row
        ttk.Label(live_frame, text='Coil:',
                  font=('Courier', 9)).grid(row=6, column=0, sticky='e', padx=(0,4))
        self._rot_cmd_coil_var    = tk.StringVar(value='—')
        self._rot_actual_coil_var = tk.StringVar(value='—')
        ttk.Label(live_frame, textvariable=self._rot_cmd_coil_var, width=9,
                  font=('Courier', 9)).grid(row=6, column=1, padx=4)
        ttk.Label(live_frame, textvariable=self._rot_actual_coil_var, width=9,
                  font=('Courier', 9), foreground='#006600').grid(row=6, column=2, padx=4)
        ttk.Label(live_frame, text='A', font=('Courier', 9),
                  foreground='#444').grid(row=6, column=3, sticky='w')

        ttk.Separator(parent, orient='horizontal').grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=6)
        row += 1

        # ── Actual field display ──────────────────────────────────────────
        ttk.Label(parent, text='Actual Resulting Field',
                  font=('', 10, 'bold')).grid(row=row, column=0, columnspan=3,
                                              pady=(0, 6), sticky='w')
        row += 1

        self.rotating_field_vars = [tk.StringVar(value='0.000 T') for _ in range(3)]
        for label, var in zip(['Bx:', 'By:', 'Bz:'], self.rotating_field_vars):
            ttk.Label(parent, text=label).grid(row=row, column=0, sticky='e',
                                               padx=(0, 6))
            ttk.Label(parent, textvariable=var, width=12,
                      font=('Courier', 10)).grid(row=row, column=1, sticky='w')
            row += 1

    # ── Shared position section (used in both tabs) ──────────────────────────

    def _build_position_tab(self, parent):
        _CANVAS = 512

        # ── Two-column outer layout ───────────────────────────────────────────
        outer = ttk.Frame(parent)
        outer.pack(fill='both', expand=True, padx=4, pady=4)

        left_col  = ttk.Frame(outer)
        left_col.pack(side='left', anchor='n', padx=(0, 8))

        right_col = ttk.Frame(outer)
        right_col.pack(side='left', fill='both', expand=True, anchor='n')

        # ── LEFT: Camera canvas ───────────────────────────────────────────────
        cam_frame = ttk.LabelFrame(left_col,
            text='Camera feed  (left-click = set target,  right-click = stop)', padding=4)
        cam_frame.pack()

        self._pos_canvas = tk.Canvas(cam_frame, width=_CANVAS, height=_CANVAS,
                                     bg='#111', cursor='crosshair')
        self._pos_canvas.pack()
        self._pos_canvas.bind('<Button-1>', self._pos_on_click)
        self._pos_canvas.bind('<Button-3>', self._pos_on_stop)
        self._pos_photo: tk.PhotoImage | None = None
        self._pos_target_px: tuple | None = None
        self._pos_enabled_state = False

        # ── RIGHT: B_mag slider ───────────────────────────────────────────────
        sliders = ttk.Frame(right_col)
        sliders.pack(fill='x', pady=2)

        ttk.Label(sliders, text='B_mag (mT):').grid(row=0, column=0, sticky='w', padx=4)
        self._pos_b_mag_var = tk.DoubleVar(value=5.0)
        ttk.Scale(sliders, from_=1.0, to=20.0, variable=self._pos_b_mag_var,
                  orient='horizontal', length=220,
                  command=lambda _: (
                      self._pos_b_mag_lbl.config(
                          text=f'{self._pos_b_mag_var.get():.1f} mT'),
                      self.node.publish_pos_B_mag(self._pos_b_mag_var.get() * 1e-3)
                  )).grid(row=0, column=1, padx=6)
        self._pos_b_mag_lbl = ttk.Label(sliders, text='5.0 mT', width=8)
        self._pos_b_mag_lbl.grid(row=0, column=2)

        # ── RIGHT: Controller state display ───────────────────────────────────
        state_frame = ttk.LabelFrame(right_col, text='Controller State', padding=6)
        state_frame.pack(fill='x', pady=2)

        self._pos_axis_var    = tk.StringVar(value='axis: (—, —, —)')
        self._pos_omega_disp  = tk.StringVar(value='ω: — rad/s')
        self._pos_mode_var    = tk.StringVar(value='Mode: —')
        ttk.Label(state_frame, textvariable=self._pos_axis_var,
                  font=('Courier', 10)).pack(side='left', padx=10)
        ttk.Label(state_frame, textvariable=self._pos_omega_disp,
                  font=('Courier', 10)).pack(side='left', padx=10)
        self._pos_mode_lbl = tk.Label(state_frame, textvariable=self._pos_mode_var,
                                       font=('Courier', 10, 'bold'), fg='#888888')
        self._pos_mode_lbl.pack(side='left', padx=14)

        # ── RIGHT: Tracked position display ───────────────────────────────────
        track_frame = ttk.LabelFrame(right_col, text='Tracked Position', padding=6)
        track_frame.pack(fill='x', pady=2)

        self._pos_track_x_var     = tk.StringVar(value='x: — px')
        self._pos_track_y_var     = tk.StringVar(value='y: — px')
        self._pos_track_theta_var = tk.StringVar(value='θ: — °')
        for var in (self._pos_track_x_var, self._pos_track_y_var, self._pos_track_theta_var):
            ttk.Label(track_frame, textvariable=var,
                      font=('Courier', 10)).pack(side='left', padx=14)

        # ── RIGHT: Solver state display ───────────────────────────────────────
        solver_frame = ttk.LabelFrame(right_col, text='Solver State', padding=6)
        solver_frame.pack(fill='x', pady=2)

        self._pos_solver_var = tk.StringVar(value='—')
        ttk.Label(solver_frame, textvariable=self._pos_solver_var,
                  font=('Courier', 10), wraplength=380).pack(fill='x')

        # ── RIGHT: Live phases ────────────────────────────────────────────────
        phases_frame = ttk.LabelFrame(right_col, text='Live Phases', padding=6)
        phases_frame.pack(fill='x', pady=2)

        for col, txt in enumerate(['', 'Cmd (°)', 'Actual (°)', 'Error (°)']):
            ttk.Label(phases_frame, text=txt, font=('Courier', 8, 'bold'),
                      foreground='#444444').grid(row=0, column=col, padx=4)

        self._pos_cmd_phase_vars    = []
        self._pos_actual_phase_vars = []
        self._pos_err_phase_vars    = []
        for i in range(4):
            ttk.Label(phases_frame, text=f'M{i+1}:',
                      font=('Courier', 9)).grid(row=1+i, column=0, sticky='e', padx=(0, 4))
            cv = tk.StringVar(value='—')
            av = tk.StringVar(value='—')
            ev = tk.StringVar(value='—')
            ttk.Label(phases_frame, textvariable=cv, width=9,
                      font=('Courier', 9)).grid(row=1+i, column=1, padx=4)
            ttk.Label(phases_frame, textvariable=av, width=9,
                      font=('Courier', 9), foreground='#006600').grid(row=1+i, column=2, padx=4)
            ttk.Label(phases_frame, textvariable=ev, width=9,
                      font=('Courier', 9), foreground='#cc4400').grid(row=1+i, column=3, padx=4)
            self._pos_cmd_phase_vars.append(cv)
            self._pos_actual_phase_vars.append(av)
            self._pos_err_phase_vars.append(ev)

        ttk.Label(phases_frame, text='Coil:',
                  font=('Courier', 9)).grid(row=5, column=0, sticky='e', padx=(0, 4))
        self._pos_cmd_coil_var    = tk.StringVar(value='—')
        self._pos_actual_coil_var = tk.StringVar(value='—')
        ttk.Label(phases_frame, textvariable=self._pos_cmd_coil_var, width=9,
                  font=('Courier', 9)).grid(row=5, column=1, padx=4)
        ttk.Label(phases_frame, textvariable=self._pos_actual_coil_var, width=9,
                  font=('Courier', 9), foreground='#006600').grid(row=5, column=2, padx=4)
        ttk.Label(phases_frame, text='A', font=('Courier', 9),
                  foreground='#444').grid(row=5, column=3, sticky='w')

        # ── RIGHT: Live field + coil ──────────────────────────────────────────
        live_frame = ttk.LabelFrame(right_col, text='Live Field', padding=6)
        live_frame.pack(fill='x', pady=2)

        self._pos_field_vars = [tk.StringVar(value='— T') for _ in range(3)]
        self._pos_coil_var   = tk.StringVar(value='— A')
        for col, (lbl, var) in enumerate(zip(['Bx:', 'By:', 'Bz:'], self._pos_field_vars)):
            ttk.Label(live_frame, text=lbl, font=('Courier', 10)).grid(
                row=0, column=col*2, sticky='e', padx=(8, 2))
            ttk.Label(live_frame, textvariable=var, width=10,
                      font=('Courier', 10)).grid(row=0, column=col*2+1, sticky='w')
        ttk.Label(live_frame, text='Coil:', font=('Courier', 10)).grid(
            row=0, column=6, sticky='e', padx=(12, 2))
        ttk.Label(live_frame, textvariable=self._pos_coil_var, width=8,
                  font=('Courier', 10)).grid(row=0, column=7, sticky='w')

        # ── RIGHT: Controller parameters ──────────────────────────────────────
        params_frame = ttk.LabelFrame(right_col, text='Controller Parameters', padding=6)
        params_frame.pack(fill='x', pady=2)

        ttk.Label(params_frame, text='k_omega:').grid(row=0, column=0, sticky='w', padx=4)
        self._pos_k_omega_var = tk.StringVar(value='15.0')
        ttk.Entry(params_frame, textvariable=self._pos_k_omega_var,
                  width=7).grid(row=0, column=1, padx=4)

        ttk.Label(params_frame, text='ω_max (rad/s):').grid(row=0, column=2, sticky='w', padx=4)
        self._pos_omega_max_var = tk.StringVar(value='1.0')
        ttk.Entry(params_frame, textvariable=self._pos_omega_max_var,
                  width=7).grid(row=0, column=3, padx=4)

        ttk.Label(params_frame, text='deadzone (m):').grid(row=0, column=4, sticky='w', padx=4)
        self._pos_deadzone_var = tk.StringVar(value='0.006')
        ttk.Entry(params_frame, textvariable=self._pos_deadzone_var,
                  width=7).grid(row=0, column=5, padx=4)

        ttk.Button(params_frame, text='Apply',
                   command=self._pos_apply_params).grid(row=0, column=6, padx=8)

        # ── RIGHT: Buttons + status ───────────────────────────────────────────
        btn_row = ttk.Frame(right_col)
        btn_row.pack(fill='x', pady=4)

        self._pos_enable_btn = tk.Button(
            btn_row, text='▶  Start Control',
            font=('', 11, 'bold'), bg='#2e7d32', fg='white', width=20,
            command=self._pos_toggle_enable)
        self._pos_enable_btn.pack(side='left', padx=4)

        tk.Button(btn_row, text='✕  Stop',
                  font=('', 11, 'bold'), bg='#cc0000', fg='white', width=10,
                  command=self._pos_on_stop).pack(side='left', padx=4)

        ttk.Button(btn_row, text='⚙ Tracker Settings',
                   command=self._open_tracker_settings).pack(side='left', padx=8)

        self._pos_record_btn = tk.Button(
            btn_row, text='⏺ Record', font=('', 11), bg='#444', fg='white', width=10,
            command=self._pos_toggle_record)
        self._pos_record_btn.pack(side='left', padx=4)

        self._exp_record_btn = tk.Button(
            btn_row, text='⏺ Exp', font=('', 11), bg='#444', fg='white', width=8,
            command=self._exp_toggle_record)
        self._exp_record_btn.pack(side='left', padx=4)

        self._pos_status_var = tk.StringVar(value='Waiting for tracker…')
        ttk.Label(btn_row, textvariable=self._pos_status_var,
                  font=('Courier', 10)).pack(side='left', padx=10)

        self._tracker_settings_win = None
        self._on_pos_tab = False  # refresh loop started by _on_tab_changed
        self._camera_after_id = None
        self._recording = False
        self._video_writer: cv2.VideoWriter | None = None
        self._exp_recording = False
        self._exp_video_writer: cv2.VideoWriter | None = None
        self._exp_csv_file = None
        self._exp_csv_writer = None
        self._exp_t0: float = 0.0

    def _sync_force_tracked_mode(self):
        """Keep node._force_tracked_active in sync with tab + radio state."""
        active = (getattr(self, '_on_force_tab', False)
                  and self._force_source_var.get() == 'tracked')
        self.node._force_tracked_active = active

    # ── Force Control tab ─────────────────────────────────────────────────────

    def _build_force_tab(self, parent):
        row = 0

        ttk.Label(parent, text='Target Source',
                  font=('', 10, 'bold')).grid(row=row, column=0, columnspan=3,
                                              pady=(0, 6), sticky='w')
        row += 1

        self._force_source_var = tk.StringVar(value='manual')
        self._force_source_var.trace_add('write', lambda *_: self._sync_force_tracked_mode())
        ttk.Radiobutton(parent, text='Manual', variable=self._force_source_var,
                        value='manual').grid(row=row, column=0, sticky='w')
        ttk.Radiobutton(parent, text='Tracked', variable=self._force_source_var,
                        value='tracked').grid(row=row, column=1, sticky='w')
        row += 1

        self._force_pos_entries = []
        for label, default in zip(['x (m):', 'y (m):', 'z (m):'], ['0.0', '0.0', '0.05']):
            ttk.Label(parent, text=label).grid(row=row, column=0, sticky='e', padx=(0, 6))
            entry = ttk.Entry(parent, width=10)
            entry.insert(0, default)
            entry.grid(row=row, column=1, sticky='w', padx=4)
            self._force_pos_entries.append(entry)
            row += 1

        ttk.Separator(parent, orient='horizontal').grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=8)
        row += 1

        ttk.Label(parent, text='Desired Force Direction',
                  font=('', 10, 'bold')).grid(row=row, column=0, columnspan=3,
                                              pady=(0, 6), sticky='w')
        row += 1

        self._force_dir_entries = []
        for label, default in zip(['dx:', 'dy:', 'dz:'], ['0.0', '0.0', '1.0']):
            ttk.Label(parent, text=label).grid(row=row, column=0, sticky='e', padx=(0, 6))
            entry = ttk.Entry(parent, width=10)
            entry.insert(0, default)
            entry.grid(row=row, column=1, sticky='w', padx=4)
            self._force_dir_entries.append(entry)
            row += 1

        ttk.Separator(parent, orient='horizontal').grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=8)
        row += 1

        btn_row = ttk.Frame(parent)
        btn_row.grid(row=row, column=0, columnspan=3, sticky='w', pady=4)
        self._force_apply_btn = tk.Button(
            btn_row, text='▶  Apply', font=('', 11, 'bold'), bg='#2e7d32', fg='white',
            width=12, command=self._force_on_apply)
        self._force_apply_btn.pack(side='left', padx=4)
        tk.Button(btn_row, text='✕  Stop', font=('', 11, 'bold'), bg='#cc0000', fg='white',
                  width=10, command=self._force_on_stop).pack(side='left', padx=4)
        self._force_csv_btn = tk.Button(
            btn_row, text='⏺ CSV', font=('', 11), bg='#444', fg='white', width=8,
            command=self._force_toggle_csv_record)
        self._force_csv_btn.pack(side='left', padx=4)
        self._force_video_btn = tk.Button(
            btn_row, text='⏺ Video', font=('', 11), bg='#444', fg='white', width=9,
            command=self._force_toggle_video_record)
        self._force_video_btn.pack(side='left', padx=4)
        self._force_video_recording = False
        row += 1

        self._force_status_var = tk.StringVar(value='idle')
        ttk.Label(parent, textvariable=self._force_status_var,
                  font=('Courier', 10), wraplength=380).grid(
            row=row, column=0, columnspan=3, sticky='w', pady=(4, 8))
        row += 1

        ttk.Label(parent, text='Achieved Force',
                  font=('', 10, 'bold')).grid(row=row, column=0, columnspan=3,
                                              pady=(0, 6), sticky='w')
        row += 1

        self._force_vars = [tk.StringVar(value='0.000 N') for _ in range(3)]
        for label, var in zip(['Fx:', 'Fy:', 'Fz:'], self._force_vars):
            ttk.Label(parent, text=label).grid(row=row, column=0, sticky='e', padx=(0, 6))
            ttk.Label(parent, textvariable=var, width=12,
                      font=('Courier', 10)).grid(row=row, column=1, sticky='w')
            row += 1

        ttk.Separator(parent, orient='horizontal').grid(
            row=row, column=0, columnspan=3, sticky='ew', pady=8)
        row += 1

        ttk.Label(parent, text='Commanded Motor Commands',
                  font=('', 10, 'bold')).grid(row=row, column=0, columnspan=3,
                                              pady=(0, 6), sticky='w')
        row += 1

        self._force_cmd_angle_vars = [tk.StringVar(value='0.000°') for _ in range(4)]
        for i, var in enumerate(self._force_cmd_angle_vars):
            ttk.Label(parent, text=f'Magnet {i+1}:').grid(row=row, column=0, sticky='e', padx=(0, 6))
            ttk.Label(parent, textvariable=var, width=12,
                      font=('Courier', 10)).grid(row=row, column=1, sticky='w')
            row += 1

        ttk.Label(parent, text='Coil:').grid(row=row, column=0, sticky='e', padx=(0, 6))
        self._force_cmd_current_var = tk.StringVar(value='0.000 A')
        ttk.Label(parent, textvariable=self._force_cmd_current_var, width=12,
                  font=('Courier', 10)).grid(row=row, column=1, sticky='w')
        row += 1

        self._force_active = False
        self._force_awaiting = False
        self._force_seen_status = None
        self._force_csv_recording = False
        self._force_csv_file = None
        self._force_csv_writer = None
        self._force_csv_t0: float = 0.0

    def _force_on_apply(self):
        """Read target/direction entries, disable other modes, and trigger a single solve."""
        try:
            x = float(self._force_pos_entries[0].get())
            y = float(self._force_pos_entries[1].get())
            z = float(self._force_pos_entries[2].get())
            dx = float(self._force_dir_entries[0].get())
            dy = float(self._force_dir_entries[1].get())
            dz = float(self._force_dir_entries[2].get())
        except ValueError:
            self._force_status_var.set('invalid input')
            return

        source = self._force_source_var.get()
        self.node.set_force_ctrl_param('target_source', source)
        self.node.set_force_ctrl_param('target_position', [x, y, z])
        self.node.set_force_ctrl_param('desired_direction', [dx, dy, dz])

        if self._pos_enabled_state:
            self._pos_toggle_enable()
        # Setting mode to 'force' is itself the exclusivity switch — the merged
        # node has exactly one mode active at a time, so no separate disable
        # calls for the other modes are needed here.
        self.node.set_mode('force')
        # In tracked mode the solver runs continuously so the force arrow tracks
        # the robot live; in manual mode a single solve is enough.
        self.node.set_force_ctrl_param('solve_continuously', source == 'tracked')
        self._force_active = True
        self._force_apply_btn.config(text='⏸  Solving…', bg='#cc6600')
        # _refresh_display() (main thread) clears this once force_status changes —
        # the done-callback below runs on the ROS spin thread and must never
        # touch Tkinter widgets directly (Tkinter is not thread-safe).
        self._force_awaiting = True

        from std_srvs.srv import Trigger
        future = self.node.control_force_solve_client.call_async(Trigger.Request())

        def _log_if_failed(f):
            exc = f.exception()
            if exc is not None:
                self.node.get_logger().error(f'force_control solve call failed: {exc}')

        future.add_done_callback(_log_if_failed)

    def _force_check_awaiting(self, force_status):
        """Called from _refresh_display (main thread) once per poll — resets the
        Apply button once a fresh force-mode /hybnetic/control_status message arrives."""
        if self._force_awaiting and force_status != getattr(self, '_force_seen_status', None):
            self._force_awaiting = False
            self._force_apply_btn.config(text='▶  Apply', bg='#2e7d32')
        self._force_seen_status = force_status

    def _force_on_stop(self):
        self.node.set_force_ctrl_param('solve_continuously', False)
        self.node.set_mode('off')
        self._force_active = False
        self._force_awaiting = False
        self._force_apply_btn.config(text='▶  Apply', bg='#2e7d32')

    def _force_toggle_csv_record(self):
        if self._force_csv_recording:
            self._force_csv_recording = False
            if self._force_csv_file is not None:
                self._force_csv_file.close()
                self._force_csv_file = None
                self._force_csv_writer = None
            self._force_csv_btn.config(text='⏺ CSV', bg='#444')
        else:
            out_dir = Path.home() / 'hybnetic_recordings'
            out_dir.mkdir(exist_ok=True)
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            csv_fname = str(out_dir / f'force_{stamp}.csv')
            self._force_csv_file = open(csv_fname, 'w', newline='')
            self._force_csv_writer = csv.writer(self._force_csv_file)
            self._force_csv_writer.writerow([
                'time_s',
                'target_x', 'target_y', 'target_z',
                'dir_x', 'dir_y', 'dir_z',
                'coil_cmd_A',
                'mag1_cmd_deg', 'mag2_cmd_deg', 'mag3_cmd_deg', 'mag4_cmd_deg',
                'mag1_act_deg', 'mag2_act_deg', 'mag3_act_deg', 'mag4_act_deg',
                'Fx', 'Fy', 'Fz', 'status',
            ])
            self._force_csv_t0 = time.monotonic()
            self._force_csv_recording = True
            self._force_csv_btn.config(text='⏹ CSV', bg='#880088')
            self.node.get_logger().info(f'Force control CSV recording: {csv_fname}')

    def _force_toggle_video_record(self):
        if self._force_video_recording:
            self._force_video_recording = False
            self.node.set_flir_tracker_param('record_raw', False)
            self._force_video_btn.config(text='⏺ Video', bg='#444')
        else:
            self.node.set_flir_tracker_param('record_raw', True)
            self._force_video_recording = True
            self._force_video_btn.config(text='⏹ Video', bg='#cc0000')

    def _pos_on_click(self, event):
        """Left-click on the camera canvas — set target only (use Start Control to enable)."""
        self._camera_after_id = None
        bgr = self._get_debug_image()
        if bgr is None:
            return
        scale = 512 / bgr.shape[1]
        px_x = event.x / scale
        px_y = event.y / scale
        self._pos_target_px = (px_x, px_y)
        self.node.publish_position_target(px_x, px_y)

    def _pos_on_stop(self, *_):
        """Right-click or Stop button — disable controller and clear target."""
        self._pos_target_px = None
        if self._pos_enabled_state:
            self._pos_toggle_enable()

    def _pos_toggle_enable(self):
        self._pos_enabled_state = not self._pos_enabled_state
        self.node.publish_position_enabled(self._pos_enabled_state)
        self.node.set_mode('rotating' if self._pos_enabled_state else 'off')
        if self._pos_enabled_state:
            self._pos_enable_btn.config(text='⏸  Pause Control', bg='#cc6600')
        else:
            self._pos_enable_btn.config(text='▶  Start Control', bg='#2e7d32')

    def _pos_toggle_record(self):
        if self._recording:
            self._recording = False
            if self._video_writer is not None:
                self._video_writer.release()
                self._video_writer = None
            self._pos_record_btn.config(text='⏺ Record', bg='#444')
        else:
            bgr = self._get_debug_image()
            if bgr is None:
                return
            h, w = bgr.shape[:2]
            out_dir = Path.home() / 'hybnetic_recordings'
            out_dir.mkdir(exist_ok=True)
            fname = str(out_dir / f'track_{datetime.now().strftime("%Y%m%d_%H%M%S")}.mp4')
            self._video_writer = cv2.VideoWriter(
                fname, cv2.VideoWriter_fourcc(*'mp4v'), 15.0, (w, h))
            self._recording = True
            self._pos_record_btn.config(text='⏹ Stop', bg='#cc0000')
            self.node.get_logger().info(f'Recording to {fname}')

    def _exp_toggle_record(self):
        if self._exp_recording:
            self._exp_recording = False
            if self._exp_video_writer is not None:
                self._exp_video_writer.release()
                self._exp_video_writer = None
            if self._exp_csv_file is not None:
                self._exp_csv_file.close()
                self._exp_csv_file = None
                self._exp_csv_writer = None
            self._exp_record_btn.config(text='⏺ Exp', bg='#444')
        else:
            bgr = self._get_debug_image()
            if bgr is None:
                return
            h, w = bgr.shape[:2]
            out_dir = Path.home() / 'hybnetic_recordings'
            out_dir.mkdir(exist_ok=True)
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            vid_fname = str(out_dir / f'exp_{stamp}.mp4')
            csv_fname = str(out_dir / f'exp_{stamp}.csv')
            self._exp_video_writer = cv2.VideoWriter(
                vid_fname, cv2.VideoWriter_fourcc(*'mp4v'), 15.0, (w, h))
            self._exp_csv_file = open(csv_fname, 'w', newline='')
            self._exp_csv_writer = csv.writer(self._exp_csv_file)
            self._exp_csv_writer.writerow([
                'time_s',
                'mag1_act_deg', 'mag2_act_deg', 'mag3_act_deg', 'mag4_act_deg',
                'mag1_vel_rads', 'mag2_vel_rads', 'mag3_vel_rads', 'mag4_vel_rads',
                'mag1_cmd_vel_rads', 'mag2_cmd_vel_rads', 'mag3_cmd_vel_rads', 'mag4_cmd_vel_rads',
                'mag1_cmd_deg', 'mag2_cmd_deg', 'mag3_cmd_deg', 'mag4_cmd_deg',
                'coil_cmd_A', 'coil_act_A',
                'field_x_T', 'field_y_T', 'field_z_T',
                'B_mag_cmd_T',
                'tracker_x_px', 'tracker_y_px', 'tracker_theta_deg',
                'omega_rads', 'rot_axis_x', 'rot_axis_y', 'rot_axis_z',
            ])
            self._exp_t0 = time.monotonic()
            self._exp_recording = True
            self._exp_record_btn.config(text='⏹ Exp', bg='#880088')
            self.node.get_logger().info(
                f'Experiment recording: video={vid_fname}  data={csv_fname}')

    def _get_debug_image(self) -> np.ndarray | None:
        with self.node._debug_image_lock:
            return self.node._debug_image

    def _set_camera_visible(self, visible):
        """Keep exactly one camera refresh scheduled while the tab is visible."""
        self._on_pos_tab = visible
        self.node._pos_tab_active = visible
        if not visible:
            if self._camera_after_id is not None:
                self.root.after_cancel(self._camera_after_id)
                self._camera_after_id = None
        elif self._camera_after_id is None:
            self._refresh_camera()

    def _refresh_camera(self):
        """Update camera canvas at ~15 Hz — only runs while on the Position Control tab."""
        if not getattr(self, '_on_pos_tab', False):
            return
        bgr = self._get_debug_image()

        if self._recording and bgr is not None and self._video_writer is not None:
            frame = bgr.copy()
            if self._pos_target_px is not None:
                tx, ty = int(self._pos_target_px[0]), int(self._pos_target_px[1])
                cv2.circle(frame, (tx, ty), 10, (68, 68, 255), 2)
                cv2.line(frame, (tx - 14, ty), (tx + 14, ty), (68, 68, 255), 2)
                cv2.line(frame, (tx, ty - 14), (tx, ty + 14), (68, 68, 255), 2)
            self._video_writer.write(frame)

        if self._exp_recording and self._exp_csv_writer is not None:
            t_s = time.monotonic() - self._exp_t0

            with self.node._monitor_lock:
                ang  = [q[-1] if q else float('nan') for q in self.node._m_ang]
                vel  = [q[-1] if q else float('nan') for q in self.node._m_vel]

            with self.node.lock:
                cmd_ang   = list(self.node.computed_angles)   # radians
                cmd_coil  = float(self.node.computed_current)
                act_coil  = float(self.node._actual_coil_current)
                pose      = self.node._tracker_pose
                omega     = float(self.node._omega)
                rot_ax    = self.node._rotation_axis          # tuple (x, y, z)
                cmd_vel   = list(self.node._cmd_vel_hw)
                field     = self.node.actual_field[:]
                b_mag_cmd = float(self.node._B_mag_cmd)

            cmd_deg = [math.degrees(a) for a in cmd_ang] if len(cmd_ang) == 4 else [float('nan')] * 4
            tx_px  = pose.x if pose is not None else float('nan')
            ty_px  = pose.y if pose is not None else float('nan')
            th_deg = math.degrees(pose.theta) if pose is not None else float('nan')

            self._exp_csv_writer.writerow([
                f'{t_s:.4f}',
                *[f'{a:.3f}' for a in ang],
                *[f'{v:.4f}' for v in vel],
                *[f'{v:.4f}' for v in cmd_vel],
                *[f'{d:.3f}' for d in cmd_deg],
                f'{cmd_coil:.4f}', f'{act_coil:.4f}',
                *[f'{f:.6f}' for f in field],
                f'{b_mag_cmd:.6f}',
                f'{tx_px:.2f}', f'{ty_px:.2f}', f'{th_deg:.3f}',
                f'{omega:.4f}', f'{rot_ax[0]:.4f}', f'{rot_ax[1]:.4f}', f'{rot_ax[2]:.4f}',
            ])

            with self.node._debug_image_lock:
                raw = self.node._raw_image
            if raw is not None and self._exp_video_writer is not None:
                self._exp_video_writer.write(raw)

        if bgr is not None:
            w = bgr.shape[1]
            stride = max(1, w // 512)
            small = bgr[::stride, ::stride]
            rgb = small[:, :, ::-1]   # BGR → RGB for PIL
            pil_img = PILImage.fromarray(rgb.astype(np.uint8))
            self._pos_photo = ImageTk.PhotoImage(pil_img)

            # Update or create the canvas image item (one item, updated in-place)
            if not hasattr(self, '_pos_img_id'):
                self._pos_img_id = self._pos_canvas.create_image(0, 0, anchor='nw',
                                                                   image=self._pos_photo)
            else:
                self._pos_canvas.itemconfig(self._pos_img_id, image=self._pos_photo)

            # Draw overlays (delete old, redraw)
            scale = 512 / w
            self._pos_canvas.delete('crosshair')
            self._pos_canvas.delete('overlay')

            if self._pos_target_px is not None:
                tx = self._pos_target_px[0] * scale
                ty = self._pos_target_px[1] * scale
                r = 10
                self._pos_canvas.create_oval(tx-r, ty-r, tx+r, ty+r,
                                              outline='#ff4444', width=2, tags='crosshair')
                self._pos_canvas.create_line(tx-r-4, ty, tx+r+4, ty,
                                              fill='#ff4444', width=2, tags='crosshair')
                self._pos_canvas.create_line(tx, ty-r-4, tx, ty+r+4,
                                              fill='#ff4444', width=2, tags='crosshair')

            with self.node.lock:
                pose_ov   = self.node._tracker_pose
                rot_axis  = self.node._rotation_axis

            if pose_ov is not None:
                px_c = pose_ov.x * scale
                py_c = pose_ov.y * scale

                # Error arrow: tracked position → target
                if self._pos_target_px is not None:
                    tx = self._pos_target_px[0] * scale
                    ty = self._pos_target_px[1] * scale
                    self._pos_canvas.create_line(
                        px_c, py_c, tx, ty,
                        fill='#00ffff', width=2,
                        arrow='last', arrowshape=(10, 13, 4), tags='overlay')

                # Rotation axis line through tracked position
                # physical-Z → image-X, physical-X → -image-Y
                ax_ph, _, az_ph = rot_axis
                img_dx =  az_ph
                img_dy = -ax_ph
                n = math.hypot(img_dx, img_dy)
                if n > 1e-6:
                    img_dx /= n
                    img_dy /= n
                half = 55  # half-length in canvas pixels
                self._pos_canvas.create_line(
                    px_c - img_dx * half, py_c - img_dy * half,
                    px_c + img_dx * half, py_c + img_dy * half,
                    fill='#ffaa00', width=2, tags='overlay')
                # tick marks at ends
                for sign in (1, -1):
                    ex_ = px_c + sign * img_dx * half
                    ey_ = py_c + sign * img_dy * half
                    self._pos_canvas.create_line(
                        ex_ - img_dy * 5, ey_ + img_dx * 5,
                        ex_ + img_dy * 5, ey_ - img_dx * 5,
                        fill='#ffaa00', width=2, tags='overlay')

        # Update controller state display
        with self.node.lock:
            pose              = self.node._tracker_pose
            omega             = self.node._omega
            rot_status        = self.node.rotating_status
            field             = self.node.actual_field[:]
            actual_coil_a     = self.node._actual_coil_current

        # Compute expected rotation axis from current pose + target (same formula as controller)
        # image-X → physical-Z, image-Y → physical-X, so phi uses atan2(ex, ey)
        if pose is not None and self._pos_target_px is not None:
            ex = self._pos_target_px[0] - pose.x
            ey = self._pos_target_px[1] - pose.y
            phi = math.atan2(ex, ey)
            ax = math.sin(phi)
            az = math.cos(phi)
            self._pos_axis_var.set(f'axis: ({ax:+.2f}, 0.00, {az:+.2f})')
        else:
            self._pos_axis_var.set('axis: (—, —, —)')
        self._pos_omega_disp.set(f'ω: {omega:.3f} rad/s')

        # Update tracked position display
        if pose is not None:
            self._pos_track_x_var.set(f'x: {pose.x:.1f} px')
            self._pos_track_y_var.set(f'y: {pose.y:.1f} px')
            self._pos_track_theta_var.set(f'θ: {math.degrees(pose.theta):.1f}°')
        else:
            self._pos_track_x_var.set('x: — px')
            self._pos_track_y_var.set('y: — px')
            self._pos_track_theta_var.set('θ: — °')

        # Update solver state display
        self._pos_solver_var.set(rot_status)

        # Update live field display
        for var, val in zip(self._pos_field_vars, field):
            var.set(f'{val*1e3:+.3f} mT')
        self._pos_coil_var.set(f'{actual_coil_a:+.3f} A')

        # Update status label
        if bgr is None or pose is None:
            self._pos_status_var.set('Waiting for tracker…')
        elif self._pos_target_px is None:
            self._pos_status_var.set(f'Tracker OK  ({pose.x:.0f}, {pose.y:.0f}) px — click to set target')
        else:
            dist = math.hypot(self._pos_target_px[0] - pose.x,
                              self._pos_target_px[1] - pose.y)
            enabled_str = '  [ACTIVE]' if self._pos_enabled_state else '  [paused]'
            self._pos_status_var.set(f'dist={dist:.0f} px{enabled_str}')

        self._camera_after_id = self.root.after(67, self._refresh_camera)

    def _pos_apply_params(self):
        """Send controller parameters to position_controller node."""
        try:
            k = float(self._pos_k_omega_var.get())
            w = float(self._pos_omega_max_var.get())
            d = float(self._pos_deadzone_var.get())
        except ValueError:
            return
        self.node.set_position_ctrl_param('k_omega',     k)
        self.node.set_position_ctrl_param('omega_max',   w)
        self.node.set_position_ctrl_param('deadzone_m', d)

    def _open_tracker_settings(self):
        """Open (or focus) the tracker settings popup window."""
        if self._tracker_settings_win and tk.Toplevel.winfo_exists(self._tracker_settings_win):
            self._tracker_settings_win.lift()
            return

        win = tk.Toplevel(self.root)
        win.title('Tracker Settings')
        win.resizable(False, False)
        self._tracker_settings_win = win

        def _slider(parent, row, label, from_, to, default, param, scale=1.0, fmt='.0f'):
            ttk.Label(parent, text=label).grid(row=row, column=0, sticky='w', padx=8, pady=3)
            var = tk.DoubleVar(value=default)
            lbl = ttk.Label(parent, text=f'{default:{fmt}}', width=8)

            def _on_change(_):
                v = var.get()
                lbl.config(text=f'{v:{fmt}}')
                self.node.set_tracker_param(param, type(default)(v * scale))

            ttk.Scale(parent, from_=from_, to=to, variable=var,
                      orient='horizontal', length=220,
                      command=_on_change).grid(row=row, column=1, padx=6)
            lbl.grid(row=row, column=2)

        frame = ttk.Frame(win, padding=12)
        frame.pack()

        ttk.Label(frame, text='Detection', font=('', 10, 'bold')).grid(
            row=0, column=0, columnspan=3, sticky='w', pady=(0, 4))
        _slider(frame, 1, 'Threshold',   0,   255, 90,       'threshold',  scale=1.0, fmt='.0f')
        _slider(frame, 2, 'Min area',    0,  5000, 30.0,    'min_area',   scale=1.0, fmt='.0f')
        _slider(frame, 3, 'Max area',    0, 10000, 2000.0,  'max_area',   scale=1.0, fmt='.0f')

        ttk.Separator(frame, orient='horizontal').grid(
            row=4, column=0, columnspan=3, sticky='ew', pady=6)
        ttk.Label(frame, text='Workspace mask', font=('', 10, 'bold')).grid(
            row=5, column=0, columnspan=3, sticky='w', pady=(0, 4))
        _slider(frame, 6, 'Centre X',    0, 1024, 508.0,   'oct_cx',     scale=1.0, fmt='.0f')
        _slider(frame, 7, 'Centre Y',    0, 1024, 494.0,   'oct_cy',     scale=1.0, fmt='.0f')
        _slider(frame, 8, 'Radius',      0, 1024, 510.0,   'oct_radius', scale=1.0, fmt='.0f')

    def _build_position_section(self, parent, start_row, entries_attr):
        row = start_row
        ttk.Label(parent, text='Target Position (meters)',
                  font=('', 10, 'bold')).grid(row=row, column=0, columnspan=3,
                                              pady=(0, 6), sticky='w')
        row += 1

        entries = []
        for label, default in zip(['x (m):', 'y (m):', 'z (m):'],
                                  ['0.0', '0.0', '0.05']):
            ttk.Label(parent, text=label).grid(row=row, column=0, sticky='e',
                                               padx=(0, 6))
            entry = ttk.Entry(parent, width=10)
            entry.insert(0, default)
            entry.grid(row=row, column=1, sticky='w', padx=4)
            entries.append(entry)
            row += 1

        # Store entries under the given attribute name so each tab has its own
        setattr(self, entries_attr, entries)

        ttk.Button(parent, text='Set Position',
                   command=lambda: self._on_set_position(entries)).grid(
            row=row, column=0, columnspan=2, pady=4, sticky='w')
        row += 1

        return row

    # ── Callbacks: called when the user interacts with a widget ─────────────

    def _on_angle_step(self, i, delta):
        """Step button pressed → add delta degrees to the absolute angle."""
        with self.node.lock:
            self.node.manual_angles_deg[i] += delta
            deg = self.node.manual_angles_deg[i]
        # Display normalised to 0-360 so reading is intuitive
        self.angle_displays[i].set(f'{deg % 360:.1f}')
        # Hardware mode: publish immediately on each button press
        if self.node.hardware_mode:
            self.node._publish_manual_commands()

    def _on_angle_entry(self, i):
        """User typed a value in the entry and pressed Enter → parse and apply."""
        try:
            deg = float(self.angle_displays[i].get())
        except ValueError:
            return
        with self.node.lock:
            self.node.manual_angles_deg[i] = deg
        # Normalise display after commit
        self.angle_displays[i].set(f'{deg % 360:.1f}')
        # Hardware mode: publish immediately on entry
        if self.node.hardware_mode:
            self.node._publish_manual_commands()

    def _on_current_change(self):
        current = self.current_var.get()
        self.current_label.config(text=f'{current:+.1f} A')
        with self.node.lock:
            self.node.manual_current = current

    def _on_set_position(self, entries):
        """Read position entry boxes and send to ROS."""
        try:
            x = float(entries[0].get())
            y = float(entries[1].get())
            z = float(entries[2].get())
        except ValueError:
            return
        with self.node.lock:
            self.node.target_position = [x, y, z]

    def _on_set_desired_field(self):
        """Read desired field entries, enable inverse model, and send target."""
        try:
            bx = float(self.desired_field_entries[0].get())
            by = float(self.desired_field_entries[1].get())
            bz = float(self.desired_field_entries[2].get())
        except ValueError:
            return
        self.node.set_field_desired_field(bx, by, bz)
        self.node.set_mode('field')

    def _on_halt(self):
        """Stop the tip workbench before dispatching the existing halt action."""
        self._tip_tab.stop()
        self._policy_bar.take_over()
        self.node.halt_hardware()

    def _on_go_safe(self):
        """Switch to Manual tab (disables inverse mapping) then go to safe position."""
        self.notebook.select(0)
        self._on_tab_changed(self.notebook)
        self.node.go_safe_hardware()

    def _open_monitor(self):
        """Open (or bring to front) the live monitoring window."""
        if self._monitor_win is not None and self._monitor_win._alive:
            self._monitor_win.win.lift()
        else:
            self._monitor_win = MonitorWindow(self.root, self.node)

    def _on_emergency_stop(self):
        """Immediately disable all drives (CW=0) and coil — no motion, instant."""
        self._tip_tab.stop()
        self._policy_bar.take_over()
        if self.node.hardware_mode:
            from std_srvs.srv import Trigger
            self.node.set_mode('off')
            self.node.disable_all_client.call_async(Trigger.Request())
            self.node.coil_disable_client.call_async(Trigger.Request())
            with self.node.lock:
                self.node._coil_enabled = False
        if self._rotating_active:
            self._rotating_active = False
        if getattr(self, '_force_active', False):
            self._force_active = False

    def _on_window_close(self):
        """X button: disable coil + halt motors, then close.

        Waits 2 s before destroying the window so the coil disable SDO
        operations complete before SIGINT is sent to all nodes.  Interrupting
        those SDOs mid-frame corrupts the CAN protocol and leaves the coil
        driver enabled — 2 s covers 3× SDO round-trips with full 1 s timeouts.
        """
        self._tip_tab.stop()
        if self.node.hardware_mode:
            from std_srvs.srv import Trigger
            self.node.coil_disable_client.call_async(Trigger.Request())
            self.node.halt_client.call_async(Trigger.Request())
            with self.node.lock:
                self.node._coil_enabled = False
        self.root.after(2000, self.root.destroy)

    def _parse_rotating_params(self):
        """Parse the rotating tab entries. Returns (axis, B_mag_T, omega, k_phase)
        or raises ValueError on bad input."""
        ax = float(self.rot_axis_entries[0].get())
        ay = float(self.rot_axis_entries[1].get())
        az = float(self.rot_axis_entries[2].get())
        B_mag = float(self.rot_magnitude_entry.get()) * 1e-3   # mT → T
        omega = 2.0 * math.pi * float(self.rot_freq_entry.get())
        k_phase = float(self.rot_kphase_entry.get())
        return [ax, ay, az], B_mag, omega, k_phase

    def _rot_toggle_csv_record(self):
        if self._rot_csv_recording:
            self._rot_csv_recording = False
            if self._rot_csv_file is not None:
                self._rot_csv_file.close()
                self._rot_csv_file = None
                self._rot_csv_writer = None
            self._rot_csv_btn.config(text='⏺ CSV', bg='#444')
        else:
            out_dir = Path.home() / 'hybnetic_recordings'
            out_dir.mkdir(exist_ok=True)
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            csv_fname = str(out_dir / f'rot_{stamp}.csv')
            self._rot_csv_file = open(csv_fname, 'w', newline='')
            self._rot_csv_writer = csv.writer(self._rot_csv_file)
            self._rot_csv_writer.writerow([
                'time_s',
                'mag1_act_deg', 'mag2_act_deg', 'mag3_act_deg', 'mag4_act_deg',
                'mag1_vel_rads', 'mag2_vel_rads', 'mag3_vel_rads', 'mag4_vel_rads',
                'mag1_cmd_vel_rads', 'mag2_cmd_vel_rads', 'mag3_cmd_vel_rads', 'mag4_cmd_vel_rads',
                'mag1_cmd_deg', 'mag2_cmd_deg', 'mag3_cmd_deg', 'mag4_cmd_deg',
                'coil_cmd_A', 'coil_act_A',
                'field_x_T', 'field_y_T', 'field_z_T',
                'B_mag_cmd_T',
                'omega_rads', 'rot_axis_x', 'rot_axis_y', 'rot_axis_z',
            ])
            self._rot_csv_t0 = time.monotonic()
            self._rot_csv_recording = True
            self._rot_csv_btn.config(text='⏹ CSV', bg='#880088')
            self.node.get_logger().info(f'Rotating field CSV recording: {csv_fname}')

    def _on_start_rotating(self):
        """Push params, then switch to rotating mode. control_mode_node's
        on_activate() for rotating mode always resets any stale solution when
        entering the mode, regardless of what mode was previously active — so
        a single mode switch gets the same clean-slate guarantee the old
        disable/clear/enable dance was manually achieving."""
        try:
            axis, B_mag, omega, k_phase = self._parse_rotating_params()
        except ValueError:
            self.rot_status_var.set('Solver: invalid input')
            return
        self.node.set_rotating_node_params(axis, B_mag, omega, k_phase)
        self.node.set_mode('rotating')
        self._rotating_active = True
        with self.node.lock:
            self.node.mode = 'rotating'

    def _on_apply_rotating(self):
        """Push updated params to the running node — re-solves in background,
        continues commanding with the previous solution until the new one is ready.
        Works whether the node is currently enabled or not."""
        try:
            axis, B_mag, omega, k_phase = self._parse_rotating_params()
        except ValueError:
            self.rot_status_var.set('Solver: invalid input')
            return
        self.node.set_rotating_node_params(axis, B_mag, omega, k_phase)

    def _on_stop_rotating(self):
        """Switch control_mode_node out of rotating mode."""
        self.node.set_mode('off')
        self._rotating_active = False
        with self.node.lock:
            self.node.mode = 'manual'

    def _on_tab_changed(self, notebook):
        """
        Called when the user clicks a tab.

        Inverse/Rotating → Manual: sync sliders to the magnet angles the
          inverse model last commanded, then disable inverse_field_mapping.

        Manual → Inverse: switch mode but do NOT enable inverse_field_mapping
          yet — magnets hold position until user presses Set Desired Field.

        Any → Rotating: do nothing here; Start button enables the mode.
        """
        tab_name = notebook.tab(notebook.select(), 'text').strip()
        entering_tip = 'Tip' in tab_name
        if hasattr(self, '_tip_tab') and self._tip_tab.visible and not entering_tip:
            self._tip_tab.leave()

        def _stop_rotating():
            if self._rotating_active:
                self.node.set_mode('off')
                self._rotating_active = False

        def _stop_force():
            if getattr(self, '_force_active', False):
                self.node.set_mode('off')
                self._force_active = False

        # Track position tab visibility for camera refresh loop + image callback
        entering_pos = 'Position' in tab_name
        self._set_camera_visible(entering_pos)

        # Clear force-tracked ownership when leaving the Force tab
        if 'Force' not in tab_name:
            self._on_force_tab = False
            self._sync_force_tracked_mode()

        # Leaving Position Control tab — stop the controller
        if self._pos_enabled_state and not entering_pos:
            self._pos_on_stop()

        if 'Manual' in tab_name:
            _stop_rotating()
            _stop_force()
            # Sync entry displays to what the inverse model last commanded
            with self.node.lock:
                current_angles_rad = self.node.computed_angles[:]
            for i, ang_rad in enumerate(current_angles_rad):
                deg = math.degrees(ang_rad)
                self.angle_displays[i].set(f'{deg % 360:.1f}')
                with self.node.lock:
                    self.node.manual_angles_deg[i] = deg
            with self.node.lock:
                self.node.mode = 'manual'
            self.node.set_mode('off')
        elif 'Inverse' in tab_name:
            _stop_rotating()
            _stop_force()
            # Switch mode but leave inverse disabled until user sets a field
            with self.node.lock:
                self.node.mode = 'inverse'
        elif 'Position' in tab_name:
            _stop_rotating()
            _stop_force()
            self.node.set_mode('off')
        elif 'Force' in tab_name:
            _stop_rotating()
            self.node.set_mode('off')
            self._on_force_tab = True
            self._sync_force_tracked_mode()
            # Without this, self.node.mode stays 'manual' and _timer_publish's
            # manual-mode branch keeps publishing zeroed commands to the same
            # /arm_controller/commands + /hybnetic/magnetic_inputs topics that
            # force_control_node is holding — the two publishers race, which
            # looked like the commanded angles/current periodically resetting to 0.
            with self.node.lock:
                self.node.mode = 'force'
        elif entering_tip:
            _stop_rotating()
            _stop_force()
            self.node.set_mode('off')
            self._tip_tab.enter()
        # Rotating tab: do nothing — Solve & Start button drives the transition

    # ── Display refresh loop ─────────────────────────────────────────────────

    def _refresh_display(self):
        """
        Called every 200ms to update displayed values.
        This runs in the GUI thread — it reads shared data (protected by lock)
        and updates the tkinter labels.

        We use root.after() instead of a while loop because tkinter's mainloop
        won't let you block inside it. after(ms, fn) schedules fn to run after
        ms milliseconds without blocking.
        """
        with self.node.lock:
            field = self.node.actual_field[:]
            angles = self.node.computed_angles[:]
            current = self.node.computed_current
            hw_init = self.node.hw_initialized
            hw_angles = self.node.manual_angles_deg[:]
            actual_angles = self.node.actual_magnet_angles_deg[:]
            coil_enabled = self.node._coil_enabled
            actual_coil_a = self.node._actual_coil_current
            rot_status = self.node.rotating_status
            achieved_force = self.node.achieved_force[:]
            force_status = self.node.force_status

        self._tip_tab.refresh(angles, current)
        self._policy_bar.refresh()

        # Update coil toggle button and actual current display
        if coil_enabled:
            self._coil_btn.config(text='Coil ON', bg='#007700')
        else:
            self._coil_btn.config(text='Coil OFF', bg='#444444')
        self.actual_current_var.set(f'{actual_coil_a:+.3f} A')

        # Once real positions arrive, sync the target angle entry displays
        if hw_init and not getattr(self, '_hw_synced', False):
            for i, deg in enumerate(hw_angles):
                self.angle_displays[i].set(f'{deg % 360:.1f}')
            self._hw_synced = True

        # Update actual angle readback displays
        for var, deg in zip(self.actual_angle_vars, actual_angles):
            var.set(f'{deg:.1f}')

        # Update manual tab field display
        for var, val in zip(self.manual_field_vars, field):
            var.set(f'{val:+.4f} T')

        # Update inverse tab computed commands display — normalise to 0-360
        for var, ang_rad in zip(self.computed_angle_vars, angles):
            var.set(f'{math.degrees(ang_rad) % 360:.2f}°')
        self.computed_current_var.set(f'{current:+.4f} A')

        # Update inverse tab field display
        for var, val in zip(self.inverse_field_vars, field):
            var.set(f'{val:+.4f} T')

        # Update rotating field tab field display and solver status
        for var, val in zip(self.rotating_field_vars, field):
            var.set(f'{val:+.4f} T')
        self.rot_status_var.set(f'Solver: {rot_status}')

        # Update force control tab: achieved force, status, and commanded/actual
        # motor state (shared /hybnetic/magnetic_inputs + /joint_states values).
        for var, val in zip(self._force_vars, achieved_force):
            var.set(f'{val:+.4f} N')
        self._force_status_var.set(force_status)
        self._force_check_awaiting(force_status)
        for var, ang_rad in zip(self._force_cmd_angle_vars, angles):
            var.set(f'{math.degrees(ang_rad) % 360:.2f}°')
        self._force_cmd_current_var.set(f'{current:+.4f} A')

        # When Tracked mode is selected, mirror live tracker position into the entry fields.
        if self._force_source_var.get() == 'tracked':
            with self.node.lock:
                pos = self.node._tracked_pos_mm
            if pos is not None:
                for entry, val_m in zip(
                        [self._force_pos_entries[0], self._force_pos_entries[2]],
                        [pos.x / 1000.0,             pos.z / 1000.0]):
                    entry.delete(0, 'end')
                    entry.insert(0, f'{val_m:.4f}')

        # ── Derive mode text and color from solver status string ────────────
        rs = rot_status.lower()
        if 'aligning (full)' in rs:
            mode_text  = 'Mode 1 — Full Align'
            mode_color = '#cc6600'
        elif 'aligning (live)' in rs:
            mode_text  = 'Mode 2 — Live Align'
            mode_color = '#0077cc'
        elif rs.startswith('rotating'):
            mode_text  = 'Mode 3 — Rotating'
            mode_color = '#007700'
        elif rs == 'idle':
            mode_text  = 'Idle'
            mode_color = '#888888'
        elif rs.startswith('solving'):
            mode_text  = 'Solving…'
            mode_color = '#884400'
        else:
            mode_text  = rot_status[:30]
            mode_color = '#888888'

        # Update rotating tab live state
        self._rot_mode_var.set(mode_text)
        self._rot_mode_lbl.config(fg=mode_color)
        for i in range(4):
            cmd_deg    = math.degrees(angles[i]) % 360.0
            actual_deg = actual_angles[i]
            err_deg    = (cmd_deg - actual_deg + 180.0) % 360.0 - 180.0
            self._rot_cmd_phase_vars[i].set(f'{cmd_deg:7.2f}')
            self._rot_actual_phase_vars[i].set(f'{actual_deg:7.2f}')
            self._rot_err_phase_vars[i].set(f'{err_deg:+7.2f}')
        self._rot_cmd_coil_var.set(f'{current:+.3f}')
        self._rot_actual_coil_var.set(f'{actual_coil_a:+.3f}')

        # Update position tab mode indicator and live phases
        self._pos_mode_var.set(mode_text)
        self._pos_mode_lbl.config(fg=mode_color)
        for i in range(4):
            cmd_deg    = math.degrees(angles[i]) % 360.0
            actual_deg = actual_angles[i]
            err_deg    = (cmd_deg - actual_deg + 180.0) % 360.0 - 180.0
            self._pos_cmd_phase_vars[i].set(f'{cmd_deg:7.2f}')
            self._pos_actual_phase_vars[i].set(f'{actual_deg:7.2f}')
            self._pos_err_phase_vars[i].set(f'{err_deg:+7.2f}')
        self._pos_cmd_coil_var.set(f'{current:+.3f}')
        self._pos_actual_coil_var.set(f'{actual_coil_a:+.3f}')

        # ── Rotating tab CSV recording (5 Hz, same cadence as display) ────────
        if self._rot_csv_recording and self._rot_csv_writer is not None:
            t_s = time.monotonic() - self._rot_csv_t0

            with self.node._monitor_lock:
                act_ang = [q[-1] if q else float('nan') for q in self.node._m_ang]
                act_vel = [q[-1] if q else float('nan') for q in self.node._m_vel]

            with self.node.lock:
                cmd_ang   = list(self.node.computed_angles)
                cmd_coil  = float(self.node.computed_current)
                act_coil  = float(self.node._actual_coil_current)
                cmd_vel   = list(self.node._cmd_vel_hw)
                field     = self.node.actual_field[:]
                b_mag_cmd = float(self.node._B_mag_cmd)
                omega     = float(self.node._omega)
                rot_ax    = self.node._rotation_axis

            cmd_deg = [math.degrees(a) for a in cmd_ang] if len(cmd_ang) == 4 else [float('nan')] * 4

            self._rot_csv_writer.writerow([
                f'{t_s:.3f}',
                *[f'{a:.3f}' for a in act_ang],
                *[f'{v:.4f}' for v in act_vel],
                *[f'{v:.4f}' for v in cmd_vel],
                *[f'{d:.3f}' for d in cmd_deg],
                f'{cmd_coil:.4f}', f'{act_coil:.4f}',
                *[f'{f:.6f}' for f in field],
                f'{b_mag_cmd:.6f}',
                f'{omega:.4f}', f'{rot_ax[0]:.4f}', f'{rot_ax[1]:.4f}', f'{rot_ax[2]:.4f}',
            ])

        # ── Force tab CSV recording (5 Hz, same cadence as display) ───────────
        if self._force_csv_recording and self._force_csv_writer is not None:
            t_s = time.monotonic() - self._force_csv_t0
            try:
                target = [float(e.get()) for e in self._force_pos_entries]
                direction = [float(e.get()) for e in self._force_dir_entries]
            except ValueError:
                target = [float('nan')] * 3
                direction = [float('nan')] * 3
            cmd_deg = [math.degrees(a) for a in angles] if len(angles) == 4 else [float('nan')] * 4

            self._force_csv_writer.writerow([
                f'{t_s:.3f}',
                *[f'{v:.4f}' for v in target],
                *[f'{v:.4f}' for v in direction],
                f'{current:.4f}',
                *[f'{d:.3f}' for d in cmd_deg],
                *[f'{a:.3f}' for a in actual_angles],
                *[f'{f:.6f}' for f in achieved_force],
                force_status,
            ])

        # Schedule the next refresh (200ms = 5 times per second, enough for display)
        self.root.after(200, self._refresh_display)

    def run(self):
        """Start the tkinter event loop. This blocks until the window is closed."""
        self.root.mainloop()


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main(args=None):
    # Step 1: Initialize the ROS2 system (must be done before creating any node)
    rclpy.init(args=args)

    # Step 2: Create the node
    node = ControlPanelNode()

    # Step 3: Start the ROS2 spin loop in a background thread.
    # rclpy.spin() keeps the node alive and processes incoming messages.
    # daemon=True means: when the main program exits, this thread exits too.
    ros_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    ros_thread.start()

    # Step 4: Create and run the GUI in the main thread.
    # gui.run() calls tkinter's mainloop() which blocks until window is closed.
    gui = ControlPanelGUI(node)
    gui.run()

    # Step 5: When the window is closed, clean up ROS2.
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
