#!/usr/bin/env python3
"""
HybNetic closed-loop position controller (headless).

All error and distance calculations are in physical metres.
Pixel→metre conversion happens once on receiving pose/target.

Topics subscribed:
  /hybnetic/tracker/pose     Pose2D  — robot position in pixels + heading [rad]
  /hybnetic/position_target  Pose2D  — target position in pixels (x,y; theta unused)
  /hybnetic/position_enabled Bool    — True = actively control, False = stop

Topics published:
  /hybnetic/rotation_axis   Vector3
  /hybnetic/omega           Float64
  /hybnetic/field_position  Point
  /hybnetic/B_mag           Float64

Parameters:
  px_per_m      float  2611.5  — pixels per metre; calibrate as oct_radius_px / oct_radius_m
  oct_cx        float  508.0   — octagon centre x [px] — must match tracker oct_cx
  oct_cy        float  494.0   — octagon centre y [px] — must match tracker oct_cy
  workspace_y   float  0.135   — y coordinate of workspace plane [m]
  B_mag         float  5e-3    — field magnitude [T]
  deadzone_m    float  0.006   — stop when closer than this [m]  (≈15.6 px at default scale)
  k_omega       float  15.0    — proportional gain [rad/s per m]
  omega_max     float  1.0     — maximum omega [rad/s]
  control_rate  float  10.0    — control loop rate [Hz]

Coordinate convention:
  image-X  → physical-Z   (right in image = +Z)
  image-Y  → physical-X   (but NEGATED: down  in image = −X)
  Physical Y is always workspace_y (fixed workspace plane).

Rotation axis derivation:
  To drive the capsule toward (ex, ez) in physical XZ, the rolling-field
  rotation axis is the vector perpendicular to the motion in the XZ plane.
  The pixel scale factor cancels in the normalised ratio, so the formula
  phi = atan2(ex, ez) works identically in both pixel and metre coordinates.
"""

import math
import threading

import rclpy
import rclpy.parameter
from rclpy.node import Node
from geometry_msgs.msg import Pose2D, Point, Vector3
from std_msgs.msg import Bool, Float64


class PositionControllerNode(Node):

    def __init__(self):
        super().__init__('position_controller')

        self.declare_parameter('px_per_m',     2611.5)
        self.declare_parameter('oct_cx',       508.0)
        self.declare_parameter('oct_cy',       494.0)
        self.declare_parameter('workspace_y',  0.135)
        self.declare_parameter('B_mag',        5e-3)
        self.declare_parameter('deadzone_m',   0.006)   # metres
        self.declare_parameter('k_omega',      15.0)    # rad/s per metre
        self.declare_parameter('omega_max',    1.0)     # rad/s
        self.declare_parameter('control_rate', 10.0)

        self._lock    = threading.Lock()
        # Pose and target stored in physical metres: (x, z) in the XZ workspace plane.
        self._pose_m:   tuple[float, float] | None = None
        self._target_m: tuple[float, float] | None = None
        self._enabled = False

        self.create_subscription(Pose2D, '/hybnetic/tracker/pose',     self._cb_pose,    10)
        self.create_subscription(Pose2D, '/hybnetic/position_target',  self._cb_target,   1)
        self.create_subscription(Bool,   '/hybnetic/position_enabled', self._cb_enabled,  1)

        self._pub_axis  = self.create_publisher(Vector3, '/hybnetic/rotation_axis',  1)
        self._pub_omega = self.create_publisher(Float64, '/hybnetic/omega',           1)
        self._pub_pos   = self.create_publisher(Point,   '/hybnetic/field_position',  1)
        self._pub_B_mag = self.create_publisher(Float64, '/hybnetic/B_mag',           1)

        rate = self.get_parameter('control_rate').value
        self.create_timer(1.0 / rate, self._control_loop)
        self.get_logger().info('Position controller ready.')

    # ── pixel → metre helper ──────────────────────────────────────────────────

    def _px_to_m(self, px_x: float, px_y: float) -> tuple[float, float]:
        """Convert image pixel coordinates to physical (x, z) in metres."""
        scale = self.get_parameter('px_per_m').value
        cx    = self.get_parameter('oct_cx').value
        cy    = self.get_parameter('oct_cy').value
        phys_x = -(px_y - cy) / scale   # image-Y → physical-X (negated)
        phys_z =  (px_x - cx) / scale   # image-X → physical-Z
        return phys_x, phys_z

    # ── subscriptions ─────────────────────────────────────────────────────────

    def _cb_pose(self, msg: Pose2D):
        x_m, z_m = self._px_to_m(msg.x, msg.y)
        with self._lock:
            self._pose_m = (x_m, z_m)

    def _cb_target(self, msg: Pose2D):
        x_m, z_m = self._px_to_m(msg.x, msg.y)
        with self._lock:
            self._target_m = (x_m, z_m)

    def _cb_enabled(self, msg: Bool):
        with self._lock:
            self._enabled = msg.data

    # ── control loop ──────────────────────────────────────────────────────────

    def _control_loop(self):
        with self._lock:
            pose_m   = self._pose_m
            target_m = self._target_m
            enabled  = self._enabled

        if not enabled or pose_m is None or target_m is None:
            return

        self._publish_field_position(pose_m[0], pose_m[1])

        ex = target_m[0] - pose_m[0]   # physical X error [m]
        ez = target_m[1] - pose_m[1]   # physical Z error [m]
        distance = math.hypot(ex, ez)

        deadzone = self.get_parameter('deadzone_m').value
        if distance < deadzone:
            w = Float64()
            w.data = 0.0
            self._pub_omega.publish(w)   # stop spinning — do NOT publish axis
            return

        # Axis perpendicular to desired motion in XZ plane: rotate error 90°.
        # Motion direction (ex, ez) → axis (ez, 0, -ex) / distance
        axis_x =  ez / distance
        axis_z = -ex / distance

        k     = self.get_parameter('k_omega').value
        w_max = self.get_parameter('omega_max').value
        omega = min(k * distance, w_max)

        self.get_logger().info(
            f'ctrl: dist={distance*1e3:.1f}mm  '
            f'axis=({axis_x:+.3f},0,{axis_z:+.3f})  omega={omega:.3f}',
            throttle_duration_sec=1.0)
        self._publish_axis_omega((axis_x, 0.0, axis_z), omega)

    # ── publishers ────────────────────────────────────────────────────────────

    def _publish_axis_omega(self, axis: tuple, omega: float):
        v = Vector3()
        v.x, v.y, v.z = axis
        self._pub_axis.publish(v)
        w = Float64()
        w.data = omega
        self._pub_omega.publish(w)

    def _publish_field_position(self, phys_x: float, phys_z: float):
        p = Point()
        p.x = phys_x
        p.y = float(self.get_parameter('workspace_y').value)
        p.z = phys_z
        self._pub_pos.publish(p)

    def _publish_B_mag(self):
        msg = Float64()
        msg.data = float(self.get_parameter('B_mag').value)
        self._pub_B_mag.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = PositionControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
