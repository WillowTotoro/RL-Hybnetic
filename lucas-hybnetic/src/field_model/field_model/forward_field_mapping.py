#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from hybnetic_interfaces.msg import MagneticInputs
from hybnetic_interfaces.msg import MagneticGradientArray
from geometry_msgs.msg import Point
from geometry_msgs.msg import Vector3
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64
from field_model.field_models import *


# How long an actual-current measurement stays valid before falling back to
# the commanded value.  Covers the 20 Hz publish rate of coil_canopen_node
# with some margin.
_ACTUAL_CURRENT_TIMEOUT_S = 0.5


class ForwardFieldMappingNode(Node):
    def __init__(self):
        super().__init__("forward_field_mapping")

        self.coil_current_cmd = 0.0   # commanded current from /hybnetic/magnetic_inputs
        self.magnet_angles    = [0, 0, 0, 0]
        self.field_position   = [0, 0, 0]

        # Actual coil current from coil_canopen_node (hardware only).
        # None means no measurement has arrived yet → use commanded value instead.
        self._actual_coil_current      = None
        self._actual_coil_current_time = None   # rclpy.time.Time of last message

        # Magnet joint names as reported by joint_state_broadcaster.
        self._magnet_joint_names = [
            'magnet_1_joint', 'magnet_2_joint',
            'magnet_3_joint', 'magnet_4_joint']

        self.create_subscription(
            MagneticInputs, '/hybnetic/magnetic_inputs',
            self._on_magnetic_inputs, 1)
        self.create_subscription(
            JointState, '/joint_states',
            self._on_joint_states, 1)
        self.create_subscription(
            Point, '/hybnetic/field_position',
            self._on_field_position, 1)

        # Actual measured coil current — published by coil_canopen_node on hardware.
        # On simulation this topic is never published, so the callback is never
        # triggered and we fall back to the commanded value automatically.
        self.create_subscription(
            Float64, '/hybnetic/actual_coil_current',
            self._on_actual_coil_current, 10)

        self.gradient_publisher_ = self.create_publisher(
            MagneticGradientArray, '/hybnetic/gradient_array', 1)
        self.field_publisher_ = self.create_publisher(
            Vector3, '/hybnetic/actual_field_vector', 1)

        self.create_timer(0.05, self._publish_field)  # 20 Hz

    # ── Callbacks ──────────────────────────────────────────────────────────────

    def _on_magnetic_inputs(self, msg: MagneticInputs):
        self.coil_current_cmd = float(msg.coil_current)

    def _on_joint_states(self, msg: JointState):
        positions = dict(zip(msg.name, msg.position))
        for i, name in enumerate(self._magnet_joint_names):
            if name in positions:
                self.magnet_angles[i] = positions[name]

    def _on_field_position(self, msg: Point):
        self.field_position = [msg.x, msg.y, msg.z]

    def _on_actual_coil_current(self, msg: Float64):
        """Receives measured coil current from coil_canopen_node (hardware only)."""
        self._actual_coil_current      = msg.data
        self._actual_coil_current_time = self.get_clock().now()

    # ── Field computation ──────────────────────────────────────────────────────

    def _get_coil_current(self) -> float:
        """Return the coil current to use for field computation.

        Uses the measured actual current when a recent measurement is available
        (hardware mode).  Falls back to the commanded value when no measurement
        has arrived — which is always the case in simulation.
        """
        if self._actual_coil_current is not None:
            age_s = (self.get_clock().now()
                     - self._actual_coil_current_time).nanoseconds * 1e-9
            if age_s < _ACTUAL_CURRENT_TIMEOUT_S:
                return self._actual_coil_current
        return self.coil_current_cmd

    def _publish_field(self):
        coil_current = self._get_coil_current()
        [b, grad_b]  = calculate_total_field_and_gradient(
            self.magnet_angles, self.field_position, coil_current)

        self.get_logger().debug(
            f"Coil current: {coil_current:.3f} A  "
            f"magnet angles: {self.magnet_angles}  "
            f"position: {self.field_position}")
        self.get_logger().debug(f"Field (T-frame): {b}")

        field_msg = Vector3()
        field_msg.x, field_msg.y, field_msg.z = b[0], b[1], b[2]

        gradient_msg = MagneticGradientArray()
        gradient_msg.dbx_dx = grad_b[0]
        gradient_msg.dbx_dy = grad_b[1]
        gradient_msg.dbx_dz = grad_b[2]
        gradient_msg.dby_dy = grad_b[3]
        gradient_msg.dby_dz = grad_b[4]

        self.field_publisher_.publish(field_msg)
        self.gradient_publisher_.publish(gradient_msg)


def main(args=None):
    rclpy.init(args=args)
    node = ForwardFieldMappingNode()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
