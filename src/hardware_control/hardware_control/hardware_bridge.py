#!/usr/bin/env python3
"""
hardware_bridge.py — Bridge real motor feedback into the ROS2 ecosystem.

Subscribes:  /el6_canopen/joint_states  (JointState, names: joint1-4)
Publishes:   /joint_states              (JointState, names: magnet_1_joint-4 + arm joints)

This lets robot_state_publisher drive RViz and forward_field_mapping
compute the actual magnetic field — both based on real motor positions.

Joint name mapping (hardware -> ROS/URDF):
  joint1 -> magnet_1_joint  (+0.337, upper z)
  joint2 -> magnet_3_joint  (-0.337, upper z)
  joint3 -> magnet_2_joint  (+0.337, lower z)
  joint4 -> magnet_4_joint  (-0.337, lower z)

  Pairs: magnet 1&2 are the +0.337 side; magnet 3&4 are the -0.337 side.

Arm joints are filled with the home pose (static -- the real arm doesn't move).

Direction / angle convention:
  Sign correction (dir_signs) is applied once, inside el6_canopen_node, as close
  to the CAN signal as possible (configured in hardware_bringup.launch.xml).
  This bridge is a pure passthrough — angles arrive already in physical convention:
    positive = CCW rotation from above.
  The URDF handles the remaining visual offset: lower magnets (2,4) have a pi yaw
  in their joint origin to match their physically inverted mounting.

Convention summary:
  /el6_canopen/joint_states : physical angle [rad] after canopen dir_signs
  /joint_states (magnet_*)  : same physical angle [rad], no transform applied
  field_model / GUI display : same convention, positive = CCW from above
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

# CAN joint name -> URDF magnet joint name
#
# IMPORTANT — the CAN joint numbering does NOT match the GUI/URDF magnet numbering:
#
#   CAN drive  | el6_canopen joint | GUI / URDF magnet | set_zero_here service
#   -----------|-------------------|-------------------|--------------------------
#   node 0x02  | joint1            | magnet_1          | set_zero_here_joint1
#   node 0x03  | joint2            | magnet_3          | set_zero_here_joint2
#   node 0x04  | joint3            | magnet_2          | set_zero_here_joint3
#   node 0x05  | joint4            | magnet_4          | set_zero_here_joint4
#
# Magnets 2 and 3 are SWAPPED between CAN joint number and URDF magnet number
# because the physical cable routing brought joint2 to the magnet_3 position
# and joint3 to the magnet_2 position on the REGO end-effector.
HW_NAMES     = ['joint1', 'joint2', 'joint3', 'joint4']
MAGNET_NAMES = ['magnet_1_joint', 'magnet_3_joint', 'magnet_2_joint', 'magnet_4_joint']
DUMMY_NAMES  = ['magnet_1_dummy_joint', 'magnet_3_dummy_joint',
                'magnet_2_dummy_joint', 'magnet_4_dummy_joint']

ARM_JOINT_NAMES = ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6']
ARM_HOME_POSE   = [0.0, -1.5707963, 2.356, -3.1416, 0.785, -1.5707963]


class HardwareBridge(Node):
    def __init__(self):
        super().__init__('hardware_bridge')

        self.pub = self.create_publisher(JointState, '/joint_states', 10)
        self.create_subscription(
            JointState, '/el6_canopen/joint_states', self._on_hw_js, 10)

        self.get_logger().info(
            'Hardware bridge running: /el6_canopen/joint_states -> /joint_states')

    def _on_hw_js(self, msg: JointState):
        hw_pos = dict(zip(msg.name, msg.position))
        hw_vel = dict(zip(msg.name, msg.velocity)) if msg.velocity else {}
        hw_eff = dict(zip(msg.name, msg.effort))   if msg.effort   else {}

        magnet_pos = [hw_pos.get(n, 0.0) for n in HW_NAMES]
        magnet_vel = [hw_vel.get(n, 0.0) for n in HW_NAMES]
        magnet_eff = [hw_eff.get(n, 0.0) for n in HW_NAMES]

        out = JointState()
        out.header.stamp = self.get_clock().now().to_msg()
        out.name     = ARM_JOINT_NAMES + MAGNET_NAMES           + DUMMY_NAMES
        out.position = ARM_HOME_POSE   + magnet_pos             + magnet_pos
        out.velocity = [0.0] * 6       + magnet_vel             + magnet_vel
        out.effort   = [0.0] * 6       + magnet_eff             + magnet_eff

        self.pub.publish(out)


def main():
    rclpy.init()
    node = HardwareBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
