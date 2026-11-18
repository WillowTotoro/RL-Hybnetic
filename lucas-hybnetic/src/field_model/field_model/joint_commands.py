"""Shared joint-command builders for the merged control_mode_node.

Single source of truth for the hardware joint-name order and the sim
14-element command layout, replacing copies that were previously duplicated
across inverse_field_mapping.py, force_control_node.py, and
rotating_field_node.py.
"""
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from hybnetic_interfaces.msg import MagneticInputs

# Hardware joint name mapping: solver index -> CAN joint name.
# Solver index 0 -> joint1  (magnet at [ 0.337,  0,  0.105])
# Solver index 1 -> joint3  (magnet at [ 0.337,  0, -0.105])
# Solver index 2 -> joint2  (magnet at [-0.337,  0,  0.105])
# Solver index 3 -> joint4  (magnet at [-0.337,  0, -0.105])
HW_JOINT_NAMES = ['joint1', 'joint3', 'joint2', 'joint4']

# Arm joint names for the sim 14-element Float64MultiArray.
ARM_JOINT_NAMES = ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6']

# Magnet angle feedback: URDF names (same after hardware_bridge remaps CAN->URDF).
MAGNET_JS_NAMES = ['magnet_1_joint', 'magnet_2_joint', 'magnet_3_joint', 'magnet_4_joint']


def build_hw_position_cmd(stamp, angles) -> JointState:
    cmd = JointState()
    cmd.header.stamp = stamp
    cmd.name = list(HW_JOINT_NAMES)
    cmd.position = [float(a) for a in angles]
    return cmd


def build_hw_velocity_cmd(stamp, velocities) -> JointState:
    cmd = JointState()
    cmd.header.stamp = stamp
    cmd.name = list(HW_JOINT_NAMES)
    cmd.velocity = [float(v) for v in velocities]
    return cmd


def build_sim_cmd(arm_positions, magnet_cmds) -> Float64MultiArray:
    """14-element layout: joint_1..6, magnet_1..4_joint, magnet_1..4_dummy_joint
    (matches arm_controller.joints in ros2_controllers.yaml)."""
    cmd = Float64MultiArray()
    magnet_cmds = [float(a) for a in magnet_cmds]
    cmd.data = list(arm_positions) + magnet_cmds + magnet_cmds
    return cmd


def build_magnetic_inputs(magnet_angles, coil_current) -> MagneticInputs:
    msg = MagneticInputs()
    msg.magnet_angles = [float(a) for a in magnet_angles]
    msg.coil_current = float(coil_current)
    return msg
