"""
Motor command helpers for the characterization node.

CAN joint name mapping (from el6_canopen hardware config):
  magnet_1 → CAN joint1
  magnet_2 → CAN joint3
  magnet_3 → CAN joint2
  magnet_4 → CAN joint4
"""

import math
from sensor_msgs.msg import JointState

# Maps logical magnet index (0-based) to CAN joint name
MAGNET_TO_CAN = {0: 'joint1', 1: 'joint3', 2: 'joint2', 3: 'joint4'}

# Maps joint_states feedback name to magnet index (0-based)
FEEDBACK_NAME_TO_IDX = {
    'magnet_1_joint': 0,
    'magnet_2_joint': 1,
    'magnet_3_joint': 2,
    'magnet_4_joint': 3,
}


def velocity_jointstate(magnet_idx: int, speed_deg_per_s: float) -> JointState:
    """Velocity command for ONE magnet — el6_canopen sets it to spin mode.
    Other magnets are not mentioned and keep their current hold targets.
    """
    msg = JointState()
    msg.name     = [MAGNET_TO_CAN[magnet_idx]]
    msg.velocity = [math.radians(speed_deg_per_s)]
    return msg


def angles_deg_to_jointstate(angles_deg: list[float], stamp=None) -> JointState:
    """
    Build a JointState command for all 4 magnets.
    angles_deg: [m1, m2, m3, m4] in degrees.
    """
    msg = JointState()
    if stamp is not None:
        msg.header.stamp = stamp
    names = []
    positions = []
    for idx, deg in enumerate(angles_deg):
        names.append(MAGNET_TO_CAN[idx])
        positions.append(math.radians(deg))
    msg.name = names
    msg.position = positions
    return msg
