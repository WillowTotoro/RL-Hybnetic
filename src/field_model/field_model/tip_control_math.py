"""ROS-independent axial-dipole allocation; all vectors are in the T-frame.

The 2D angle is measured from +Z towards +X, about +Y. Local +X is
the tether axis pointing towards its red tip; dipole_local[0] is signed.
"""
import math

import numpy as np


def wrap_angle(angle):
    """Return the shortest directed angle in [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def axis_from_angle(angle):
    """Convert the X–Z plane angle to a directed 3D unit axis."""
    return np.array([math.sin(angle), 0.0, math.cos(angle)])


def allocate_field(moment, torque, parallel_field, field_max):
    """Allocate only torque perpendicular to moment, with a bounded field.

    Returns (field, allocated torque, saturation). Parallel field is measured
    along the magnetic moment, including its polarity. This allocation also
    works for a 3D moment and torque; roll torque is unachievable.
    """
    moment = np.asarray(moment, dtype=float)
    torque = np.asarray(torque, dtype=float)
    magnitude = float(np.linalg.norm(moment))
    if magnitude <= 1e-12:
        raise ValueError('dipole magnitude must be nonzero')
    direction = moment / magnitude
    transverse = np.cross(torque, moment) / magnitude ** 2
    parallel = float(np.clip(parallel_field, 0.0, field_max))
    available = math.sqrt(max(0.0, field_max ** 2 - parallel ** 2))
    transverse_norm = float(np.linalg.norm(transverse))
    saturated = transverse_norm > available
    if saturated:
        transverse *= available / transverse_norm
    field = transverse + parallel * direction
    return field, np.cross(moment, field), saturated
