"""Field control mode: desired field vector -> magnet angles + coil current.

Ported from the old inverse_field_mapping.py node, minus the ad hoc duplicate
rotating-field feature it used to carry (superseded by rotating_mode.py's real
implementation).
"""
import math
import time

import numpy as np
from geometry_msgs.msg import Vector3

from field_model.field_models import (
    calculate_field_coil, calculate_next_angle_field, calculate_total_field,
)
from field_model import joint_commands


class FieldModeController:
    def __init__(self, node, magnetic_inputs_pub, motor_pub, desired_field_vector_pub):
        self.node = node
        self._magnetic_inputs_pub = magnetic_inputs_pub
        self._motor_pub = motor_pub
        self._desired_field_vector_pub = desired_field_vector_pub

        node.declare_parameter('field.desired_field', [0.01, 0.0, 0.0])
        self._desired_field = np.array(node.get_parameter('field.desired_field').value, dtype=float)
        node.declare_parameter('field.coil_feedback_compensation', True)
        self._coil_feedback_compensation = node.get_parameter(
            'field.coil_feedback_compensation').value

        # [angle0..3, coil_current] — matches the old node's warm-start seed.
        self._last_solution = np.array([0.0, 0.0, math.pi, math.pi, 0.0])
        self._field_position = np.array([0.0, 0.0, 0.0])
        self._arm_joint_positions = [0.0] * 6
        self._measured_magnet_angles = None  # None until all 4 present
        self._angles_received_at = None

    def on_param(self, name, value):
        if name == 'field.coil_feedback_compensation':
            self._coil_feedback_compensation = bool(value)
            return True
        if name == 'field.desired_field':
            self._desired_field = np.array(value, dtype=float)
            return True
        return False

    def on_activate(self):
        pass

    def on_deactivate(self):
        pass

    def on_field_position(self, p):
        self._field_position = p

    def on_joint_states(self, arm_positions, magnet_angles):
        self._arm_joint_positions = arm_positions
        if all(v is not None and np.isfinite(v) for v in magnet_angles):
            self._measured_magnet_angles = list(magnet_angles)
            self._angles_received_at = time.monotonic()
        else:
            self._angles_received_at = None

    def _compensate_coil(self, solver_current):
        """Add a current-only Jacobian correction around the hybrid output."""
        if not self._coil_feedback_compensation:
            return solver_current, ''
        if (self._angles_received_at is None
                or time.monotonic() - self._angles_received_at > 0.1):
            return solver_current, 'Coil compensation fallback: angle feedback unavailable/stale'
        coil_per_amp = calculate_field_coil(1.0, self._field_position)
        coil_norm_sq = float(coil_per_amp @ coil_per_amp)
        if not np.isfinite(coil_norm_sq) or coil_norm_sq < 1e-18:
            return solver_current, 'Coil compensation fallback: invalid/zero coil field'
        predicted_field = calculate_total_field(
            self._measured_magnet_angles, solver_current, self._field_position)
        field_error = self._desired_field - predicted_field
        # The coil model is linear in I, so its field per ampere is exactly
        # J_I = dB/dI. Hold measured angles fixed and solve only delta_I.
        delta_current = float(coil_per_amp @ field_error / coil_norm_sq)
        current = solver_current + delta_current
        if not np.isfinite(current):
            return solver_current, 'Coil compensation fallback: nonfinite field'
        # Match the shared solver's current bounds; do not change driver limits.
        limited = float(np.clip(current, -10.0, 10.0))
        status = 'Coil compensation: current limited' if limited != current else 'Coil compensation active'
        return limited, status

    def tick(self):
        # Seed from actual measured angles so the Jacobian step closes the loop
        # on real position. Fall back to last_solution until first joint_states.
        if self._measured_magnet_angles is not None:
            magnet_angles_curr = np.array(self._measured_magnet_angles, dtype=float)
        else:
            magnet_angles_curr = np.array(self._last_solution[0:4], dtype=float)
        coil_current_curr = float(self._last_solution[4])

        magnet_angles_next, coil_current_next = calculate_next_angle_field(
            magnet_angles_curr, coil_current_curr, self._field_position, self._desired_field
        )
        # Preserve the original planner state. Only the outgoing coil command
        # is recomputed for measured angles; it must not replace the planner seed.
        solution = np.concatenate((magnet_angles_next, [coil_current_next]))
        self._last_solution = solution

        magnet_angles = solution[0:4]
        coil_current, compensation_status = self._compensate_coil(float(solution[4]))

        desired_vec = Vector3()
        desired_vec.x, desired_vec.y, desired_vec.z = (float(v) for v in self._desired_field)
        self._desired_field_vector_pub.publish(desired_vec)

        self._magnetic_inputs_pub.publish(
            joint_commands.build_magnetic_inputs(magnet_angles, coil_current))
        if self.node.hw_mode:
            self._motor_pub.publish(joint_commands.build_hw_position_cmd(
                self.node.get_clock().now().to_msg(), magnet_angles))
        else:
            self._motor_pub.publish(
                joint_commands.build_sim_cmd(self._arm_joint_positions, magnet_angles))

        # Modeled field for the solution just commanded (not necessarily == desired_field).
        achieved_field = calculate_total_field(magnet_angles, coil_current, self._field_position)

        self.node.publish_status(
            mode='field', status_text=compensation_status, sub_state='',
            achieved_field=achieved_field, achieved_force=np.zeros(3), cost=0.0,
            magnet_angles=magnet_angles, coil_current=coil_current,
        )
