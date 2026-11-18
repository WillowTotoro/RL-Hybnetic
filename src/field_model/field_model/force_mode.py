"""Force control mode: desired force direction at a target position -> magnet
angles + coil current, via an explicit solve-trigger service (human-in-the-loop
confirm before the expensive multi-start global optimization runs).

Ported from the old force_control_node.py.
"""
import numpy as np
from std_srvs.srv import Trigger
from geometry_msgs.msg import Vector3

from field_model.force_control_solver import MOMENT_MAG, solve_force_direction
from field_model import joint_commands


class ForceModeController:
    def __init__(self, node, magnetic_inputs_pub, motor_pub,
                 achieved_force_pub, desired_direction_pub):
        self.node = node
        self._magnetic_inputs_pub = magnetic_inputs_pub
        self._motor_pub = motor_pub
        self._achieved_force_pub = achieved_force_pub
        self._desired_direction_pub = desired_direction_pub

        node.declare_parameter('force.target_source', 'manual')
        node.declare_parameter('force.target_position', [0.0, 0.0, 0.05])
        node.declare_parameter('force.desired_direction', [0.0, 0.0, 1.0])
        node.declare_parameter('force.I_max', 10.0)
        node.declare_parameter('force.n_starts', 10)
        node.declare_parameter('force.w_par', 5.0)
        node.declare_parameter('force.w_perp', 5.0)
        node.declare_parameter('force.w_sign', 100.0)
        node.declare_parameter('force.w_field_dir', 5.0)
        node.declare_parameter('force.w_field_sign', 20.0)
        node.declare_parameter('force.w_field_mag', 5.0)
        node.declare_parameter('force.B_min_field', 0.005)
        node.declare_parameter('force.solve_continuously', False)
        node.declare_parameter('force.solve_rate', 5.0)

        self._target_source = node.get_parameter('force.target_source').value
        self._p_T_manual = np.array(node.get_parameter('force.target_position').value, dtype=float)
        d = np.array(node.get_parameter('force.desired_direction').value, dtype=float)
        self._d_hat = d / max(np.linalg.norm(d), 1e-9)
        self._I_max = node.get_parameter('force.I_max').value
        self._n_starts = node.get_parameter('force.n_starts').value
        self._w_par = node.get_parameter('force.w_par').value
        self._w_perp = node.get_parameter('force.w_perp').value
        self._w_sign = node.get_parameter('force.w_sign').value
        self._w_field_dir = node.get_parameter('force.w_field_dir').value
        self._w_field_sign = node.get_parameter('force.w_field_sign').value
        self._w_field_mag = node.get_parameter('force.w_field_mag').value
        self._B_min_field = node.get_parameter('force.B_min_field').value
        self._solve_continuously = node.get_parameter('force.solve_continuously').value
        self._solve_rate = node.get_parameter('force.solve_rate').value

        self._p_T_tracked = np.zeros(3)
        self._arm_joint_positions = [0.0] * 6
        self._sol = None  # last ForceSolution, or None until the first solve
        self._last_status_text = ''
        self._last_auto_solve = None

        # Absolute name so it resolves under the node's launch-time name regardless
        # of namespace, matching the old node's /force_control/solve pattern.
        node.create_service(Trigger, f"/{node.get_name()}/force_solve", self._handle_solve)

    def on_param(self, name, value):
        if name == 'force.target_source':
            self._target_source = value
        elif name == 'force.target_position':
            self._p_T_manual = np.array(value, dtype=float)
        elif name == 'force.desired_direction':
            d = np.array(value, dtype=float)
            self._d_hat = d / max(np.linalg.norm(d), 1e-9)
        elif name == 'force.I_max':
            self._I_max = value
        elif name == 'force.n_starts':
            self._n_starts = value
        elif name == 'force.w_par':
            self._w_par = value
        elif name == 'force.w_perp':
            self._w_perp = value
        elif name == 'force.w_sign':
            self._w_sign = value
        elif name == 'force.w_field_dir':
            self._w_field_dir = value
        elif name == 'force.w_field_sign':
            self._w_field_sign = value
        elif name == 'force.w_field_mag':
            self._w_field_mag = value
        elif name == 'force.B_min_field':
            self._B_min_field = value
        elif name == 'force.solve_continuously':
            self._solve_continuously = value
        elif name == 'force.solve_rate':
            self._solve_rate = value
        else:
            return False
        return True

    def on_activate(self):
        pass

    def on_deactivate(self):
        pass

    def on_field_position(self, p):
        self._p_T_tracked = p

    def on_joint_states(self, arm_positions, magnet_angles):
        self._arm_joint_positions = arm_positions

    def _run_solve(self) -> tuple:
        """Run the solver and update self._sol/_last_status_text. Returns (success, message)."""
        p_T = self._p_T_manual if self._target_source == 'manual' else self._p_T_tracked
        prev_x = self._sol.x if self._sol is not None else None
        try:
            self._sol = solve_force_direction(
                p_T, self._d_hat, MOMENT_MAG,
                n_starts=self._n_starts, I_max=self._I_max, prev_x=prev_x,
                w_par=self._w_par, w_perp=self._w_perp, w_sign=self._w_sign,
                w_field_dir=self._w_field_dir, w_field_sign=self._w_field_sign,
                w_field_mag=self._w_field_mag, B_min_field=self._B_min_field,
            )
        except Exception as exc:
            self._last_status_text = f"solve failed: {exc}"
            return False, self._last_status_text

        self._last_status_text = (
            f"F_par={self._sol.F_par:+.4f}N  |F_perp|={self._sol.F_perp_norm:.4f}N  "
            f"cost={self._sol.cost:.3e}"
        )
        return True, self._last_status_text

    def _handle_solve(self, request, response):
        ok, msg = self._run_solve()
        if ok and self.node.mode == 'force':
            self.tick()  # apply immediately, don't wait for the next tick
        response.success = ok
        response.message = msg
        return response

    def _auto_solve_due(self) -> bool:
        now = self.node.get_clock().now()
        period = 1.0 / self._solve_rate
        if self._last_auto_solve is None or (now - self._last_auto_solve).nanoseconds * 1e-9 >= period:
            self._last_auto_solve = now
            return True
        return False

    def tick(self):
        if self._solve_continuously and self._target_source == 'tracked' and self._auto_solve_due():
            self._run_solve()

        if self._sol is None:
            return

        magnet_angles = [float(a) for a in self._sol.magnet_angles]
        coil_current = float(self._sol.coil_current)

        self._magnetic_inputs_pub.publish(
            joint_commands.build_magnetic_inputs(magnet_angles, coil_current))
        if self.node.hw_mode:
            self._motor_pub.publish(joint_commands.build_hw_position_cmd(
                self.node.get_clock().now().to_msg(), magnet_angles))
        else:
            self._motor_pub.publish(
                joint_commands.build_sim_cmd(self._arm_joint_positions, magnet_angles))

        force = np.array(self._sol.force, dtype=float)
        force_msg = Vector3()
        force_msg.x, force_msg.y, force_msg.z = (float(v) for v in force)
        self._achieved_force_pub.publish(force_msg)

        dir_msg = Vector3()
        dir_msg.x, dir_msg.y, dir_msg.z = (float(v) for v in self._sol.d_hat)
        self._desired_direction_pub.publish(dir_msg)

        self.node.publish_status(
            mode='force', status_text=self._last_status_text, sub_state='',
            achieved_field=np.zeros(3), achieved_force=force, cost=float(self._sol.cost),
            magnet_angles=magnet_angles, coil_current=coil_current,
        )
