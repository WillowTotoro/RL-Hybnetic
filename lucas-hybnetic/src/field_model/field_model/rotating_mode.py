"""Rotating field control mode: continuous rotating-field control via a
background solver thread + a 3-state motor-command FSM.

Ported from the old rotating_field_node.py — see git history for that file's
original module docstring with the full control-flow explanation (Mode 1
align / Mode 2 live-align / Mode 3 continuous rotation), unchanged here.
"""
from __future__ import annotations

import math
import threading
from typing import Optional

import numpy as np
import rclpy

from field_model.rotating_field_solver import (
    RotatingSolution, solve_rotating_sequence,
    evaluate_field_cost, evaluate_field_quality,
)
from field_model import joint_commands

_MODE_ALIGN = 1   # full stop + P-drive to phi
_MODE_LIVE = 2    # continuous rotation with asymmetric phase correction
_MODE_ROTATE = 3  # continuous rotation with symmetric phase correction
_SUBSTATE_NAMES = {_MODE_ALIGN: 'align', _MODE_LIVE: 'live', _MODE_ROTATE: 'rotate'}


def _wrap_to_pi(x: float) -> float:
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def _runtime_solution(solution, old_angles=None):
    """Copy a solver result and shift its whole cycle to meet the running motors.

    A cycle shift delta requires dirs[i]*delta for each magnet and delta for
    the coil. Independent offsets change the field rather than its time origin.
    Keep the optimization seed separate from mutable runtime phase offsets.
    """
    phi = solution.phi.copy()
    if old_angles is not None:
        offsets = solution.dirs * (old_angles - phi[:4])
        delta = math.atan2(float(np.sin(offsets).sum()),
                           float(np.cos(offsets).sum()))
        phi[:4] += solution.dirs * delta
        phi[4] += delta
    return RotatingSolution(
        phi=phi, I0=solution.I0, dirs=solution.dirs.copy(),
        cost=solution.cost, p_T=solution.p_T.copy(),
        rot_axis=solution.rot_axis.copy(),
        e1=solution.e1.copy() if solution.e1 is not None else None)


class RotatingModeController:
    def __init__(self, node, magnetic_inputs_pub, motor_pub):
        self.node = node
        self._magnetic_inputs_pub = magnetic_inputs_pub
        self._motor_pub = motor_pub

        node.declare_parameter('rotating.omega', 0.2 * math.pi)
        node.declare_parameter('rotating.k_phase', 2.5)
        node.declare_parameter('rotating.omega_max', 2.1 * math.pi)
        node.declare_parameter('rotating.max_accel', 2.0)
        node.declare_parameter('rotating.ctrl_hz', 100.0)
        node.declare_parameter('rotating.align_tol', 0.05)
        node.declare_parameter('rotating.coil_slew_max', 20.0)
        node.declare_parameter('rotating.B_mag', 5e-3)
        node.declare_parameter('rotating.rotation_axis', [0.0, 0.0, 1.0])
        node.declare_parameter('rotating.pos_smooth_alpha', 0.3)
        node.declare_parameter('rotating.resolve_axis_thr', 45.0)
        node.declare_parameter('rotating.M', 16)
        node.declare_parameter('rotating.n_starts', 8)
        node.declare_parameter('rotating.I_max', 10.0)
        node.declare_parameter('rotating.w_dir', 5.0)
        node.declare_parameter('rotating.w_mag', 0.1)
        node.declare_parameter('rotating.w_pair', 0)
        node.declare_parameter('rotating.dir_switch_thr_deg', 10.0)
        node.declare_parameter('rotating.mag_switch_thr_frac', 0.10)
        node.declare_parameter('rotating.resolve_dir_thr_deg', 10.0)
        node.declare_parameter('rotating.resolve_mag_thr_frac', 0.10)

        self._omega = float(node.get_parameter('rotating.omega').value)
        self._k_phase = float(node.get_parameter('rotating.k_phase').value)
        self._omega_max = float(node.get_parameter('rotating.omega_max').value)
        self._max_accel = float(node.get_parameter('rotating.max_accel').value)
        ctrl_hz = float(node.get_parameter('rotating.ctrl_hz').value)
        self.ctrl_hz = ctrl_hz
        self._timer_period = 1.0 / ctrl_hz
        self._align_tol = float(node.get_parameter('rotating.align_tol').value)
        self._coil_slew_max = float(node.get_parameter('rotating.coil_slew_max').value)
        self._B_mag = float(node.get_parameter('rotating.B_mag').value)
        axis = np.array(list(node.get_parameter('rotating.rotation_axis').value), float)
        self._rot_axis = axis / np.linalg.norm(axis)
        self._pos_smooth_alpha = float(node.get_parameter('rotating.pos_smooth_alpha').value)
        self._resolve_axis_thr = float(node.get_parameter('rotating.resolve_axis_thr').value)
        self._M = int(node.get_parameter('rotating.M').value)
        self._n_starts = int(node.get_parameter('rotating.n_starts').value)
        self._I_max = float(node.get_parameter('rotating.I_max').value)
        self._w_dir = float(node.get_parameter('rotating.w_dir').value)
        self._w_mag = float(node.get_parameter('rotating.w_mag').value)
        self._w_pair = float(node.get_parameter('rotating.w_pair').value)
        self._dir_switch_thr_deg = float(node.get_parameter('rotating.dir_switch_thr_deg').value)
        self._mag_switch_thr_frac = float(node.get_parameter('rotating.mag_switch_thr_frac').value)
        self._resolve_dir_thr_deg = float(node.get_parameter('rotating.resolve_dir_thr_deg').value)
        self._resolve_mag_thr_frac = float(node.get_parameter('rotating.resolve_mag_thr_frac').value)

        self._lock = threading.Lock()
        self._activation_id = 0
        self._sol: Optional[RotatingSolution] = None
        self._opt_sol: Optional[RotatingSolution] = None
        self._base_cost: float = math.inf
        self._last_solved_axis = self._rot_axis.copy()
        self._p_T = np.zeros(3)
        self._actual_angles: list = [None] * 4
        self._arm_joint_positions: list = [0.0] * 6
        self._cmd_velocities = [0.0] * 4
        self._cmd_coil = 0.0
        self._submode = _MODE_ROTATE
        self._t_rotation_start = 0.0
        self._last_status_text = 'idle'

        self._start_time = node.get_clock().now()

        self._solve_trigger = threading.Event()
        self._solver_running = True
        self._solver_thread = threading.Thread(
            target=self._solver_loop, daemon=True, name='rf_solver')
        self._solver_thread.start()

    # ---- parameter updates (only the subset the original node live-updated;
    # rotating.M/n_starts/I_max/w_dir/w_mag/w_pair/*_thr_* and coil_slew_max/
    # ctrl_hz/omega_max/max_accel were launch-time-only in the original too) ----
    def on_param(self, name, value):
        if name == 'rotating.omega':
            self.on_omega(float(value))
        elif name == 'rotating.k_phase':
            self._k_phase = float(value)
        elif name == 'rotating.align_tol':
            self._align_tol = float(value)
        elif name == 'rotating.B_mag':
            with self._lock:
                self._B_mag = float(value)
            self._solve_trigger.set()
        elif name == 'rotating.rotation_axis':
            axis = np.array(list(value), float)
            axis /= np.linalg.norm(axis)
            with self._lock:
                self._rot_axis = axis
            self._solve_trigger.set()
        elif name == 'rotating.pos_smooth_alpha':
            self._pos_smooth_alpha = float(value)
        elif name == 'rotating.resolve_axis_thr':
            self._resolve_axis_thr = float(value)
        else:
            return False
        return True

    def on_activate(self):
        with self._lock:
            self._activation_id += 1
            self._sol = None
            self._opt_sol = None
            self._submode = _MODE_ROTATE
        self._last_status_text = 'solving...'
        self._solve_trigger.set()

    def on_deactivate(self):
        with self._lock:
            self._activation_id += 1
            self._sol = None
            self._opt_sol = None
            self._submode = _MODE_ROTATE
        self._last_status_text = 'idle'

    def on_joint_states(self, arm_positions, magnet_angles):
        with self._lock:
            self._arm_joint_positions = list(arm_positions)
            for i, v in enumerate(magnet_angles):
                if v is not None:
                    self._actual_angles[i] = v

    def on_field_position(self, new_p_T):
        with self._lock:
            alpha = self._pos_smooth_alpha
            self._p_T = alpha * new_p_T + (1.0 - alpha) * self._p_T
            p_T = self._p_T.copy()
            opt_sol = self._opt_sol
            rot_axis = self._rot_axis.copy()
            B_mag = self._B_mag
            submode = self._submode

        if self.node.mode != 'rotating':
            return
        if opt_sol is None:
            self._solve_trigger.set()
            return
        # Don't re-solve on position drift during full alignment.
        if submode == _MODE_ALIGN:
            return
        j_dir_norm, j_mag_norm = evaluate_field_quality(opt_sol, p_T, rot_axis, B_mag, self._M)
        dir_thr = self._M * math.sin(math.radians(self._resolve_dir_thr_deg)) ** 2
        mag_thr = self._M * self._resolve_mag_thr_frac ** 2
        if j_dir_norm > dir_thr or j_mag_norm > mag_thr:
            self._solve_trigger.set()

    def on_rotation_axis(self, msg_axis):
        n = np.linalg.norm(msg_axis)
        if n < 1e-9:
            return
        axis = msg_axis / n
        with self._lock:
            self._rot_axis = axis
            opt_sol = self._opt_sol
            p_T = self._p_T.copy()
            B_mag = self._B_mag
            last_solved_axis = self._last_solved_axis.copy()
            submode = self._submode

        if self.node.mode != 'rotating':
            return
        if opt_sol is None:
            self._solve_trigger.set()
            return
        change_deg = float(np.degrees(
            np.arccos(np.clip(float(np.dot(axis, last_solved_axis)), -1.0, 1.0))))
        if change_deg > self._resolve_axis_thr:
            self._solve_trigger.set()
            return
        if submode == _MODE_ALIGN:
            return
        j_dir_norm, j_mag_norm = evaluate_field_quality(opt_sol, p_T, axis, B_mag, self._M)
        dir_thr = self._M * math.sin(math.radians(self._resolve_dir_thr_deg)) ** 2
        mag_thr = self._M * self._resolve_mag_thr_frac ** 2
        if j_dir_norm > dir_thr or j_mag_norm > mag_thr:
            self._solve_trigger.set()

    def on_omega(self, new_omega):
        with self._lock:
            old_omega = self._omega
            self._omega = new_omega
            if (self._sol is not None and self._submode != _MODE_ALIGN
                    and abs(new_omega - old_omega) > 1e-4):
                t = (self.node.get_clock().now() - self._start_time).nanoseconds * 1e-9
                dt = t - self._t_rotation_start
                delta = (old_omega - new_omega) * dt
                self._sol.phi[:4] += self._sol.dirs * delta
                self._sol.phi[4] += delta

    def on_B_mag(self, new_val):
        with self._lock:
            changed = abs(new_val - self._B_mag) > abs(self._B_mag) * 0.01
            self._B_mag = new_val
        if self.node.mode == 'rotating' and changed:
            self._solve_trigger.set()

    # ---- solver thread ----
    def _solver_loop(self) -> None:
        while self._solver_running and rclpy.ok():
            if not self._solve_trigger.wait(timeout=1.0):
                continue
            self._solve_trigger.clear()

            if self.node.mode != 'rotating':
                continue

            with self._lock:
                p_T = self._p_T.copy()
                rot_axis = self._rot_axis.copy()
                B_mag = self._B_mag
                prev_sol = self._opt_sol
                activation_id = self._activation_id
                M = self._M
                n_starts = self._n_starts
                I_max = self._I_max
                w_dir = self._w_dir
                w_mag = self._w_mag
                w_pair = self._w_pair
                dir_switch_thr_deg = self._dir_switch_thr_deg
                mag_switch_thr_frac = self._mag_switch_thr_frac

            self.node.get_logger().info(
                f'Solving: p_T={p_T.round(3)}  axis={rot_axis.round(3)}  '
                f'B_mag={B_mag*1e3:.2f} mT')
            self._last_status_text = 'solving...'

            try:
                new_sol = solve_rotating_sequence(
                    p_T, rot_axis, B_mag,
                    M=M, n_starts=n_starts, I_max=I_max,
                    w_dir=w_dir, w_mag=w_mag, w_pair=w_pair,
                    dir_switch_thr_deg=dir_switch_thr_deg,
                    mag_switch_thr_frac=mag_switch_thr_frac,
                    prev_sol=prev_sol,
                )
                opt_sol = new_sol
                base_cost = evaluate_field_cost(opt_sol, p_T, rot_axis, B_mag, M)

                # Read the running phase and install the result in one critical
                # section: omega/alignment may have changed during optimization.
                with self._lock:
                    if (activation_id != self._activation_id
                            or self.node.mode != 'rotating'):
                        continue
                    now_t = (self.node.get_clock().now() - self._start_time).nanoseconds * 1e-9
                    old_sol = self._sol
                    same_dirs = (old_sol is not None
                                 and np.array_equal(opt_sol.dirs, old_sol.dirs))
                    old_angles = None
                    if same_dirs:
                        old_angles = old_sol.phi[:4].copy()
                        if self._submode in (_MODE_LIVE, _MODE_ROTATE):
                            old_angles += old_sol.dirs * self._omega * (now_t - self._t_rotation_start)
                    new_sol = _runtime_solution(opt_sol, old_angles)

                    actual_snap = list(self._actual_angles)
                    max_phase_err = 0.0
                    if all(a is not None for a in actual_snap):
                        max_phase_err = max(
                            abs(_wrap_to_pi(float(new_sol.phi[i]) - float(actual_snap[i])))
                            for i in range(4))

                    # Do not interrupt full alignment with a live update.
                    if not same_dirs or self._submode == _MODE_ALIGN:
                        new_submode = _MODE_ALIGN
                        mode_label = f'aligning (full)  err={math.degrees(max_phase_err):.1f}°'
                    else:
                        new_submode = _MODE_LIVE
                        mode_label = f'aligning (live)  err={math.degrees(max_phase_err):.1f}°'

                    self._sol = new_sol
                    self._opt_sol = opt_sol
                    self._base_cost = base_cost
                    self._submode = new_submode
                    self._t_rotation_start = now_t
                    self._last_solved_axis = rot_axis.copy()

                # Leave requests arriving during optimization pending.

                ax = new_sol.rot_axis
                phi_deg = np.degrees(opt_sol.phi[:4]).round(1).tolist()
                self.node.get_logger().info(
                    f'Solver done: cost={base_cost:.3e}  dirs={new_sol.dirs}  '
                    f'phi={phi_deg}°  submode={new_submode}  '
                    f'max_err={math.degrees(max_phase_err):.1f}°  '
                    f'axis=({ax[0]:+.2f},{ax[1]:+.2f},{ax[2]:+.2f})')
                self._last_status_text = (
                    f'{mode_label}  I0={new_sol.I0:+.2f}A  cost={base_cost:.2e}  '
                    f'dirs={new_sol.dirs.tolist()}  '
                    f'axis=({ax[0]:+.2f},{ax[1]:+.2f},{ax[2]:+.2f})')

            except Exception as exc:
                self.node.get_logger().error(f'Solver failed: {exc}')
                self._last_status_text = f'failed: {exc}'

    # ---- motor command tick (called at rotating.ctrl_hz by the orchestrator) ----
    def tick(self):
        with self._lock:
            sol = self._sol
            if sol is not None:
                phi = sol.phi.copy()
                dirs = sol.dirs.copy()
                I0 = sol.I0
            omega = self._omega
            actual_angles = list(self._actual_angles)
            arm_positions = list(self._arm_joint_positions)
            submode = self._submode
            t_rotation_start = self._t_rotation_start

        t = (self.node.get_clock().now() - self._start_time).nanoseconds * 1e-9
        max_dv = self._max_accel * self._timer_period
        max_di = self._coil_slew_max * self._timer_period

        if sol is None:
            all_zero = True
            for i in range(4):
                step = float(np.clip(-self._cmd_velocities[i], -max_dv, max_dv))
                self._cmd_velocities[i] += step
                if abs(self._cmd_velocities[i]) > 1e-4:
                    all_zero = False
            self._cmd_coil += float(np.clip(-self._cmd_coil, -max_di, max_di))
            if all_zero and abs(self._cmd_coil) < 1e-3:
                return
            if self.node.hw_mode:
                self._motor_pub.publish(joint_commands.build_hw_velocity_cmd(
                    self.node.get_clock().now().to_msg(), self._cmd_velocities))
            self._magnetic_inputs_pub.publish(
                joint_commands.build_magnetic_inputs([0.0] * 4, self._cmd_coil))
            self.node.publish_status(
                mode='rotating', status_text=self._last_status_text,
                sub_state=_SUBSTATE_NAMES[submode],
                achieved_field=np.zeros(3), achieved_force=np.zeros(3), cost=0.0,
                magnet_angles=[0.0] * 4, coil_current=self._cmd_coil,
            )
            return

        desired_angles: list = []
        velocities: list = []

        if submode == _MODE_ALIGN:
            # Mode 1: zero coil, velocity P-drive to phi[i] at max omega.
            I_coil = 0.0
            half_omega = omega
            all_aligned = True
            for i in range(4):
                desired_angles.append(float(phi[i]))
                if actual_angles[i] is not None:
                    err = _wrap_to_pi(float(phi[i]) - float(actual_angles[i]))
                    if abs(err) > self._align_tol:
                        all_aligned = False
                    target_vel = float(np.clip(self._k_phase * err, -half_omega, half_omega))
                else:
                    all_aligned = False
                    target_vel = 0.0
                dv = float(np.clip(target_vel - self._cmd_velocities[i], -max_dv, max_dv))
                self._cmd_velocities[i] += dv
                velocities.append(self._cmd_velocities[i])

            all_stopped = all(abs(v) < 0.1 for v in self._cmd_velocities)
            if all_aligned and all_stopped:
                with self._lock:
                    if self._sol is not sol:
                        return
                    self._submode = _MODE_ROTATE
                    self._t_rotation_start = t
                self._cmd_velocities = [0.0] * 4
                ax = sol.rot_axis
                self._last_status_text = (
                    f'rotating  cost={sol.cost:.2e}  dirs={sol.dirs.tolist()}  '
                    f'axis=({ax[0]:+.2f},{ax[1]:+.2f},{ax[2]:+.2f})')

        elif submode == _MODE_LIVE:
            # Mode 2: rotate at full omega, bounded phase correction.
            dt = t - t_rotation_start
            all_settled = True
            for i in range(4):
                alpha_des = float(dirs[i]) * omega * dt + float(phi[i])
                desired_angles.append(alpha_des)
                if actual_angles[i] is not None:
                    raw_err = _wrap_to_pi(alpha_des - float(actual_angles[i]))
                    phase_err = float(np.clip(raw_err, -math.pi / 2, math.pi / 2))
                    if abs(phase_err) > self._align_tol:
                        all_settled = False
                    correction = float(np.clip(
                        self._k_phase * phase_err, -self._omega_max, self._omega_max))
                    v_slow = float(dirs[i]) * 0.6 * omega
                    v_fast = float(dirs[i]) * 1.6 * omega
                    target_vel = float(np.clip(
                        float(dirs[i]) * omega + correction,
                        min(v_slow, v_fast), max(v_slow, v_fast)))
                else:
                    all_settled = False
                    target_vel = float(dirs[i]) * omega
                dv = float(np.clip(target_vel - self._cmd_velocities[i], -max_dv, max_dv))
                self._cmd_velocities[i] += dv
                velocities.append(self._cmd_velocities[i])

            I_coil = float(np.clip(
                I0 * math.cos(omega * dt + float(phi[4])), -self._I_max, self._I_max))

            if all_settled:
                with self._lock:
                    if self._sol is not sol:
                        return
                    self._sol.phi[:4] += dirs * omega * dt
                    self._sol.phi[4] += omega * dt
                    self._submode = _MODE_ROTATE
                    self._t_rotation_start = t
                ax = sol.rot_axis
                self._last_status_text = (
                    f'rotating  cost={sol.cost:.2e}  dirs={sol.dirs.tolist()}  '
                    f'axis=({ax[0]:+.2f},{ax[1]:+.2f},{ax[2]:+.2f})')

        else:
            # Mode 3: continuous rotation, symmetric phase correction.
            dt = t - t_rotation_start
            for i in range(4):
                alpha_des = float(dirs[i]) * omega * dt + float(phi[i])
                desired_angles.append(alpha_des)
                raw_err = (_wrap_to_pi(alpha_des - float(actual_angles[i]))
                           if actual_angles[i] is not None else 0.0)
                phase_err = float(np.clip(raw_err, -math.pi / 2, math.pi / 2))
                correction = float(np.clip(
                    self._k_phase * phase_err, -self._omega_max, self._omega_max))
                target_vel = float(np.clip(
                    float(dirs[i]) * omega + correction, -self._omega_max, self._omega_max))
                dv = float(np.clip(target_vel - self._cmd_velocities[i], -max_dv, max_dv))
                self._cmd_velocities[i] += dv
                velocities.append(self._cmd_velocities[i])

            I_coil = float(np.clip(
                I0 * math.cos(omega * dt + float(phi[4])), -self._I_max, self._I_max))

        self._cmd_coil += float(np.clip(I_coil - self._cmd_coil, -max_di, max_di))

        if self.node.hw_mode:
            self._motor_pub.publish(joint_commands.build_hw_velocity_cmd(
                self.node.get_clock().now().to_msg(), velocities))
        else:
            self._motor_pub.publish(joint_commands.build_sim_cmd(arm_positions, desired_angles))

        self._magnetic_inputs_pub.publish(
            joint_commands.build_magnetic_inputs(desired_angles, self._cmd_coil))

        self.node.publish_status(
            mode='rotating', status_text=self._last_status_text,
            sub_state=_SUBSTATE_NAMES[self._submode],
            achieved_field=np.zeros(3), achieved_force=np.zeros(3),
            cost=float(sol.cost), magnet_angles=desired_angles, coil_current=self._cmd_coil,
        )

    def shutdown(self):
        self._solver_running = False
        self._solve_trigger.set()
        self._solver_thread.join(timeout=2.0)
