#!/usr/bin/env python3
"""
force_control_solver.py
========================
Solves for coil current + 4 magnet angles that MAXIMIZE the force magnitude
projected onto a desired direction d_hat at a target position p_T, assuming
the manipulated device's dipole moment instantaneously aligns with whatever
local field the candidate solution produces. The field B at p_T is also
pushed to point along d_hat — otherwise B is a free byproduct of the force
solve and can end up pointing anywhere, including opposite d_hat — via two
secondary terms: a dimensionless direction-alignment penalty on the unit
vector B_hat (so it doesn't need scale-matching against force in Newtons),
and a one-sided floor that only penalizes B_par falling below a minimum
threshold (the field just needs to be strong enough to reliably orient the
device; above the floor, force maximization is free to dominate).

Field/gradient/force primitives are reused from field_models.py — this
module only adds the "moment aligns with local field" force model, the
weighted direction-tracking objective, and the bounded multi-start solve.
"""
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import optimize

from field_model.field_models import calculate_total_field, calculate_magnetic_force

# Fixed moment magnitude, matching the convention in inverse_field_mapping.py
# (device_diam=0.01 m, Br=1.42 T) — kept as a module constant, not a runtime
# parameter, so results stay consistent with the rest of the system.
_DEVICE_DIAM = 0.01  # [m]
_VOL = 4.0 / 3.0 * math.pi * (_DEVICE_DIAM / 2.0) ** 3
_MU_0 = 4.0 * math.pi * 1e-7  # [T*m/A]
_BR = 1.42  # [T]
MOMENT_MAG = _VOL * (_BR / _MU_0)  # [A*m^2]

_DEFAULT_MOMENT_DIR = np.array([1.0, 0.0, 0.0])


@dataclass
class ForceSolution:
    x: np.ndarray              # (5,) [coil_current, a1, a2, a3, a4]
    coil_current: float
    magnet_angles: np.ndarray  # (4,)
    cost: float
    force: np.ndarray          # (3,) predicted force [N] at p_T
    field: np.ndarray          # (3,) predicted field B [T] at p_T
    F_par: float                # force component along d_hat [N]
    F_perp_norm: float          # |force - F_par*d_hat| [N]
    p_T: np.ndarray            # (3,)
    d_hat: np.ndarray          # (3,)


def calculate_force_field_aligned(magnet_angles, coil_current, field_pos,
                                   moment_mag: float = MOMENT_MAG,
                                   fallback_moment_dir: np.ndarray = _DEFAULT_MOMENT_DIR) -> np.ndarray:
    """
    Assumes the device's dipole moment instantaneously aligns with the LOCAL
    field this candidate (magnet_angles, coil_current) produces at field_pos.
    Falls back to a fixed nominal moment direction when the local field is
    too weak to define a direction.
    """
    B = calculate_total_field(magnet_angles, coil_current, field_pos)
    B_norm = float(np.linalg.norm(B))
    if B_norm > 1e-6:
        moment = moment_mag * (B / B_norm)
    else:
        moment = moment_mag * fallback_moment_dir
    return calculate_magnetic_force(magnet_angles, coil_current, field_pos, moment)


def objective_force_direction(x, p_T, d_hat, moment_mag: float = MOMENT_MAG,
                               w_par: float = 5.0, w_perp: float = 5.0,
                               w_sign: float = 100.0,
                               w_field_dir: float = 0.0, w_field_sign: float = 0.0,
                               w_field_mag: float = 0.0, B_min_field: float = 0.005) -> float:
    """
    x = [coil_current, angle1, angle2, angle3, angle4].
    J = -w_par*F_par + w_perp*|F_perp|^2 [+ w_sign*F_par^2 if F_par < 0]
        + w_field_dir*|B_perp_dir|^2 [+ w_field_sign*B_par_dir^2 if B_par_dir < 0]
        + w_field_mag*max(0, 1 - B_par/B_min_field)^2

    The field terms keep B at p_T pointing along d_hat and above a minimum
    strength, without competing on Newton-vs-Tesla scale against the force
    terms: direction is judged on the unit vector B_hat (dimensionless,
    bounded in [-1,1]), and magnitude is a one-sided floor at B_min_field
    (Tesla) — the field just needs to clear it, not be maximized, so force
    tracking stays the dominant objective once it does.
    """
    coil_current = x[0]
    magnet_angles = x[1:5]
    F = calculate_force_field_aligned(magnet_angles, coil_current, p_T, moment_mag)
    F_par = float(np.dot(F, d_hat))
    F_perp = F - F_par * d_hat
    J = -w_par * F_par + w_perp * float(np.dot(F_perp, F_perp))
    if F_par < 0.0:
        J += w_sign * F_par ** 2

    B = calculate_total_field(magnet_angles, coil_current, p_T)
    B_norm = float(np.linalg.norm(B))
    if B_norm > 1e-9:
        B_hat = B / B_norm
        B_par_dir = float(np.dot(B_hat, d_hat))
        B_perp_dir = B_hat - B_par_dir * d_hat
        J += w_field_dir * float(np.dot(B_perp_dir, B_perp_dir))
        if B_par_dir < 0.0:
            J += w_field_sign * B_par_dir ** 2

    B_par = float(np.dot(B, d_hat))
    shortfall = max(0.0, 1.0 - B_par / B_min_field)
    J += w_field_mag * shortfall ** 2
    return J


def solve_force_direction(p_T, d_hat, moment_mag: float = MOMENT_MAG,
                           n_starts: int = 5, I_max: float = 10.0,
                           prev_x: Optional[np.ndarray] = None,
                           w_par: float = 10.0, w_perp: float = 5.0, w_sign: float = 100.0,
                           w_field_dir: float = 5.0, w_field_sign: float = 20.0,
                           w_field_mag: float = 5.0, B_min_field: float = 0.005,
                           rng: Optional[np.random.Generator] = None) -> ForceSolution:
    """
    Multi-start SLSQP solve. `prev_x`, if given, is used as an extra warm-start
    seed alongside n_starts fresh random restarts. Coil current is bounded to
    [-I_max, I_max]; angles are left unbounded (matching the rest of the
    codebase's convention) and wrapped to (-pi, pi] afterward.
    """
    p_T = np.asarray(p_T, dtype=float).reshape(3)
    d_hat = np.asarray(d_hat, dtype=float).reshape(3)
    n = float(np.linalg.norm(d_hat))
    if n < 1e-9:
        raise ValueError("desired force direction must be non-zero")
    d_hat = d_hat / n

    if rng is None:
        rng = np.random.default_rng()

    bounds = [(-I_max, I_max), (None, None), (None, None), (None, None), (None, None)]

    starts = []
    if prev_x is not None:
        starts.append(np.asarray(prev_x, dtype=float).copy())
    for _ in range(n_starts):
        I0 = rng.uniform(-I_max, I_max)
        angs = rng.uniform(-math.pi, math.pi, size=4)
        starts.append(np.concatenate(([I0], angs)))

    best = None
    for x0 in starts:
        res = optimize.minimize(
            objective_force_direction, x0,
            args=(p_T, d_hat, moment_mag, w_par, w_perp, w_sign,
                  w_field_dir, w_field_sign, w_field_mag, B_min_field),
            method="SLSQP", bounds=bounds,
            options={"maxiter": 150, "ftol": 1e-10},
        )
        if best is None or res.fun < best.fun:
            best = res

    x_best = best.x.copy()
    x_best[0] = float(np.clip(x_best[0], -I_max, I_max))
    x_best[1:5] = np.arctan2(np.sin(x_best[1:5]), np.cos(x_best[1:5]))

    coil_current = float(x_best[0])
    magnet_angles = x_best[1:5].copy()
    F = calculate_force_field_aligned(magnet_angles, coil_current, p_T, moment_mag)
    F_par = float(np.dot(F, d_hat))
    F_perp = F - F_par * d_hat
    B = calculate_total_field(magnet_angles, coil_current, p_T)

    return ForceSolution(
        x=x_best, coil_current=coil_current, magnet_angles=magnet_angles,
        cost=float(best.fun), force=F, field=B, F_par=F_par,
        F_perp_norm=float(np.linalg.norm(F_perp)), p_T=p_T.copy(), d_hat=d_hat.copy(),
    )
