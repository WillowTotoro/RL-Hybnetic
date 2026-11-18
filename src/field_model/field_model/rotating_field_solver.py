"""
rotating_field_solver
=====================
Offline phasor solver for continuous rotating-field control.

Physics background
------------------
Each permanent magnet i, spinning at angular velocity dirs[i]*omega with phase
offset phi[i], produces a field at rotation angle theta:

    B_i(theta) = cos(dirs[i]*theta + phi[i]) * Bc[i]
               + sin(dirs[i]*theta + phi[i]) * Bs[i]

where Bc[i] and Bs[i] are 3-vectors (precomputed once per workspace position p_T)
that capture the dipole geometry. The electromagnet coil contributes:

    B_coil(theta) = I0 * cos(theta + phi[4]) * Bu_coil

Cost function (three priorities, all dimensionless via B_mag² normalisation)
-----------------------------------------------------------------------------
Priority 1 — Direction tracking:
    J_dir = w_dir * mean_k( ‖e_perp_k‖² ) / B_mag²
    where e_perp_k is the component of (B_des_k − B_total_k) perpendicular to
    B_des_k.  Captures both in-plane angle error and axial field leakage.

    J_mag = w_mag * mean_k( e_par_k² ) / B_mag²   (soft magnitude term,
    prevents trivial zero-field solutions; w_mag << w_dir by design)

Priority 2 — Within-pair alignment (magnets 1-2 and 3-4):
    J_pair = w_pair * ( mean_k(1 − cos(α₁−α₂)) + mean_k(1 − cos(α₃−α₄)) )
    Uses the circular mean so the penalty is:
      • Same-direction pair  → 0 when φᵢ=φⱼ, grows smoothly with offset
      • Opposite-direction   → constant ≈ 1.0 per pair (mean cos(2θ_k)=0 for
        M divisible by 4), so φ offset is driven purely by field tracking.

Solve strategy — cold search with continuity seed
-------------------------------------------------
Enumerate the 8 mechanically sensible direction combos:
  - all-same (4-0): all CW or all CCW
  - balanced pairs (2-2): any split of 2 CW + 2 CCW
  Asymmetric 1-vs-3 combos are excluded (one magnet fighting three others).
If a previous solution is provided its phi/I0 are added to the starting pool,
giving the cold search a head-start near the previous basin while still
evaluating all combos and all other starts to find the global optimum.
"""
from __future__ import annotations

import math
import itertools
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.optimize import minimize   # retained for __main__ comparison test only

# ── Field model functions — imported from field_models.py (single source of truth) ──

try:
    from field_model.field_models import (
        calculate_field_single_magnet as _magnet_field,
        calculate_field_coil as _coil_field,
        MAGNET_POSITIONS,
    )
except ImportError:
    # Fallback for standalone validation (package not installed)
    _MU0 = 1.25663706212e-6
    _M0  = math.pi * 0.0745**2 * 0.1077 * 1_130_000.0

    MAGNET_POSITIONS = [  # type: ignore[assignment]
        [0.337, 0, 0.105], [0.337, 0, -0.105],
        [-0.337, 0, 0.105], [-0.337, 0, -0.105],
    ]

    def _magnet_field(pos, angle, field_pos):  # type: ignore[misc]
        r = np.asarray(field_pos, float) - np.asarray(pos, float)
        rn = np.linalg.norm(r)
        if rn < 1e-12:
            return np.zeros(3)
        rh = r / rn
        D = (_MU0 / (4 * math.pi * rn**3)) * (3 * np.outer(rh, rh) - np.eye(3))
        return D @ (_M0 * np.array([math.cos(angle), math.sin(-angle), 0.0]))

    def _coil_field(current, field_pos):  # type: ignore[misc]
        R, N = 0.15, 100
        p_C = np.asarray(field_pos, float) + np.array([0.0, 0.0, 0.311])
        Bz = _MU0 * N * R**2 / (2.0 * (R**2 + p_C[2]**2)**1.5)
        return np.array([0.0, 0.0, Bz]) * current


# ── Data types ────────────────────────────────────────────────────────────────

@dataclass
class RotatingSolution:
    phi:      np.ndarray   # (5,) phase offsets [rad]: magnets 0-3, then coil
    I0:       float        # coil oscillation amplitude [A]
    dirs:     np.ndarray   # (4,) int ∈ {+1,-1}: spin direction per magnet
    cost:     float        # sum ||B_des - B_total||² over M steps [mT²·steps]
    p_T:      np.ndarray   # (3,) position at which this was solved [m]
    rot_axis: np.ndarray   # (3,) normalised rotation axis
    e1:       Optional[np.ndarray] = None  # (3,) first basis vector of rotation plane


# ── Basis helpers ─────────────────────────────────────────────────────────────

def _transport_basis(
    e1_prev: np.ndarray,
    axis_prev: np.ndarray,
    axis_new: np.ndarray,
) -> Optional[np.ndarray]:
    """
    Parallel-transport e1_prev from the frame of axis_prev to axis_new via the
    Rodrigues rotation that maps axis_prev → axis_new.

    Returns the transported (unit) e1, or None when degenerate (caller falls back).
    """
    cross = np.cross(axis_prev, axis_new)
    sin_t = float(np.linalg.norm(cross))
    cos_t = float(np.dot(axis_prev, axis_new))
    if sin_t < 1e-9:
        # Nearly (anti-)parallel: e1_prev is already perpendicular to axis_new
        return e1_prev
    k  = cross / sin_t
    e1 = (e1_prev * cos_t
          + np.cross(k, e1_prev) * sin_t
          + k * float(np.dot(k, e1_prev)) * (1.0 - cos_t))
    e1 = e1 - float(np.dot(e1, axis_new)) * axis_new   # re-orthogonalise
    n  = float(np.linalg.norm(e1))
    return e1 / n if n > 1e-9 else None


def _build_basis(
    rot_axis: np.ndarray,
    prev_e1:  Optional[np.ndarray] = None,
    prev_axis: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build orthonormal (e1, e2) spanning the plane perpendicular to rot_axis.
    Uses parallel transport from prev_e1 when available; cold-starts from a
    fixed reference otherwise.
    """
    if prev_e1 is not None and prev_axis is not None:
        e1 = _transport_basis(prev_e1, prev_axis, rot_axis)
        if e1 is not None:
            return e1, np.cross(rot_axis, e1)
    ref = np.array([1.0, 0.0, 0.0])
    e1  = ref - float(np.dot(ref, rot_axis)) * rot_axis
    if float(np.linalg.norm(e1)) < 1e-6:
        ref = np.array([0.0, 1.0, 0.0])
        e1  = ref - float(np.dot(ref, rot_axis)) * rot_axis
    e1 = e1 / float(np.linalg.norm(e1))
    return e1, np.cross(rot_axis, e1)


def _frame_correct_seed(
    phi_prev: np.ndarray,   # (5,) from prev_sol
    e1_prev:  np.ndarray,   # (3,) prev_sol.e1
    e1_new:   np.ndarray,   # (3,) newly built e1 (from _build_basis)
    e2_new:   np.ndarray,   # (3,) = cross(rot_axis, e1_new)
) -> np.ndarray:
    """
    Shift all five phi uniformly by Δ = rotation(e1_prev → e1_new) in the new plane.

    If e1_prev = cos(α)·e1_new + sin(α)·e2_new, the old magnets appear at θ+α
    in the new frame.  Adding Δ = −α to all phi delays them back to θ.
    When rot_axis is unchanged Δ = 0 and the seed is identical to phi_prev.
    """
    pi = math.pi
    c  = float(np.dot(e1_prev, e1_new))
    s  = float(np.dot(e1_prev, e2_new))
    delta = -math.atan2(s, c)
    return ((phi_prev + delta + pi) % (2.0 * pi)) - pi


# ── Residual + analytic Jacobian (module-level for testability) ───────────────

def _residual_jac(
    x:          np.ndarray,    # (6,) [phi(5), I0]
    dirs:       np.ndarray,    # (4,) int ∈ {+1,-1}
    d12:        int,           # int(dirs[0])-int(dirs[1]), precomputed
    d34:        int,
    sw:         float,         # sqrt(w_pair/M)*sqrt(2), precomputed
    thetas:     np.ndarray,    # (M,)
    Bc:         np.ndarray,    # (4, 3) mT
    Bs:         np.ndarray,    # (4, 3) mT
    Bu_coil:    np.ndarray,    # (3,)  mT/A
    B_des:      np.ndarray,    # (M, 3) mT
    B_des_hat:  np.ndarray,    # (M, 3) unit vectors
    w_dir:      float,
    w_mag:      float,
    w_uni:      float,         # weight for magnitude-uniformity rows
    M:          int,
    n_r:        int,           # pre-computed residual vector size
    use_cont:   bool   = False,
    phi_prev:   Optional[np.ndarray] = None,
    I0_prev:    float  = 0.0,
    cont_phi_w: float  = 0.05,
    cont_I0_w:  float  = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute residual r (n_r,) and analytic Jacobian J (n_r, 6) for x = [phi(5), I0].

    Residual layout  (n_r = 7·M + 6·use_cont):
      r[0   :3M]   = sqrt(w_dir) * e_perp.ravel()         — direction (M×3)
      r[3M  :4M]   = sqrt(w_mag) * max(e_par, 0)          — magnitude floor (one-sided)
      r[4M  :5M]   = sw * sin(a12/2)                      — pair 1-2
      r[5M  :6M]   = sw * sin(a34/2)                      — pair 3-4
      r[6M  :7M]   = sqrt(w_uni) * (m_k - m_bar)          — magnitude uniformity
      r[7M  :7M+5] = cont_phi_w * wrap(Δphi)              — phi continuity (if use_cont)
      r[7M+5:7M+6] = cont_I0_w  * ΔI0                     — I0  continuity (if use_cont)
    """
    pi  = math.pi
    phi = x[:5]
    I0  = float(x[5])
    r   = np.empty(n_r)
    J   = np.zeros((n_r, 6))

    # ── Field from magnets ────────────────────────────────────────────────────
    B_total = np.zeros((M, 3))
    dB_dphi = np.zeros((5, M, 3))   # ∂B_total/∂phi[i]
    for i in range(4):
        angles   = dirs[i] * thetas + phi[i]
        cos_a    = np.cos(angles)
        sin_a    = np.sin(angles)
        B_total += cos_a[:, None] * Bc[i] + sin_a[:, None] * Bs[i]
        dB_dphi[i] = -sin_a[:, None] * Bc[i] + cos_a[:, None] * Bs[i]

    ca = np.cos(thetas + phi[4])
    sa = np.sin(thetas + phi[4])
    B_total    += I0 * ca[:, None] * Bu_coil
    dB_dphi[4]  = -I0 * sa[:, None] * Bu_coil
    dB_dI0      = ca[:, None] * Bu_coil   # (M, 3)

    # ── Error decomposition ───────────────────────────────────────────────────
    e      = B_des - B_total                             # (M, 3)
    e_par  = np.sum(e * B_des_hat, axis=1)              # (M,)
    e_perp = e - e_par[:, None] * B_des_hat             # (M, 3)

    swd = math.sqrt(w_dir)
    swm = math.sqrt(w_mag)

    r[:3*M] = swd * e_perp.ravel()
    # One-sided magnitude: only penalise field too weak (e_par > 0 means B_actual < B_des).
    # Field stronger than target is free — solver can overshoot magnitude to improve direction.
    e_par_hinge = np.maximum(e_par, 0.0)
    r[3*M:4*M] = swm * e_par_hinge

    # ── Pair residuals ────────────────────────────────────────────────────────
    a12 = d12 * thetas + (phi[0] - phi[1])
    a34 = d34 * thetas + (phi[2] - phi[3])
    r[4*M:5*M] = sw * np.sin(a12 * 0.5)
    r[5*M:6*M] = sw * np.sin(a34 * 0.5)

    # ── Uniformity residuals: penalise spread of ||B_total_k|| around the loop ─
    swu   = math.sqrt(w_uni)
    m_k   = np.linalg.norm(B_total, axis=1)             # (M,)
    m_bar = m_k.mean()
    r[6*M:7*M] = swu * (m_k - m_bar)

    # ── Jacobian: perp + par rows ─────────────────────────────────────────────
    active = (e_par > 0.0).astype(float)   # subgradient mask for hinge
    for i in range(5):
        de_i      = -dB_dphi[i]                                        # (M, 3)
        de_par_i  = np.sum(de_i * B_des_hat, axis=1)                   # (M,)
        de_perp_i = de_i - de_par_i[:, None] * B_des_hat               # (M, 3)
        J[:3*M,     i] = swd * de_perp_i.ravel()
        J[3*M:4*M,  i] = swm * de_par_i * active

    de_I0      = -dB_dI0
    de_par_I0  = np.sum(de_I0 * B_des_hat, axis=1)
    de_perp_I0 = de_I0 - de_par_I0[:, None] * B_des_hat
    J[:3*M,    5] = swd * de_perp_I0.ravel()
    J[3*M:4*M, 5] = swm * de_par_I0 * active

    # ── Jacobian: pair rows ───────────────────────────────────────────────────
    hsw = 0.5 * sw
    J[4*M:5*M, 0] =  hsw * np.cos(a12 * 0.5)
    J[4*M:5*M, 1] = -hsw * np.cos(a12 * 0.5)
    J[5*M:6*M, 2] =  hsw * np.cos(a34 * 0.5)
    J[5*M:6*M, 3] = -hsw * np.cos(a34 * 0.5)

    # ── Jacobian: uniformity rows ─────────────────────────────────────────────
    # ∂r_uni[k]/∂x_p = swu*(∂m_k/∂x_p − mean_j(∂m_j/∂x_p))
    # ∂m_k/∂x_p      = dot(B_total[k]/m_k[k], ∂B_total[k]/∂x_p)
    B_hat_tot = B_total / np.maximum(m_k[:, None], 1e-30)   # (M, 3) safe unit vecs
    for i in range(5):
        dm_i = np.sum(B_hat_tot * dB_dphi[i], axis=1)       # (M,)
        J[6*M:7*M, i] = swu * (dm_i - dm_i.mean())
    dm_I0 = np.sum(B_hat_tot * dB_dI0, axis=1)              # (M,)
    J[6*M:7*M, 5] = swu * (dm_I0 - dm_I0.mean())

    # ── Continuity residuals + Jacobian ──────────────────────────────────────
    if use_cont:
        for k in range(5):
            dphi = ((phi[k] - phi_prev[k] + pi) % (2 * pi)) - pi   # type: ignore[index]
            r[7*M + k]    = cont_phi_w * dphi
            J[7*M + k, k] = cont_phi_w
        r[7*M + 5]    = cont_I0_w * (I0 - I0_prev)
        J[7*M + 5, 5] = cont_I0_w

    return r, J


# ── LM (Levenberg-Marquardt) inner solver ────────────────────────────────────

def _lm_solve(
    x0:        np.ndarray,       # (6,) initial [phi(5), I0]
    dirs:      np.ndarray,       # (4,) int ∈ {+1,-1}
    thetas:    np.ndarray,       # (M,) discretisation angles
    Bc:        np.ndarray,       # (4, 3) mT phasors
    Bs:        np.ndarray,       # (4, 3) mT phasors
    Bu_coil:   np.ndarray,       # (3,)  mT/A phasor
    B_des:     np.ndarray,       # (M, 3) desired field [mT]
    B_des_hat: np.ndarray,       # (M, 3) unit desired-field vectors
    w_dir:     float,
    w_mag:     float,
    w_pair:    float,
    w_uni:     float,
    I_max:     float,
    M:         int,
    phi_prev:  Optional[np.ndarray] = None,
    I0_prev:   float = 0.0,
    w_cont:    float = 0.0,
    max_iter:  int   = 80,
) -> tuple[np.ndarray, float]:
    """
    Levenberg-Marquardt solve for x = [phi(5), I0].

    Calls _residual_jac at each iteration.  Returns (x_best, cost) where
    cost = ‖r‖² at x_best.

    λ /= 4 on step acceptance, λ *= 10 on rejection.  Bounds enforced by clamping.
    """
    pi  = math.pi
    x   = x0.astype(float).copy()
    lam = 1e-3

    d12  = int(dirs[0]) - int(dirs[1])
    d34  = int(dirs[2]) - int(dirs[3])
    sw   = math.sqrt(w_pair / M) * math.sqrt(2.0)

    use_cont   = phi_prev is not None and w_cont > 0.0
    cont_phi_w = math.sqrt(w_cont) / pi if use_cont else 0.0
    cont_I0_w  = math.sqrt(w_cont) / max(abs(I0_prev), 1.0) if use_cont else 0.0
    n_r = 7 * M + (6 if use_cont else 0)

    def _rj(xv):
        return _residual_jac(
            xv, dirs, d12, d34, sw, thetas, Bc, Bs, Bu_coil,
            B_des, B_des_hat, w_dir, w_mag, w_uni, M, n_r,
            use_cont, phi_prev, I0_prev, cont_phi_w, cont_I0_w,
        )

    best_x, best_cost = x.copy(), float('inf')
    prev_cost = float('inf')
    stall = 0

    for _ in range(max_iter):
        r, J = _rj(x)
        cost  = float(np.dot(r, r))
        if cost < best_cost:
            best_cost, best_x = cost, x.copy()

        JtJ  = J.T @ J
        Jtr  = J.T @ r
        diag = np.maximum(np.diag(JtJ), 1e-12)

        try:
            delta = np.linalg.solve(JtJ + lam * np.diag(diag), -Jtr)
        except np.linalg.LinAlgError:
            lam = min(lam * 10.0, 1e12)
            continue

        x_new        = x + delta
        x_new[:5]    = np.clip(x_new[:5], -pi, pi)
        x_new[5]     = np.clip(x_new[5],  -I_max, I_max)

        r_new, _ = _rj(x_new)
        cost_new  = float(np.dot(r_new, r_new))

        if cost_new < cost:
            x   = x_new
            lam = max(lam / 4.0, 1e-12)
            # Stall on relative function improvement (not step size — avoids
            # breaking early when lambda is large and steps are naturally small)
            rel_impr = (prev_cost - cost_new) / max(prev_cost, 1e-30)
            if rel_impr < 1e-8:
                stall += 1
                if stall >= 3:
                    break
            else:
                stall = 0
            prev_cost = cost_new
        else:
            lam = min(lam * 10.0, 1e12)
            if lam >= 1e12:
                break   # fully damped, gradient is ~zero

    # Final eval at best_x
    r_f, _ = _rj(best_x)
    return best_x, float(np.dot(r_f, r_f))


# ── Batch cost evaluator for vectorised cold search ───────────────────────────

def _batch_eval_cost(
    x_all:     np.ndarray,   # (n_starts, 6)  [phi(5), I0]
    dirs_arr:  np.ndarray,   # (n_combos, 4)  int
    thetas:    np.ndarray,   # (M,)
    Bc:        np.ndarray,   # (4, 3) mT
    Bs:        np.ndarray,   # (4, 3) mT
    Bu_coil:   np.ndarray,   # (3,)  mT/A
    B_des:     np.ndarray,   # (M, 3)
    B_des_hat: np.ndarray,   # (M, 3)
    w_dir:     float,
    w_mag:     float,
    w_pair:    float,
    M:         int,
    w_uni:     float = 0.2,
) -> np.ndarray:
    """
    Evaluate J_dir + J_mag + J_pair + J_uni for every (combo, start) pair.

    Returns cost matrix (n_combos, n_starts) with no Python loops over combos or starts.

    Used by the cold search to identify the 2 most promising direction combos
    before committing any LM optimisation resources.
    """
    phi_mag = x_all[:, :4]          # (S, 4)
    phi4    = x_all[:, 4]           # (S,)
    I0_all  = x_all[:, 5]           # (S,)
    S       = x_all.shape[0]
    C       = dirs_arr.shape[0]

    # angles[c, s, i, k] = dirs_arr[c,i] * thetas[k] + phi_mag[s,i]
    dirs_bc   = dirs_arr[:, np.newaxis, :, np.newaxis].astype(float)  # (C,1,4,1)
    thetas_bc = thetas[np.newaxis, np.newaxis, np.newaxis, :]          # (1,1,1,M)
    phi_bc    = phi_mag[np.newaxis, :, :, np.newaxis]                  # (1,S,4,1)
    angles    = dirs_bc * thetas_bc + phi_bc                            # (C,S,4,M)

    cos_a = np.cos(angles)   # (C,S,4,M)
    sin_a = np.sin(angles)

    # B_total from magnets: einsum over magnet index i
    B_total = (np.einsum('csim,ij->csmj', cos_a, Bc) +
               np.einsum('csim,ij->csmj', sin_a, Bs))   # (C,S,M,3)

    # Coil contribution
    coil_a   = thetas[np.newaxis, :] + phi4[:, np.newaxis]         # (S,M)
    coil_B   = (I0_all[:, np.newaxis, np.newaxis]
                * np.cos(coil_a)[:, :, np.newaxis]
                * Bu_coil[np.newaxis, np.newaxis, :])               # (S,M,3)
    B_total += coil_B[np.newaxis, :, :, :]                          # broadcast over C

    # Error vs desired field
    e      = B_des[np.newaxis, np.newaxis, :, :] - B_total          # (C,S,M,3)
    e_par  = np.sum(e * B_des_hat[np.newaxis, np.newaxis, :, :], axis=3)  # (C,S,M)
    e_perp = e - e_par[:, :, :, np.newaxis] * B_des_hat[np.newaxis, np.newaxis, :, :]

    J_dir = w_dir * np.sum(e_perp ** 2, axis=(2, 3))              # (C,S)  — sum over M and 3 components
    J_mag = w_mag * np.sum(np.maximum(e_par, 0.0) ** 2, axis=2)  # (C,S)  — one-sided: only penalise too-weak

    # Pair terms
    d12  = (dirs_arr[:, 0] - dirs_arr[:, 1]).astype(float)  # (C,)
    d34  = (dirs_arr[:, 2] - dirs_arr[:, 3]).astype(float)
    dp12 = phi_mag[:, 0] - phi_mag[:, 1]                    # (S,)
    dp34 = phi_mag[:, 2] - phi_mag[:, 3]
    a12  = (d12[:, np.newaxis, np.newaxis] * thetas[np.newaxis, np.newaxis, :]
            + dp12[np.newaxis, :, np.newaxis])               # (C,S,M)
    a34  = (d34[:, np.newaxis, np.newaxis] * thetas[np.newaxis, np.newaxis, :]
            + dp34[np.newaxis, :, np.newaxis])
    J_pair = w_pair * (np.mean(1.0 - np.cos(a12), axis=2) +
                       np.mean(1.0 - np.cos(a34), axis=2))  # (C,S)

    # Uniformity: penalise spread of ||B_total_k|| around the loop
    m_vals = np.sqrt(np.sum(B_total ** 2, axis=3))              # (C,S,M)
    m_bar  = m_vals.mean(axis=2, keepdims=True)                  # (C,S,1)
    J_uni  = w_uni * np.sum((m_vals - m_bar) ** 2, axis=2)      # (C,S)

    return J_dir + J_mag + J_pair + J_uni   # (C, S)


# ── Public API ────────────────────────────────────────────────────────────────

def evaluate_field_cost(
    sol: RotatingSolution,
    p_T: np.ndarray,
    rot_axis: np.ndarray,
    B_mag: float,
    M: int = 8,
    w_dir: float = 1.0,
    w_mag: float = 0.05,
) -> float:
    """
    Forward-evaluate how well *sol* tracks a rotating field at new conditions.

    No optimisation is run — this is a single cost-function evaluation using the
    stored phi, I0, and dirs from *sol* applied at the new p_T / rot_axis / B_mag.
    Returns the same mT² cost metric as solve_rotating_sequence (J_dir + J_mag).

    Typical use: trigger a re-solve when the cost exceeds a threshold derived from
    the solver's warm-pass acceptance criterion:
        threshold = w_dir * M * (warm_accept_frac * B_mag_mT)²
    with warm_accept_frac = 0.1 (solver default).
    """
    p_T      = np.asarray(p_T, float)
    rot_axis = np.asarray(rot_axis, float)
    rot_axis = rot_axis / np.linalg.norm(rot_axis)

    # Parallel-transport the stored basis to the new axis (fixes ref-singularity jumps).
    e1, e2 = _build_basis(rot_axis, sol.e1, sol.rot_axis)

    Bc, Bs, Bu_coil = precompute_phasors(p_T)
    Bc          = Bc      * 1e3   # T → mT
    Bs          = Bs      * 1e3
    Bu_coil_mT  = Bu_coil * 1e3
    B_mag_mT    = B_mag   * 1e3

    thetas    = 2.0 * math.pi * np.arange(M) / M
    B_des     = B_mag_mT * (np.outer(np.cos(thetas), e1) + np.outer(np.sin(thetas), e2))
    B_des_hat = B_des / B_mag_mT

    phi, I0, dirs = sol.phi, sol.I0, sol.dirs
    B_total = np.zeros((M, 3))
    for i in range(4):
        angles  = dirs[i] * thetas + phi[i]
        B_total += np.outer(np.cos(angles), Bc[i]) + np.outer(np.sin(angles), Bs[i])
    B_total += I0 * np.outer(np.cos(thetas + phi[4]), Bu_coil_mT)

    e      = B_des - B_total
    e_par  = np.sum(e * B_des_hat, axis=1)
    e_perp = e - e_par[:, None] * B_des_hat
    return w_dir * float(np.sum(e_perp ** 2)) + w_mag * float(np.sum(np.maximum(e_par, 0.0) ** 2))


def evaluate_field_quality(
    sol: RotatingSolution,
    p_T: np.ndarray,
    rot_axis: np.ndarray,
    B_mag: float,
    M: int = 8,
) -> tuple[float, float]:
    """
    Returns (j_dir_norm, j_mag_norm) — B_mag²-normalised field quality metrics.

    j_dir_norm = sum(||e_perp||²) / B_mag_mT²  ≈ M × sin²(α_rms)   — angle metric, B_mag-independent
    j_mag_norm = sum(e_par²)      / B_mag_mT²                        — fractional magnitude error

    Thresholds for comparison:
      dir: M × sin²(thr_deg × π/180)   e.g. 10° → M × 0.030
      mag: M × thr_frac²               e.g. 10% → M × 0.01
    """
    p_T      = np.asarray(p_T, float)
    rot_axis = np.asarray(rot_axis, float)
    rot_axis = rot_axis / np.linalg.norm(rot_axis)

    e1, e2 = _build_basis(rot_axis, sol.e1, sol.rot_axis)

    Bc, Bs, Bu_coil = precompute_phasors(p_T)
    Bc         = Bc      * 1e3
    Bs         = Bs      * 1e3
    Bu_coil_mT = Bu_coil * 1e3
    B_mag_mT   = B_mag   * 1e3

    thetas    = 2.0 * math.pi * np.arange(M) / M
    B_des     = B_mag_mT * (np.outer(np.cos(thetas), e1) + np.outer(np.sin(thetas), e2))
    B_des_hat = B_des / B_mag_mT

    phi, I0, dirs = sol.phi, sol.I0, sol.dirs
    B_total = np.zeros((M, 3))
    for i in range(4):
        angles  = dirs[i] * thetas + phi[i]
        B_total += np.outer(np.cos(angles), Bc[i]) + np.outer(np.sin(angles), Bs[i])
    B_total += I0 * np.outer(np.cos(thetas + phi[4]), Bu_coil_mT)

    e      = B_des - B_total
    e_par  = np.sum(e * B_des_hat, axis=1)
    e_perp = e - e_par[:, None] * B_des_hat
    j_dir_norm = float(np.sum(e_perp ** 2))                      / B_mag_mT ** 2
    j_mag_norm = float(np.sum(np.maximum(e_par, 0.0) ** 2))      / B_mag_mT ** 2
    return j_dir_norm, j_mag_norm


def precompute_phasors(
    p_T: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Precompute the cosine/sine field vectors for all magnets at position p_T.

    Returns
    -------
    Bc      : (4, 3)  field [T] when magnet i points +x  (angle = 0)
    Bs      : (4, 3)  field [T] when magnet i points -y  (angle = π/2)
    Bu_coil : (3,)    field [T] per ampere from the coil
    """
    p_T = np.asarray(p_T, float)
    Bc = np.zeros((4, 3))
    Bs = np.zeros((4, 3))
    for i, r_i in enumerate(MAGNET_POSITIONS):
        Bc[i] = np.asarray(_magnet_field(r_i, 0.0,          p_T), float)
        Bs[i] = np.asarray(_magnet_field(r_i, math.pi / 2,  p_T), float)
    Bu_coil = np.asarray(_coil_field(1.0, p_T), float)
    return Bc, Bs, Bu_coil


def eval_field(
    theta: float, phi: np.ndarray, I0: float, dirs: np.ndarray,
    Bc: np.ndarray, Bs: np.ndarray, Bu_coil: np.ndarray,
) -> np.ndarray:
    """Total field vector [T] at rotation angle theta [rad]."""
    B = np.zeros(3)
    for i in range(4):
        a = dirs[i] * theta + phi[i]
        B += math.cos(a) * Bc[i] + math.sin(a) * Bs[i]
    B += I0 * math.cos(theta + phi[4]) * Bu_coil
    return B


def solve_rotating_sequence(
    p_T:      np.ndarray,
    rot_axis: np.ndarray,
    B_mag:    float,
    *,
    M:              int   = 8,
    n_starts:       int   = 8,
    I_max:          float = 10.0,
    w_dir:          float = 1.0,
    w_mag:          float = 0.05,
    w_pair:         float = 12.0,
    w_uni:          float = 0.2,
    prev_sol:       Optional[RotatingSolution] = None,
    force_cold:     bool  = False,
    dir_switch_thr_deg:  float = 10.0,
    mag_switch_thr_frac: float = 0.10,
    cont_dir_thr_deg:    float = 10.0,
    cont_mag_thr_frac:   float = 0.10,
    phi_switch_thr_deg:  float = 5.0,
    w_cont:         float = 0.0,
    max_iter:       int   = 400,
) -> RotatingSolution:
    """
    Find phi (5,) and I0 for a rotating field of magnitude B_mag around rot_axis at p_T.

    Solve strategy — two tiers
    --------------------------
    CONTINUITY TIER (fast): when prev_sol is supplied and force_cold is False.
      Single LM from the frame-corrected prev_sol seed with prev_sol.dirs.
      If field quality passes cont_dir_thr_deg / cont_mag_thr_frac → return early.
      Otherwise fall through to cold tier.

    COLD TIER (exploratory): all 8 valid direction combos, batch screening,
      top-2 starts per combo, dirs-switch deadband.  Always runs when force_cold
      is True or no prev_sol is available.

    Parameters
    ----------
    p_T      : (3,) workspace position [m]
    rot_axis : (3,) desired rotation axis (normalised internally)
    B_mag    : target field magnitude [T]
    M        : angular discretisation steps per revolution
    n_starts : random restarts per direction combination
    I_max    : coil current amplitude limit [A]
    w_dir    : weight on direction error (⊥ to B_des).  Primary term.
    w_mag    : weight on magnitude error (∥ to B_des).  Keep << w_dir.
    w_pair   : weight on within-pair angular spread (magnets 1-2, 3-4).
               All three field terms are B_mag²-normalised so weights
               are dimensionless and B_mag-independent.
    w_uni    : weight on magnitude-uniformity spread.  Default 0.2.
    prev_sol             : previous solution; used as continuity seed.
    force_cold           : skip continuity tier and always run cold search.
    dir_switch_thr_deg   : cold tier: switch dirs only if normalised dir improvement > sin²(thr°)×M
    mag_switch_thr_frac  : cold tier: switch dirs only if normalised mag improvement > thr²×M
    cont_dir_thr_deg     : continuity tier quality gate: max normalised dir error (degrees)
    cont_mag_thr_frac    : continuity tier quality gate: max normalised mag error (fraction)
    phi_switch_thr_deg   : cold tier phi-basin gate: within same dirs, prefer the prev-phi-seeded
                           result unless an alternative improves j_dir_norm by > sin²(thr°)×M
    w_cont               : accepted but ignored (continuity enforced via seeding + deadband)
    max_iter             : LM iteration budget per restart
    """
    p_T      = np.asarray(p_T, float)
    rot_axis = np.asarray(rot_axis, float)
    rot_axis = rot_axis / np.linalg.norm(rot_axis)

    # Parallel-transport the basis from the previous solution (fixes ref-singularity jumps).
    e1, e2 = _build_basis(
        rot_axis,
        prev_e1=prev_sol.e1   if prev_sol is not None else None,
        prev_axis=prev_sol.rot_axis if prev_sol is not None else None,
    )

    # Scale phasors to mT — matches MATLAB's precomputePhasors convention (1e3 factor
    # in the dipole tensor there).  All cost-function quantities are then in mT, so
    # weights w_dir / w_pair / w_mag are directly comparable to the MATLAB script.
    Bc, Bs, Bu_coil = precompute_phasors(p_T)
    Bc      = Bc      * 1e3   # T → mT
    Bs      = Bs      * 1e3
    Bu_coil = Bu_coil * 1e3

    pi       = np.pi
    B_mag_mT = B_mag * 1e3

    # Structured starting points — cover typical symmetric configurations
    structured: list[np.ndarray] = [
        np.array([0.0,   0.0,    0.0,    0.0,   0.0, I_max / 2]),
        np.array([0.0,   pi/2,   pi,    -pi/2,  0.0, I_max / 2]),
        np.array([pi/4, -pi/4,  3*pi/4, -3*pi/4, 0.0, I_max / 3]),
        np.array([pi/2,  pi/2,   pi/2,   pi/2,  0.0, I_max / 2]),
    ]

    # Precompute desired field circle over M steps in mT (same for all combos)
    thetas    = 2.0 * pi * np.arange(M) / M
    B_des     = B_mag_mT * (np.outer(np.cos(thetas), e1) + np.outer(np.sin(thetas), e2))
    B_des_hat = B_des / B_mag_mT   # (M, 3) unit vectors — each row points along B_des

    def _lm(x0, dirs_local):
        x_best, cost = _lm_solve(
            x0, dirs_local, thetas, Bc, Bs, Bu_coil, B_des, B_des_hat,
            w_dir, w_mag, w_pair, w_uni, I_max, M,
        )
        return RotatingSolution(
            phi=x_best[:5].copy(), I0=float(x_best[5]),
            dirs=dirs_local.copy(), cost=cost,
            p_T=p_T.copy(), rot_axis=rot_axis.copy(), e1=e1.copy())

    rng  = np.random.default_rng()
    best: Optional[RotatingSolution] = None

    # Frame-correct the prev_sol seed once; reused by both tiers.
    phi_seed: Optional[np.ndarray] = None
    if prev_sol is not None:
        phi_seed = _frame_correct_seed(prev_sol.phi, prev_sol.e1, e1, e2)

    # ── Continuity tier (fast, in-basin) ─────────────────────────────────────
    # Single LM from the frame-corrected seed with prev_sol.dirs.
    # Returns early if quality passes; falls through to cold tier otherwise.
    if prev_sol is not None and phi_seed is not None and not force_cold:
        x0_cont = np.concatenate([phi_seed, [prev_sol.I0]])
        cand    = _lm(x0_cont, prev_sol.dirs)

        # Evaluate field quality inline (same math as evaluate_field_quality)
        B_cont = np.zeros((M, 3))
        for _i in range(4):
            _a = cand.dirs[_i] * thetas + cand.phi[_i]
            B_cont += np.cos(_a)[:, None] * Bc[_i] + np.sin(_a)[:, None] * Bs[_i]
        B_cont += cand.I0 * np.cos(thetas + cand.phi[4])[:, None] * Bu_coil
        _e      = B_des - B_cont
        _e_par  = np.sum(_e * B_des_hat, axis=1)
        _e_perp = _e - _e_par[:, None] * B_des_hat
        j_dir_cont = float(np.sum(_e_perp ** 2)) / B_mag_mT ** 2
        j_mag_cont = float(np.sum(np.maximum(_e_par, 0.0) ** 2)) / B_mag_mT ** 2

        dir_thr_cont = M * math.sin(math.radians(cont_dir_thr_deg)) ** 2
        mag_thr_cont = M * cont_mag_thr_frac ** 2

        if j_dir_cont < dir_thr_cont and j_mag_cont < mag_thr_cont:
            return cand   # quality passes → stay in basin, skip cold search

    # ── Cold search over all 8 valid direction combos ─────────────────────────
    # Add prev_sol as an extra starting point so the cold search explores the
    # previous basin — avoids large phase jumps when the optimum is stable.
    if phi_seed is not None:
        structured.append(np.concatenate([phi_seed, [prev_sol.I0]]))

    # ── Cold search over all 8 valid direction combos ─────────────────────────
    # Valid combos: all-same (4-0) and balanced pairs (2-2).
    # Asymmetric 1-vs-3 (|sum| == 2) are excluded.
    valid_combos   = [c for c in itertools.product((-1, 1), repeat=4) if abs(sum(c)) != 2]
    valid_combos_arr = np.array(valid_combos, dtype=int)   # (8, 4)

    # Pool all starting points (same for every combo)
    random_starts = [rng.uniform([-pi]*5 + [-I_max], [pi]*5 + [I_max])
                     for _ in range(n_starts)]
    x_all = np.array(list(structured) + random_starts)

    # Batch-evaluate cost at every (combo, start) pair — no Python loops
    costs_batch = _batch_eval_cost(
        x_all, valid_combos_arr, thetas, Bc, Bs, Bu_coil, B_des, B_des_hat,
        w_dir, w_mag, w_pair, M, w_uni,
    )   # (8, n_starts)

    best_per_combo = costs_batch.min(axis=1)   # (8,)

    # Index of phi_seed in x_all — valid when phi_seed was appended to structured.
    prev_sol_start = len(structured) - 1 if phi_seed is not None else -1

    # Run LM from all 8 combos × top-2 starts each → ≤ 16 LM calls.
    # Trying all combos avoids the batch-screening error of discarding the true
    # best combo because its unoptimised cost happened to be high.
    top_combo_idxs = np.argsort(best_per_combo)   # all 8, sorted by batch cost
    prev_dirs_best:  Optional[RotatingSolution] = None
    prev_basin_sol:  Optional[RotatingSolution] = None   # result seeded from phi_seed

    for ci in top_combo_idxs:
        if not np.isfinite(best_per_combo[ci]):
            continue
        dirs    = valid_combos_arr[ci].copy()
        is_prev = (prev_sol is not None and np.array_equal(dirs, prev_sol.dirs))
        top_starts = list(np.argsort(costs_batch[ci])[:2])
        # For prev dirs, always include phi_seed start regardless of batch rank
        if is_prev and prev_sol_start not in top_starts:
            top_starts.append(prev_sol_start)
        for si in top_starts:
            cand = _lm(x_all[si], dirs)
            if np.isfinite(cand.cost) and (best is None or cand.cost < best.cost):
                best = cand
            if is_prev and np.isfinite(cand.cost):
                if prev_dirs_best is None or cand.cost < prev_dirs_best.cost:
                    prev_dirs_best = cand
                if si == prev_sol_start:
                    prev_basin_sol = cand   # the prev-phi-seeded result

    if best is None:
        raise RuntimeError('Rotating field solver: all restarts failed')

    # Compare actual field metrics (J_dir, J_mag) between global best and the best
    # solution that keeps prev_sol.dirs. Only switch dirs if the new combo is
    # better by more than the threshold on at least one metric; prevents noise-level
    # dirs flips at near-zero cost that trigger unnecessary Mode 1 (full-stop) alignment.
    if prev_dirs_best is not None:
        def _dir_mag(s: RotatingSolution):
            B_tot = np.zeros((M, 3))
            for i in range(4):
                a = s.dirs[i] * thetas + s.phi[i]
                B_tot += np.cos(a)[:, None] * Bc[i] + np.sin(a)[:, None] * Bs[i]
            B_tot += s.I0 * np.cos(thetas + s.phi[4])[:, None] * Bu_coil
            e      = B_des - B_tot
            e_par  = np.sum(e * B_des_hat, axis=1)
            e_perp = e - e_par[:, None] * B_des_hat
            return float(np.sum(e_perp**2)), float(np.sum(np.maximum(e_par, 0.0)**2))

        j_dir_new,  j_mag_new  = _dir_mag(best)
        j_dir_prev, j_mag_prev = _dir_mag(prev_dirs_best)

        # Normalise by B_mag_mT² → B_mag-independent metrics
        dir_improvement_norm = (j_dir_prev - j_dir_new) / B_mag_mT ** 2
        mag_improvement_norm = (j_mag_prev - j_mag_new) / B_mag_mT ** 2

        dir_thr_norm = M * math.sin(math.radians(dir_switch_thr_deg)) ** 2
        mag_thr_norm = M * mag_switch_thr_frac ** 2

        # Keep prev dirs unless the improvement is physically significant in at least one metric.
        # At near-zero cost: (1e-29 - 8e-30) / B_mag_mT² ≈ 0 << dir_thr_norm → always keep.
        if dir_improvement_norm < dir_thr_norm and mag_improvement_norm < mag_thr_norm:
            # ── Phi-basin gate: within same dirs, prefer the prev-phi-seeded basin ──
            # Unless an alternative same-dirs basin is significantly better in direction quality.
            if (prev_basin_sol is not None
                    and prev_basin_sol is not prev_dirs_best):
                j_dir_basin, _ = _dir_mag(prev_basin_sol)
                j_dir_alt,   _ = _dir_mag(prev_dirs_best)
                phi_improvement_norm = (j_dir_basin - j_dir_alt) / B_mag_mT ** 2
                phi_thr_norm = M * math.sin(math.radians(phi_switch_thr_deg)) ** 2
                if phi_improvement_norm < phi_thr_norm:
                    return prev_basin_sol   # stay in the previous phi basin
            return prev_dirs_best

    return best


# ── Standalone validation ─────────────────────────────────────────────────────
if __name__ == '__main__':
    p_T      = np.array([0.0, 0.135, 0.18])
    rot_axis = np.array([0.0, 0.0, 1.0])
    B_mag    = 10e-3   # 5 mT

    print(f'p_T={p_T}  rot_axis={rot_axis}  B_mag={B_mag*1e3:.1f} mT')
    print('Solving (M=8, n_starts=4) ...')
    sol = solve_rotating_sequence(p_T, rot_axis, B_mag, M=8, n_starts=4)

    print(f'  dirs : {sol.dirs}')
    print(f'  phi  : {np.degrees(sol.phi).round(1)} deg')
    print(f'  I0   : {sol.I0:.3f} A')
    print(f'  cost : {sol.cost:.4e}')

    Bc, Bs, Bu = precompute_phasors(p_T)
    axis_n = rot_axis / np.linalg.norm(rot_axis)
    e1_sol, e2_sol = _build_basis(axis_n, sol.e1, sol.rot_axis)

    M_val = 64
    field_errs, axis_comps = [], []
    for th in 2.0 * np.pi * np.arange(M_val) / M_val:
        B     = eval_field(th, sol.phi, sol.I0, sol.dirs, Bc, Bs, Bu)
        B_des = B_mag * (np.cos(th) * e1_sol + np.sin(th) * e2_sol)
        field_errs.append(np.linalg.norm(B - B_des))
        axis_comps.append(abs(np.dot(B, axis_n)))

    print(f'  Mean field error : {np.mean(field_errs)*1e3:.3f} mT')
    print(f'  Axis component   : {np.mean(axis_comps)*1e6:.1f} μT  (want ≈ 0)')

    # ── Test 1: Basis continuity through ±[1,0,0] singularity ────────────────
    print('\n── Test 1: Basis continuity through ±[1,0,0] singularity ──')
    N_STEPS = 200
    # Rotate [0,0,1] around [0,1,0] by angle 0→π, sweeping through [1,0,0]
    angles_sweep = np.linspace(0.0, math.pi, N_STEPS)
    axes_sweep   = np.column_stack([np.sin(angles_sweep),
                                    np.zeros(N_STEPS),
                                    np.cos(angles_sweep)])  # (N, 3)

    # With parallel transport
    prev_e1_t, prev_ax_t = None, None
    e1s_transport = []
    for ax in axes_sweep:
        e1_t, _ = _build_basis(ax, prev_e1_t, prev_ax_t)
        e1s_transport.append(e1_t)
        prev_e1_t, prev_ax_t = e1_t, ax

    # Without transport (old fixed-ref approach)
    e1s_ref = [_build_basis(ax)[0] for ax in axes_sweep]

    def _max_jump_deg(e1_list):
        jumps = []
        for i in range(1, len(e1_list)):
            c = float(np.clip(np.dot(e1_list[i], e1_list[i - 1]), -1.0, 1.0))
            jumps.append(math.degrees(math.acos(c)))
        return max(jumps)

    jump_transport = _max_jump_deg(e1s_transport)
    jump_ref       = _max_jump_deg(e1s_ref)
    print(f'  Max e1 jump  with transport : {jump_transport:.3f}°  (want < 5°)')
    print(f'  Max e1 jump  ref-based      : {jump_ref:.3f}°  (may be large near singularity)')
    assert jump_transport < 5.0, f'Basis jump too large: {jump_transport:.3f}°'
    print('  PASS')

    # ── Test 2: LM convergence quality (polish check) ────────────────────────
    # Run the full solver (all combos × random restarts, using LM) then verify
    # that a subsequent L-BFGS-B polish from the LM solution improves the cost
    # by no more than 5%.  This confirms LM has converged tightly, not just
    # reached a saddle point or rough local minimum.
    print('\n── Test 2: LM convergence quality vs L-BFGS-B polish ──')
    test_cases = [
        (np.array([0.0,  0.135, 0.18]),  np.array([0.0, 0.0, 1.0]), 5e-3),
        (np.array([0.05, 0.10,  0.15]),  np.array([0.0, 1.0, 0.0]), 8e-3),
        (np.array([0.0,  0.12,  0.20]),  np.array([1.0, 0.0, 0.0]), 6e-3),
    ]
    pi = math.pi
    all_passed = True
    for tc_p, tc_ax, tc_B in test_cases:
        tc_ax = tc_ax / np.linalg.norm(tc_ax)
        M_tc   = 8
        I_max_tc = 5.0

        t0  = time.perf_counter()
        sol_lm = solve_rotating_sequence(tc_p, tc_ax, tc_B, M=M_tc, n_starts=4)
        t_lm   = time.perf_counter() - t0

        # Polish the LM solution with L-BFGS-B (reference; not used in prod)
        Bc_tc, Bs_tc, Bu_tc = precompute_phasors(tc_p)
        Bc_tc *= 1e3; Bs_tc *= 1e3; Bu_tc *= 1e3
        thetas_tc = 2.0 * pi * np.arange(M_tc) / M_tc
        e1_tc, e2_tc = _build_basis(tc_ax, sol_lm.e1, sol_lm.rot_axis)
        Bmag_mT = tc_B * 1e3
        Bdes_tc  = Bmag_mT * (np.outer(np.cos(thetas_tc), e1_tc) +
                               np.outer(np.sin(thetas_tc), e2_tc))
        Bdes_hat = Bdes_tc / Bmag_mT
        d_lm = sol_lm.dirs

        def _cost_ref(x, dirs_local=d_lm):
            phi, I0 = x[:5], x[5]
            B = np.zeros((M_tc, 3))
            for i in range(4):
                a = dirs_local[i]*thetas_tc + phi[i]
                B += np.outer(np.cos(a), Bc_tc[i]) + np.outer(np.sin(a), Bs_tc[i])
            B += I0 * np.outer(np.cos(thetas_tc + phi[4]), Bu_tc)
            e_    = Bdes_tc - B
            ep_   = np.sum(e_ * Bdes_hat, axis=1)
            eo_   = e_ - ep_[:, None] * Bdes_hat
            a12_  = (dirs_local[0]-dirs_local[1])*thetas_tc + (phi[0]-phi[1])
            a34_  = (dirs_local[2]-dirs_local[3])*thetas_tc + (phi[2]-phi[3])
            return (1.0  * float(np.sum(eo_**2)) + 0.05 * float(np.sum(ep_**2))
                    + 12.0 * (float(np.mean(1-np.cos(a12_))) +
                               float(np.mean(1-np.cos(a34_)))))

        x0_lm = np.concatenate([sol_lm.phi, [sol_lm.I0]])
        t0 = time.perf_counter()
        res = minimize(_cost_ref, x0_lm, method='L-BFGS-B',
                       bounds=[(-pi, pi)]*5 + [(-I_max_tc, I_max_tc)],
                       options={'maxiter': 800, 'ftol': 1e-14})
        t_polish = time.perf_counter() - t0
        cost_polished = float(res.fun)

        improvement = (sol_lm.cost - cost_polished) / max(sol_lm.cost, 1e-12)
        ok = improvement < 0.05   # LBFGS polish improves by < 5%
        all_passed = all_passed and ok
        print(f'  p={tc_p}  B={tc_B*1e3:.0f}mT  axis={tc_ax.round(2)}'
              f'   LM={sol_lm.cost:.3e} ({t_lm*1e3:.0f}ms)'
              f'   polished={cost_polished:.3e} ({t_polish*1e3:.0f}ms)'
              f'   improvement={improvement*100:.2f}%'
              f'   {"PASS" if ok else "FAIL (LM not converged)"}')

    assert all_passed, 'L-BFGS-B polish improved on LM by >5% — LM not fully converged'
    print('  PASS')

    # ── Test 3: cold search timing — vectorised batch vs full loop ───────────
    print('\n── Test 3: cold search timing (vectorised vs full-loop) ──')
    tc_p3  = np.array([0.0, 0.135, 0.18])
    tc_ax3 = np.array([0.0, 0.0,   1.0])
    tc_B3  = 5e-3
    N_REPS = 5

    # Timed vectorised cold search (current code)
    times_vec = []
    for _ in range(N_REPS):
        t0 = time.perf_counter()
        solve_rotating_sequence(tc_p3, tc_ax3, tc_B3, M=8, n_starts=4)
        times_vec.append(time.perf_counter() - t0)

    # Reference: full loop — all 8 combos × all starts × LM (old cold-search style)
    Bc_t, Bs_t, Bu_t = precompute_phasors(tc_p3)
    Bc_t *= 1e3; Bs_t *= 1e3; Bu_t *= 1e3
    thetas_t = 2.0 * math.pi * np.arange(8) / 8
    e1_t, e2_t = _build_basis(tc_ax3)
    Bm_t  = tc_B3 * 1e3
    Bd_t  = Bm_t * (np.outer(np.cos(thetas_t), e1_t) + np.outer(np.sin(thetas_t), e2_t))
    Bdh_t = Bd_t / Bm_t
    vc    = [c for c in itertools.product((-1, 1), repeat=4) if abs(sum(c)) != 2]
    rng_t = np.random.default_rng(42)
    structured_t = [
        np.array([0., 0., 0., 0., 0., 2.5]),
        np.array([0., math.pi/2, math.pi, -math.pi/2, 0., 2.5]),
        np.array([math.pi/4, -math.pi/4, 3*math.pi/4, -3*math.pi/4, 0., 5/3]),
        np.array([math.pi/2, math.pi/2, math.pi/2, math.pi/2, 0., 2.5]),
    ]
    rnd_t = [rng_t.uniform([-math.pi]*5+[-5.], [math.pi]*5+[5.]) for _ in range(4)]
    starts_t = structured_t + rnd_t

    times_loop = []
    for _ in range(N_REPS):
        t0 = time.perf_counter()
        for combo in vc:
            d_t = np.array(combo, dtype=int)
            for x0 in starts_t:
                _lm_solve(x0, d_t, thetas_t, Bc_t, Bs_t, Bu_t, Bd_t, Bdh_t,
                          1.0, 0.05, 12.0, 0.2, 5.0, 8)
        times_loop.append(time.perf_counter() - t0)

    t_vec  = sum(times_vec)  / N_REPS * 1e3
    t_loop = sum(times_loop) / N_REPS * 1e3
    speedup = t_loop / t_vec
    print(f'  Vectorised cold search : {t_vec:.0f} ms/solve')
    print(f'  Full-loop cold search  : {t_loop:.0f} ms/solve')
    print(f'  Speedup                : {speedup:.1f}×')
    assert t_vec <= t_loop, f'Vectorised ({t_vec:.0f}ms) not faster than loop ({t_loop:.0f}ms)'
    print('  PASS')

    # ── Test 4: FD Jacobian check (uniformity + pair rows) ───────────────────
    print('\n── Test 4: Finite-difference Jacobian check ──')
    p_fd   = np.array([0.0, 0.135, 0.18])
    ax_fd  = np.array([0.0, 0.0, 1.0])
    M_fd   = 8
    Bc_fd, Bs_fd, Bu_fd = precompute_phasors(p_fd)
    Bc_fd *= 1e3; Bs_fd *= 1e3; Bu_fd *= 1e3
    thetas_fd = 2.0 * math.pi * np.arange(M_fd) / M_fd
    e1_fd, e2_fd = _build_basis(ax_fd)
    Bmag_fd  = 8e-3 * 1e3
    Bdes_fd  = Bmag_fd * (np.outer(np.cos(thetas_fd), e1_fd) +
                          np.outer(np.sin(thetas_fd), e2_fd))
    Bdesh_fd = Bdes_fd / Bmag_fd
    dirs_fd  = np.array([1, -1, 1, -1])
    d12_fd   = int(dirs_fd[0]) - int(dirs_fd[1])
    d34_fd   = int(dirs_fd[2]) - int(dirs_fd[3])
    w_pair4  = 12.0
    sw_fd    = math.sqrt(w_pair4 / M_fd) * math.sqrt(2.0)
    n_r_fd   = 7 * M_fd   # no continuity

    rng4 = np.random.default_rng(7)
    all4 = True
    eps  = 1e-5
    for trial in range(3):
        # Small phi/I0 so perturbations stay well inside bounds
        x_fd = rng4.uniform([-1.0]*5 + [-2.0], [1.0]*5 + [2.0])
        r0, J = _residual_jac(
            x_fd, dirs_fd, d12_fd, d34_fd, sw_fd, thetas_fd,
            Bc_fd, Bs_fd, Bu_fd, Bdes_fd, Bdesh_fd,
            1.0, 0.05, 0.2, M_fd, n_r_fd,
        )
        J_fd = np.zeros_like(J)
        for p in range(6):
            xp = x_fd.copy(); xp[p] += eps
            xm = x_fd.copy(); xm[p] -= eps
            rp, _ = _residual_jac(
                xp, dirs_fd, d12_fd, d34_fd, sw_fd, thetas_fd,
                Bc_fd, Bs_fd, Bu_fd, Bdes_fd, Bdesh_fd,
                1.0, 0.05, 0.2, M_fd, n_r_fd,
            )
            rm, _ = _residual_jac(
                xm, dirs_fd, d12_fd, d34_fd, sw_fd, thetas_fd,
                Bc_fd, Bs_fd, Bu_fd, Bdes_fd, Bdesh_fd,
                1.0, 0.05, 0.2, M_fd, n_r_fd,
            )
            J_fd[:, p] = (rp - rm) / (2.0 * eps)

        rel = np.abs(J - J_fd) / (np.abs(J_fd) + 1e-8)
        e_dir  = float(rel[:3*M_fd].max())
        # Hinge rows (3M:4M) may have FD artefacts near e_par=0 — report only
        e_mag  = float(rel[3*M_fd:4*M_fd].max())
        e_pair = float(rel[4*M_fd:6*M_fd].max())
        e_uni  = float(rel[6*M_fd:7*M_fd].max())
        ok4 = e_dir < 1e-4 and e_pair < 1e-4 and e_uni < 1e-4
        all4 = all4 and ok4
        print(f'  trial {trial+1}: dir={e_dir:.2e}  mag={e_mag:.2e}  '
              f'pair={e_pair:.2e}  uni={e_uni:.2e}  {"PASS" if ok4 else "FAIL"}')

    assert all4, 'FD Jacobian check failed (dir/pair/uni block)'
    print('  PASS')

    # ── Test 5: Magnitude uniformity ─────────────────────────────────────────
    print('\n── Test 5: Magnitude uniformity ──')
    p5   = np.array([0.0, 0.08, 0.25])
    ax5  = np.array([1.0, 0.0,  0.0])
    B5   = 8e-3
    M5   = 16
    sol5_no  = solve_rotating_sequence(p5, ax5, B5, M=M5, n_starts=4, w_uni=0.0)
    sol5_uni = solve_rotating_sequence(p5, ax5, B5, M=M5, n_starts=4, w_uni=0.2)

    def _mag_spread(sol, p, ax, B, M):
        Bc5, Bs5, Bu5 = precompute_phasors(p)
        Bc5 *= 1e3; Bs5 *= 1e3; Bu5 *= 1e3
        th5   = 2.0 * math.pi * np.arange(M) / M
        Bt5   = np.zeros((M, 3))
        for i in range(4):
            a = sol.dirs[i] * th5 + sol.phi[i]
            Bt5 += np.cos(a)[:, None] * Bc5[i] + np.sin(a)[:, None] * Bs5[i]
        Bt5  += sol.I0 * np.cos(th5 + sol.phi[4])[:, None] * Bu5
        mk = np.linalg.norm(Bt5, axis=1)
        spread = (mk.max() - mk.min()) / (mk.mean() + 1e-30)
        e1_, e2_ = _build_basis(ax / np.linalg.norm(ax), sol.e1, sol.rot_axis)
        Bm5  = B * 1e3
        Bd5  = Bm5 * (np.outer(np.cos(th5), e1_) + np.outer(np.sin(th5), e2_))
        Bdh5 = Bd5 / Bm5
        e5   = Bd5 - Bt5
        ep5  = np.sum(e5 * Bdh5, axis=1)
        eo5  = e5 - ep5[:, None] * Bdh5
        jdir = float(np.sum(eo5 ** 2)) / Bm5 ** 2
        return spread, jdir

    sp_no,  jd_no  = _mag_spread(sol5_no,  p5, ax5, B5, M5)
    sp_uni, jd_uni = _mag_spread(sol5_uni, p5, ax5, B5, M5)
    print(f'  w_uni=0.0 : spread={sp_no:.3f}   j_dir_norm={jd_no:.4f}')
    print(f'  w_uni=0.2 : spread={sp_uni:.3f}   j_dir_norm={jd_uni:.4f}')
    assert sp_uni < sp_no, f'Uniformity did not improve spread ({sp_uni:.3f} >= {sp_no:.3f})'
    print('  PASS  (magnitude spread reduced by uniformity weight)')

    # ── Test 6: Frame-corrected seed delta-preservation ──────────────────────
    print('\n── Test 6: Frame-corrected seed delta-preservation ──')
    phi6    = np.array([0.3, -0.5, 1.2, -0.8, 0.1])
    e1_old6 = np.array([1.0, 0.0, 0.0])
    ax6_new = np.array([0.0, 0.5, math.sqrt(0.75)])
    ax6_new /= np.linalg.norm(ax6_new)
    e1_new6, e2_new6 = _build_basis(ax6_new, e1_old6, np.array([0.0, 0.0, 1.0]))
    phi_seed6 = _frame_correct_seed(phi6, e1_old6, e1_new6, e2_new6)

    def _wp(x):
        pi6 = math.pi
        return ((x + pi6) % (2.0 * pi6)) - pi6

    for i6 in range(5):
        for j6 in range(i6 + 1, 5):
            d_orig = phi6[i6] - phi6[j6]
            d_seed = phi_seed6[i6] - phi_seed6[j6]
            assert abs(_wp(d_seed - d_orig)) < 1e-6, \
                f'Pair ({i6},{j6}): delta changed by {_wp(d_seed - d_orig):.2e}'
    print(f'  phi_prev : {np.degrees(phi6).round(2)} deg')
    print(f'  phi_seed : {np.degrees(phi_seed6).round(2)} deg')
    print('  PASS  (uniform Δ confirmed for all 10 pairs)')

    # ── Test 7: Continuity tier stays in basin ───────────────────────────────
    print('\n── Test 7: Continuity tier stays in basin ──')
    p7_base  = np.array([0.0, 0.135, 0.18])
    ax7_base = np.array([0.0, 0.0, 1.0])
    B7       = 8e-3
    sol7_base = solve_rotating_sequence(p7_base, ax7_base, B7, M=8, n_starts=4)

    # Small perturbation (position + axis tilt)
    p7_pert  = p7_base + np.array([0.01, 0.005, 0.0])
    ax7_pert = np.array([0.05, 0.0, 1.0])
    ax7_pert /= np.linalg.norm(ax7_pert)

    sol7_cont = solve_rotating_sequence(
        p7_pert, ax7_pert, B7, M=8,
        prev_sol=sol7_base, force_cold=False,
    )

    # Build new basis and frame-correct the baseline phi for comparison
    e1_7pert, e2_7pert = _build_basis(ax7_pert, sol7_base.e1, sol7_base.rot_axis)
    phi_corr7 = _frame_correct_seed(sol7_base.phi, sol7_base.e1, e1_7pert, e2_7pert)

    max_dev7 = max(
        abs(_wp(float(sol7_cont.phi[i]) - float(phi_corr7[i])))
        for i in range(5)
    )
    j7_dir, j7_mag = evaluate_field_quality(sol7_cont, p7_pert, ax7_pert, B7, M=8)
    dir_thr7 = 8 * math.sin(math.radians(10.0)) ** 2
    mag_thr7 = 8 * 0.10 ** 2

    assert max_dev7 < 0.5, f'Basin jump: max φ deviation={max_dev7:.3f} rad'
    assert j7_dir < dir_thr7, f'j_dir={j7_dir:.4f} > thr={dir_thr7:.4f}'
    assert j7_mag < mag_thr7, f'j_mag={j7_mag:.4f} > thr={mag_thr7:.4f}'
    print(f'  max φ deviation = {max_dev7:.4f} rad  (want < 0.5)')
    print(f'  j_dir_norm = {j7_dir:.4f}  (thr {dir_thr7:.4f})')
    print(f'  j_mag_norm = {j7_mag:.4f}  (thr {mag_thr7:.4f})')
    print('  PASS')
