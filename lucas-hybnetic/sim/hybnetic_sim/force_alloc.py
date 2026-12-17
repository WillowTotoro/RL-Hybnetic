"""Force allocation: magnet angles for a requested force and field direction (force-RL ablation).

`controller.allocate()` ties the force to the heading (pull along the field). Here the
force is free: given a wanted in-plane force F* on the tip magnet and a wanted field
direction b*, a Levenberg-Marquardt solve on the forward phasor model finds the 4 magnet
angles phi minimising

    || (B(phi) - |B*| b*) / |B*| ||^2  +  || s_F (F_xz(phi) - F*_xz) ||^2  +  w_s^2 || phi - phi0 ||^2

with F = m G(phi)^T b*: the tip's moment is assumed to lie along the field (a bare magnet
aligns with B within a few ms). Only the plate-plane force components (x, z) are asked
for; the out-of-plane one is taken up by the tube floor.
"""
from __future__ import annotations

import math

import numpy as np

from .controller import _field_terms


def allocate_force(grid, p, field_dir, force_xz, angles0, moment, field=0.015,
                   w_force=1.0, w_smooth=0.02, iters=30, restarts=4):
    """Return (angles, achieved_force_xz) for field `field` along `field_dir` and force `force_xz` (N)."""
    ph, dph = grid.phasors_at(p)
    d = np.asarray(field_dir, float)
    d = d / np.linalg.norm(d)
    f_des = np.asarray(force_xz, float)
    best = _lm(ph, dph, d, f_des, np.asarray(angles0, float), angles0, moment, field, w_force, w_smooth, iters)
    for k in range(restarts):
        start = np.asarray(angles0, float) + 2 * math.pi * ((np.arange(4) * 0.37 + k * 0.61) % 1.0)
        cand = _lm(ph, dph, d, f_des, start, angles0, moment, field, w_force, 0.0, iters)
        if cand[2] < best[2] - 0.05:
            best = cand
    phi = best[1]
    b, g, _, _ = _field_terms(ph, dph, phi)
    f = moment * g.T @ d
    return phi, f[[0, 2]]


def _lm(ph, dph, d, f_des, start, angles0, moment, field, w_force, w_smooth, iters):
    f_scale = 1.0 / max(abs(moment) * 0.05, 1e-9)       # N -> comparable to T, as in allocate()
    phi = start.copy()
    lam = 1e-2

    def residual(phi):
        b, g, jb, jg = _field_terms(ph, dph, phi)
        f = moment * g.T @ d
        jf = moment * np.einsum('cjm,c->jm', jg, d)
        r = np.concatenate([(b - field * d) / field,
                            w_force * f_scale * (f[[0, 2]] - f_des),
                            w_smooth * np.angle(np.exp(1j * (phi - np.asarray(angles0))))])
        J = np.vstack([jb / field, w_force * f_scale * jf[[0, 2]], w_smooth * np.eye(4)])
        return r, J

    r, J = residual(phi)
    cost = float(r @ r)
    for _ in range(iters):
        A = J.T @ J
        step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -J.T @ r)
        cand = phi + np.clip(step, -0.5, 0.5)
        r2, J2 = residual(cand)
        c2 = float(r2 @ r2)
        if c2 < cost:                       # accept, trust the model more
            phi, r, J, cost = cand, r2, J2, c2
            lam = max(lam / 3, 1e-6)
        else:                               # reject, damp harder
            lam = min(lam * 4, 1e4)
    task = float(r[:-4] @ r[:-4])
    return cost, phi, task
