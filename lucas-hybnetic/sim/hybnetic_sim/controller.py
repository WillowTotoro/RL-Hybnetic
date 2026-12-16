"""Magnet-angle allocation and a simple image-guided steering controller.

Allocation: choose the 4 magnet angles so that, at the tip magnet, the field
points along a desired heading (torque aligns the tip) and the gradient pulls
the tip forward along that heading (magnet-only insertion). Uses the same
phasor model as the simulator, solved with a small damped Gauss-Newton loop
warm-started from the current angles so commands stay continuous.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def _field_terms(ph, dph, angles):
    c, s = np.cos(angles), np.sin(angles)
    w = np.stack([c, s, np.ones_like(c)])
    dw = np.stack([-s, c, np.zeros_like(c)])           # d w / d phi_i
    b = np.einsum('tm,tmc->c', w, ph)
    g = np.einsum('tm,tmcj->cj', w, dph)
    jb = np.einsum('tm,tmc->cm', dw, ph)               # dB/dphi: (3, 4)
    jg = np.einsum('tm,tmcj->cjm', dw, dph)            # dG/dphi: (3, 3, 4)
    return b, g, jb, jg


def allocate(grid, p, heading, angles0, moment, field=0.015, pull=0.0,
             w_field=1.0, w_force=1.0, w_smooth=0.02, iters=30, restarts=8):
    """Return magnet angles giving field `field` (T) along `heading` and pull force `pull` (N).

    heading: unit vector (T frame) the tip should point along. The tip's moment is
    assumed aligned with the field, so the force is F = moment * G^T heading.
    Warm-started from angles0, with deterministic restarts if that lands badly.
    """
    best = _solve(grid, p, heading, angles0, angles0, moment, field, pull,
                  w_field, w_force, w_smooth, iters)
    if best[0] > 0.05 and restarts:
        seeds = np.linspace(-math.pi, math.pi, restarts, endpoint=False)
        for k, s in enumerate(seeds):
            start = np.array(angles0, float) + s + np.array([0.0, 1.0, 2.0, 3.0]) * k
            cand = _solve(grid, p, heading, start, angles0, moment, field, pull,
                          w_field, w_force, w_smooth, iters)
            if cand[0] < best[0]:
                best = cand
    return best[1]


def _solve(grid, p, heading, start, angles0, moment, field, pull,
           w_field, w_force, w_smooth, iters):
    ph, dph = grid.phasors_at(p)
    d = np.asarray(heading, float) / np.linalg.norm(heading)
    phi = np.array(start, float)
    b_des = field * d
    f_des = pull * d
    f_scale = 1.0 / max(abs(moment) * 0.05, 1e-9)       # N -> comparable to T
    lam = 1e-3
    best = None
    for _ in range(iters):
        b, g, jb, jg = _field_terms(ph, dph, phi)
        f = moment * g.T @ d
        jf = moment * np.einsum('cjm,c->jm', jg, d)
        r = np.concatenate([w_field * (b - b_des) / field,
                            w_force * f_scale * (f - f_des) * (1.0 if pull else 0.0),
                            w_smooth * np.angle(np.exp(1j * (phi - np.asarray(angles0))))])
        J = np.vstack([w_field * jb / field,
                       w_force * f_scale * jf * (1.0 if pull else 0.0),
                       w_smooth * np.eye(4)])
        cost = float(r @ r)
        if best is None or cost < best[0]:
            best = (cost, phi.copy())
        step = np.linalg.solve(J.T @ J + lam * np.eye(4), -J.T @ r)
        phi = phi + np.clip(step, -0.5, 0.5)
    return best


def field_and_force(grid, p, angles, heading, moment):
    ph, dph = grid.phasors_at(p)
    b, g, _, _ = _field_terms(ph, dph, np.asarray(angles, float))
    d = np.asarray(heading, float) / np.linalg.norm(heading)
    return b, moment * g.T @ d


@dataclass
class SteeringGains:
    k_lead: float = 0.6      # extra field lead per rad of tip-angle error
    max_lead: float = math.radians(60)
    field: float = 0.015     # T
    pull: float = 0.004      # N
    lookahead: float = 0.0  # m: start turning this far before the junction (negative: after)


class BranchSteering:
    """Language-level command ("left"/"right") -> heading -> magnet angles.

    Works on a tracked tip pose (x, z, angle) in the tracker convention, so it can
    be fed either ground truth or the pose detected in the rendered camera image.
    """

    def __init__(self, sim, gains=None):
        self.sim = sim
        self.gains = gains or SteeringGains(**sim.cfg.get('steering', {}))
        tube = sim.cfg['tube']
        segs = sim.info['centrelines']
        self.junction = segs[0][0] + segs[0][2] * segs[0][1]
        self.trunk_dir = segs[0][1]
        left = tube['left_sign']
        # Branch whose X component has the sign of left_sign is "left".
        self.branches = {('left' if np.sign(d[0]) == np.sign(left) else 'right'): d
                         for _, d, _ in segs[1:]}
        self.target = None

    def reset_sim(self, **kw):
        """Reset the sim with the magnets already holding the tip along the trunk.

        Starting from arbitrary magnet angles can snap the tip sideways in the bore
        before the controller acts, which jams it (as it would on the bench).
        """
        self.sim.reset(**kw)
        st = self.sim.tip_state()
        a = allocate(self.sim.grid, st.position, self.trunk_dir, self.sim.magnet_angles,
                     self.sim.moment, field=self.gains.field, pull=0.0)
        self.sim.reset(magnet_angles=a, **kw)
        return a

    def command(self, text):
        """Tiny keyword parser standing in for the language interface."""
        t = text.lower()
        if 'left' in t:
            self.target = 'left'
        elif 'right' in t:
            self.target = 'right'
        elif 'stop' in t or 'hold' in t:
            self.target = None
        return self.target

    def desired_heading(self, tip_xz):
        """Path heading for the tip: trunk axis until near the junction, then the branch."""
        p = np.array([tip_xz[0], 0.0, tip_xz[1]])
        along = float(np.dot(p - self.junction, self.trunk_dir))
        if self.target is None or along < -self.gains.lookahead:
            return self.trunk_dir.copy()
        return self.branches[self.target].copy()

    def act(self, tip_pose, angles_now, moment):
        """tip_pose: (x, z, angle) with angle from +Z toward +X. Returns magnet angles."""
        x, z, ang = tip_pose
        h = self.desired_heading((x, z))
        want = math.atan2(h[0], h[2])
        err = (want - ang + math.pi) % (2 * math.pi) - math.pi
        # Point the field past the wanted heading in proportion to the error, so the
        # tip turns faster than pure alignment would make it.
        lead = float(np.clip(self.gains.k_lead * err, -self.gains.max_lead, self.gains.max_lead))
        cmd = want + lead
        heading = np.array([math.sin(cmd), 0.0, math.cos(cmd)])
        p = np.array([x, 0.0, z])
        return allocate(self.sim.grid, p, heading, angles_now, moment,
                        field=self.gains.field, pull=self.gains.pull)
