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
             w_field=1.0, w_force=1.0, w_smooth=0.02, iters=30, restarts=6, force_dir=None):
    """Return magnet angles giving field `field` (T) along `heading` and pull force `pull` (N).

    heading: unit vector (T frame) the tip should point along. The tip's moment is
    assumed aligned with the field, so the force is F = moment * G^T heading.
    force_dir: unit vector for the pull if it differs from the heading (nose up, pull along).
    Warm-started from angles0, with deterministic restarts if that lands badly.
    """
    warm = _solve(grid, p, heading, angles0, angles0, moment, field, pull,
                  w_field, w_force, w_smooth, iters, force_dir)
    best = warm
    # Restarts catch a warm start stuck where the gradient pushes backwards. Compare
    # on the task cost (field + force) and only leave the warm solution for a clearly
    # better one, so the magnets don't hop between equivalent solutions.
    for k in range(restarts):
        start = np.array(angles0, float) + 2 * math.pi * ((np.arange(4) * 0.37 + k * 0.61) % 1.0)
        cand = _solve(grid, p, heading, start, angles0, moment, field, pull,
                      w_field, w_force, 0.0, iters, force_dir)
        if cand[2] < best[2] - 0.05:
            best = cand
    return best[1]


def _solve(grid, p, heading, start, angles0, moment, field, pull,
           w_field, w_force, w_smooth, iters, force_dir=None):
    ph, dph = grid.phasors_at(p)
    d = np.asarray(heading, float) / np.linalg.norm(heading)
    phi = np.array(start, float)
    b_des = field * d
    f_des = pull * (d if force_dir is None else np.asarray(force_dir, float) / np.linalg.norm(force_dir))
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
        task = float(r[:-4] @ r[:-4])
        if best is None or cost < best[0]:
            best = (cost, phi.copy(), task)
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
    k_lead: float = 0.6      # extra field lead per rad of heading error
    max_lead: float = math.radians(60)
    field: float = 0.015     # T
    pull: float = 0.004      # N
    lookahead: float = 0.006  # m along the route for the wanted heading (after a junction)
    turn_after: float = 0.002  # m past a junction before the field turns into the branch
    outlet_depth: float = 0.005  # m into the last tube of the route that counts as arrived
    pull_turn: float = 0.008  # N, pull asked while entering a branch
    turn_zone: float = 0.010  # m past the junction where pull_turn applies


_WORDS = {'left': 'left', 'right': 'right', 'middle': 'middle', 'centre': 'middle',
          'center': 'middle', 'straight': 'middle'}


def parse_command(text, routes):
    """Tiny keyword parser standing in for the language interface.

    Accepts an outlet name ("left", "middle", "right"), or a sequence of turns at
    successive junctions ("right then left" = middle outlet of the default phantom).
    Returns the route name, or None for "stop"/"hold".
    """
    t = text.lower().replace(',', ' ')
    if 'stop' in t or 'hold' in t:
        return None
    words = [_WORDS[w] for w in t.split() if w in _WORDS]
    if not words:
        raise ValueError(f'no direction in command: {text!r}')
    if len(words) == 1 and words[0] in routes:
        return words[0]
    if words[:2] == ['right', 'left'] and 'middle' in routes:
        return 'middle'
    if words[:2] == ['right', 'right'] and 'right' in routes:
        return 'right'
    if words[0] in routes:
        return words[0]
    raise ValueError(f'command {text!r} does not name one of {sorted(routes)}')


class RouteSteering:
    """Language command -> route through the tube network -> heading -> magnet angles.

    Works on a tip pose (x, z, angle) in the tracker convention. The angle may be
    None (a bare magnet seen as a blob has no reliable axis): in a tight bore the
    magnet lies along the tube, so the route tangent is used instead.
    """

    def __init__(self, sim, gains=None):
        self.sim = sim
        self.gains = gains or SteeringGains(**sim.cfg.get('steering', {}))
        self.phantom = sim.info['phantom']
        self.route = None
        self.s = 0.0

    def reset_sim(self, **kw):
        """Reset the sim with the magnets already holding the tip along the entry tube.

        Starting from arbitrary magnet angles can snap the tip sideways in the bore, or
        pull it back out of the entry, before the controller acts (as it would on the
        bench, where the string is held until the magnets are set).
        """
        self.sim.reset(**kw)
        _, d = self.phantom.entry()
        st = self.sim.tip_state()
        a = allocate(self.sim.grid, st.position, d, self.sim.magnet_angles,
                     self.sim.moment, field=self.gains.field, pull=self.gains.pull, restarts=24)
        self.sim.reset(magnet_angles=a, **kw)
        self.s = 0.0
        return a

    def command(self, text):
        self.route = parse_command(text, self.phantom.routes)
        return self.route

    def progress(self, tip_xz):
        """Arc length along the route, kept monotone-ish so a junction can't flip it back."""
        p = np.array([tip_xz[0], 0.0, tip_xz[1]])
        s, _ = self.phantom.project(self.route, p)
        self.s = max(s, self.s - 0.01)
        return self.s

    def _junctions(self):
        """Arc lengths along the route where one tube hands over to the next."""
        tubes = self.phantom.routes[self.route]
        out, acc = [], 0.0
        for t in tubes[:-1]:
            line = self.phantom.tubes[t]
            acc += float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
            out.append(acc)
        return out

    def plan(self, tip_xz):
        """Return (heading, turning, pull) for the current tip position.

        In a tight bore the magnet must stay aligned with the tube it is in: turning
        the field early wedges it across the bore. So the heading follows the current
        tube until the magnet centre is `turn_after` past a junction, then points into
        the commanded branch with a stronger pull while it crosses the junction mouth.
        """
        if self.route is None:
            return None, False, 0.0
        s = self.progress(tip_xz)
        g = self.gains
        for sj in self._junctions():
            if sj - 0.01 <= s < sj + g.turn_after:
                _, d = self.phantom.point_at(self.route, min(s, sj - 1e-4))
                return d, False, g.pull
            if sj + g.turn_after <= s < sj + g.turn_zone:
                _, d = self.phantom.point_at(self.route, s + g.lookahead)
                return d, True, g.pull_turn
        _, d = self.phantom.point_at(self.route, s + g.lookahead)
        return d, False, g.pull

    def desired_heading(self, tip_xz):
        return self.plan(tip_xz)[0]

    def act(self, tip_pose, angles_now, moment):
        """tip_pose: (x, z, angle or None). Returns magnet angles (or current ones on hold)."""
        x, z, ang = tip_pose
        h, turning, pull = self.plan((x, z))
        if h is None:
            return np.asarray(angles_now, float)
        want = math.atan2(h[0], h[2])
        lead = 0.0
        if turning:
            if ang is None:
                # Bare magnet: assume it still lies along the tube just behind it.
                _, t = self.phantom.point_at(self.route, self.s - 0.003)
                ang = math.atan2(t[0], t[2])
            err = (want - ang + math.pi) % (2 * math.pi) - math.pi
            # Point the field past the branch so the tip turns faster than alignment alone.
            lead = float(np.clip(self.gains.k_lead * err, -self.gains.max_lead, self.gains.max_lead))
        cmd = want + lead
        heading = np.array([math.sin(cmd), 0.0, math.cos(cmd)])
        p = np.array([x, 0.0, z])
        return allocate(self.sim.grid, p, heading, angles_now, moment,
                        field=self.gains.field, pull=pull)

    def outlet_reached(self, tip_xyz, depth=None):
        """True once the tip is `depth` into the last tube of the commanded route."""
        if self.route is None:
            return False
        depth = self.gains.outlet_depth if depth is None else depth
        return self.phantom.in_tube(tip_xyz, self.phantom.routes[self.route][-1], depth)
