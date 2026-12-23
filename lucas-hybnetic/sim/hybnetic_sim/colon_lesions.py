"""Lesions on the wall of the colon phantom: placement, ground truth, and pixel -> wall position.

Same kinds as search_env's lesion task, scaled to the 24 mm bore. All of them are painted the
colour of the wall except the decoy (a flat red stain, not a finding). They are visual only: the
tip does not collide with them.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from .scene import LESION_BLOB, LESION_MASS, LESION_ROUGH

KINDS = ('bump', 'rough', 'narrowing', 'decoy')
FINDINGS = KINDS[:3]
# Findings kept out of every training set, for "teach a new finding" tests (vlm_colon.py). Their
# label-map values follow KINDS (5, 6), so KINDS-based networks are unaffected.
HELD_OUT = ('bleeding', 'mass')
ALL_KINDS = KINDS + HELD_OUT
NAMES = {'bump': 'raised bump', 'rough': 'rough patch', 'narrowing': 'narrowing', 'decoy': 'red stain',
         'bleeding': 'bleeding spot', 'mass': 'cancer-like mass'}
UP = np.array([0.0, 1.0, 0.0])

BUMP_RADIUS = (0.0020, 0.0040)
ROUGH_SIDE = (0.006, 0.010)
NARROWING_THICKNESS = (0.0045, 0.0060)      # leaves 12-15 mm, against 16 mm between the folds
DECOY_RADIUS = (0.0015, 0.0030)
BLEED_RADIUS = (0.0020, 0.0035)             # dark-red, irregular, with a trail running down the wall
MASS_RADIUS = (0.0030, 0.0050)              # lumpy raised rim around a sunken, darker centre
MIN_SPACING = 0.035                         # m along the tube between two lesions


def wall_point(phantom, s, angle, radius=None):
    """(point, tangent, radial) on the wall. angle: 0 = side axis, 90 deg = up."""
    p, d, side, _ = phantom._frame(phantom.route_line('colon')[0], s)
    radial = math.cos(angle) * side + math.sin(angle) * UP
    return p + (phantom.r_in if radius is None else radius) * radial, d, radial


def _quat(x, y, z):
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.column_stack([x, y, z]).flatten())
    return q


HAZY = 255                     # label of a lesion pixel that the fog hides


class Lesions:
    """Owns the model geoms reserved by `targets.count` in the config."""

    def __init__(self, sim):
        self.sim, self.phantom = sim, sim.info['phantom']
        m = sim.model
        self.ring_parts = int(sim.cfg['targets'].get('ring_parts', 16))
        self.slots = [dict(bump=[m.geom(f'target{i}').id], decoy=[m.geom(f'les{i}_disc').id],
                           narrowing=[m.geom(f'les{i}_ring{k}').id for k in range(self.ring_parts)],
                           rough=[m.geom(f'les{i}_rough{k}').id for k in range(LESION_ROUGH)],
                           bleeding=[m.geom(f'les{i}_blob{k}').id for k in range(LESION_BLOB)],
                           mass=[m.geom(f'les{i}_mass{k}').id for k in range(LESION_MASS)])
                      for i in range(int(sim.cfg['targets']['count']))]
        line, _ = self.phantom.route_line('colon')
        self.folds = [(self.phantom.project('colon', p)[0], th) for p, _, _, th in self.phantom.folds()]
        self.items = []

    def _clear_of_folds(self, s, angle, half):
        for fs, th in self.folds:
            turn = abs((angle - th + math.pi) % (2 * math.pi) - math.pi)
            if turn < math.radians(55) and abs(s - fs) < half + 0.0020:
                return False
        return True

    def place(self, rng, wall_rgb, n=None, kinds=KINDS, s_range=None):
        m = self.sim.model
        for slot in self.slots:
            for g in (g for gs in slot.values() for g in gs):
                m.geom_pos[g] = (0, -1.0, 0)
                m.geom_rgba[g, 3] = 0.0
        self.items = []
        total = self.phantom.route_line('colon')[1][-1]
        lo, hi = s_range or (0.065, total - 0.035)
        n = int(rng.integers(2, len(self.slots) + 1)) if n is None else n
        for slot in self.slots[:n]:
            kind = str(kinds[rng.integers(len(kinds))])
            for _ in range(300):
                s, ang = rng.uniform(lo, hi), rng.uniform(-math.pi, math.pi)
                size = rng.uniform(*{'bump': BUMP_RADIUS, 'rough': ROUGH_SIDE, 'decoy': DECOY_RADIUS,
                                     'narrowing': NARROWING_THICKNESS, 'bleeding': BLEED_RADIUS,
                                     'mass': MASS_RADIUS}[kind])
                half = {'bump': size, 'rough': 0.5 * size, 'decoy': size, 'narrowing': 0.0,
                        'bleeding': 2.5 * size, 'mass': 1.3 * size}[kind]
                if all(abs(s - o['s']) > MIN_SPACING for o in self.items) and \
                        (kind == 'narrowing' or self._clear_of_folds(s, ang, half)):
                    break
            else:
                continue                              # no room left
            self._draw(rng, slot, kind, s, ang, size, np.asarray(wall_rgb))
            self.items.append(dict(kind=kind, s=float(s), angle=float(ang), size=float(size),
                                   geoms=slot[kind]))
        self.items.sort(key=lambda o: o['s'])
        mujoco.mj_forward(m, self.sim.data)
        return self.items

    def _draw(self, rng, slot, kind, s, ang, size, wall):
        m, r_in = self.sim.model, self.phantom.r_in
        tint = np.clip(wall * rng.uniform(0.92, 1.08), 0, 1)
        if kind == 'bump':
            g = slot[kind][0]
            m.geom_pos[g] = wall_point(self.phantom, s, ang, r_in + 0.1 * size)[0]
            m.geom_size[g, 0] = size
            m.geom_rgba[g] = (*tint, 1.0)
        elif kind == 'rough':
            for g in slot[kind]:
                r = rng.uniform(0.0006, 0.0011)
                u, v = rng.uniform(-0.5 * size, 0.5 * size, 2)
                m.geom_pos[g] = wall_point(self.phantom, s + u, ang + v / r_in, r_in + 0.2 * r)[0]
                m.geom_size[g, 0] = r
                m.geom_rgba[g] = (*np.clip(tint * rng.uniform(0.85, 1.1), 0, 1), 1.0)
        elif kind == 'narrowing':
            # A smooth full ring: capsules end to end, sunk into the wall behind.
            tube = 0.6 * size
            ring = r_in - size + tube
            for k, g in enumerate(slot[kind]):
                p, t, rad = wall_point(self.phantom, s, 2 * math.pi * k / self.ring_parts, ring)
                m.geom_type[g] = mujoco.mjtGeom.mjGEOM_CAPSULE
                m.geom_pos[g] = p
                m.geom_quat[g] = _quat(t, rad, np.cross(t, rad))
                m.geom_size[g, :2] = (tube, ring * math.tan(math.pi / self.ring_parts))
                m.geom_rgba[g] = (*tint, 1.0)
        elif kind == 'bleeding':
            self._draw_bleeding(rng, slot[kind], s, ang, size)
        elif kind == 'mass':
            self._draw_mass(rng, slot[kind], s, ang, size, tint)
        else:
            g = slot[kind][0]
            # A flat disc against a round wall: lift it until its rim is clear of the wall.
            p, t, rad = wall_point(self.phantom, s, ang, r_in - size ** 2 / (2 * r_in) - 0.0001)
            m.geom_pos[g] = p
            m.geom_quat[g] = _quat(np.cross(t, rad), t, rad)
            m.geom_size[g, :2] = (size, 0.00005)
            red = np.array([0.80, 0.06, 0.05]) * rng.uniform(0.7, 1.1)
            m.geom_rgba[g] = (*np.clip(red, 0, 1), 1.0)

    def _flat_disc(self, g, s, ang, r, lift, rgb):
        m, r_in = self.sim.model, self.phantom.r_in
        p, t, rad = wall_point(self.phantom, s, ang, r_in - r ** 2 / (2 * r_in) - lift)
        m.geom_pos[g] = p
        m.geom_quat[g] = _quat(np.cross(t, rad), t, rad)
        m.geom_size[g, :2] = (r, 0.00005)
        m.geom_rgba[g] = (*np.clip(rgb, 0, 1), 1.0)

    def _draw_bleeding(self, rng, geoms, s, ang, size):
        """Overlapping dark-red blots, darkest in the middle, and a thin trail running down the wall
        (gravity is -y). Unlike the decoy (one round, evenly bright red disc)."""
        r_in = self.phantom.r_in
        base = np.array([0.09, 0.008, 0.01]) * rng.uniform(0.8, 1.2)     # clotted, darker than the decoy
        n_blot = 5
        for k, g in enumerate(geoms[:n_blot]):
            r = size * (1.0 if k == 0 else rng.uniform(0.35, 0.7))
            off = 0.0 if k == 0 else rng.uniform(0.4, 0.9) * size
            phi = rng.uniform(0, 2 * math.pi)
            shade = 0.6 if k == 0 else rng.uniform(0.9, 1.4)
            self._flat_disc(g, s + off * math.cos(phi), ang + off * math.sin(phi) / r_in, r,
                            0.00010 + 0.00002 * k, base * shade)
        # Trail: downhill on the wall = towards the floor (angle -90 deg), shrinking blots.
        down = -1.0 if math.sin(ang) > -0.98 else 0.0
        step_dir = math.copysign(1.0, math.cos(ang)) * down    # move angle towards -pi/2
        for j, g in enumerate(geoms[n_blot:]):
            d = size * (1.0 + 0.9 * (j + 1))
            self._flat_disc(g, s + rng.uniform(-0.2, 0.2) * size, ang + step_dir * d / r_in,
                            size * (0.32 - 0.07 * j), 0.00010, base * 1.6)

    def _draw_mass(self, rng, geoms, s, ang, size, tint):
        """Irregular raised rim of lumps around a sunken, darker, uneven centre."""
        m, r_in = self.sim.model, self.phantom.r_in
        rim_rgb = tint * np.array([1.0, 0.82, 0.82])            # a little pinker than the wall
        n_rim = len(geoms) - 4
        for k, g in enumerate(geoms):
            if k < n_rim:
                a = 2 * math.pi * k / n_rim + rng.uniform(-0.25, 0.25)
                rr = size * rng.uniform(0.75, 1.1)
                r = size * rng.uniform(0.28, 0.5)
                lift = rng.uniform(0.2, 0.6) * r                # how far each lump sticks out
                rgb = rim_rgb * rng.uniform(0.85, 1.1)
            else:                                               # the crater floor
                a, rr = rng.uniform(0, 2 * math.pi), size * rng.uniform(0.0, 0.4)
                r = size * rng.uniform(0.25, 0.4)
                lift = -0.5 * r                                 # mostly below the wall surface
                rgb = tint * np.array([0.55, 0.38, 0.38]) * rng.uniform(0.8, 1.1)
            m.geom_pos[g] = wall_point(self.phantom, s + rr * math.cos(a),
                                       ang + rr * math.sin(a) / r_in, r_in - lift)[0]
            m.geom_size[g, 0] = r
            m.geom_rgba[g] = (*np.clip(rgb, 0, 1), 1.0)

    def label_map(self, seg, eye=None, sight=None):
        """(H, W) uint8: 0 = nothing, 1 + ALL_KINDS index where a lesion is in view (KINDS first).
        In fog, lesion pixels further than `sight` (m) from `eye` are HAZY: there, but not to be seen."""
        out = np.zeros(seg.shape, np.uint8)
        for o in self.items:
            out[np.isin(seg, o['geoms'])] = 1 + ALL_KINDS.index(o['kind'])
        if sight is not None:
            far = np.linalg.norm(self.sim.data.geom_xpos - eye, axis=1) > sight
            out[(out > 0) & far[np.maximum(seg, 0)]] = HAZY
        return out

    def in_view(self, seg):
        """Pixels of each lesion in view, in the order of `items`."""
        return [int(np.isin(seg, o['geoms']).sum()) for o in self.items]


class WallLocator:
    """Where on the wall a pixel of the tip camera is looking, from the tip pose and the CAD bore."""

    def __init__(self, phantom, fovy=100.0, reach=0.12):
        self.phantom = phantom
        self.line, self.arc = phantom.route_line('colon')
        self.tan = math.tan(math.radians(fovy) / 2)
        self.t = np.arange(0.001, reach, 0.0005)

    def ray(self, u, v, rot):
        """World direction of image point (u, v), both 0..1 from the top left. rot: camera axes."""
        d = rot @ np.array([(2 * u - 1) * self.tan, (1 - 2 * v) * self.tan, -1.0])
        return d / np.linalg.norm(d)

    def __call__(self, u, v, pos, rot):
        """(s, angle, distance from the camera, unit direction)."""
        d = self.ray(u, v, rot)
        pts = pos + self.t[:, None] * d
        dist = np.linalg.norm(pts[:, None] - self.line[None], axis=2)
        off = dist.min(axis=1)
        out = np.flatnonzero(off >= self.phantom.r_in)
        k = int(out[0]) if len(out) else len(self.t) - 1
        s = float(self.arc[dist[k].argmin()])
        return s, self.angle_at(pts[k], s), float(self.t[k]), d

    def angle_at(self, p, s):
        c, _, side, _ = self.phantom._frame(self.line, s)
        return math.atan2((p - c) @ UP, (p - c) @ side)


def clock(angle):
    """Wall angle as words: which side of the bore, seen looking along the tube."""
    k = int(round(math.degrees(angle) / 45.0)) % 8
    return ('left wall', 'upper left', 'top', 'upper right', 'right wall', 'lower right', 'floor', 'lower left')[k]
