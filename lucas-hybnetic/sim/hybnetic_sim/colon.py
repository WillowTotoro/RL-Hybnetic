"""Willow's colon phantom: the S-shaped, folded silicone tube cast from the two-part mould.

Measured on the mould STLs (B_colon_mold_half_1 / _2, taken as mm). The mould core is the
negative of the channel, so grooves in the core are folds that stand proud in the cast.

* Centreline y = 38 sin(2 pi x / 210), x from -112 to 112 mm; tightest bend radius 29.4 mm.
* Bore radius 12 mm.
* Folds: three rows 120 deg apart round the bore, staggered along it. Each fold spans
  +-50 deg, is 3 mm thick and 3.95 mm tall in the middle, tapering to nothing at its ends:
  height(phi) = 3.95 sqrt(1 - (phi / 50)^2). Rows repeat every 20 mm of centreline.
* Ends are cut square to x, i.e. 48 deg off square to the tube. The centreline leaves one end
  in the direction it enters the other, so pieces chain end to end by pure translation.

The piece lies flat: mould x -> T-frame Z, mould y -> X, up -> Y. `half1_up` picks which half
is on top; the other way up is the piece rolled 180 deg about its long axis, which also mirrors
the S seen from above. Half 1 up puts one row of folds across the floor. Half 1 down puts the
gap between two rows on the floor, which leaves a narrow gutter with no fold in it.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from .phantom import Phantom

AMPLITUDE = 0.038
PERIOD = 0.210
HALF_LENGTH = 0.112
BORE_RADIUS = 0.012
FOLD_HEIGHT = 0.00395
FOLD_THICKNESS = 0.003
FOLD_HALF_ANGLE = math.radians(50.0)
FOLD_PITCH = 0.020
# Row -> (angle round the bore with half 1 up: 0 = the side the X axis points to, 90 = up;
#         arc length of its first fold from the start of the piece; number of folds)
FOLD_ROWS = ((30.0, 0.0143, 14), (150.0, 0.0212, 13), (270.0, 0.0273, 13))


def piece_centreline(step=0.0005):
    """(N, 2) points (X, Z) of one piece, from its -Z end to its +Z end, centred on 0."""
    z = np.linspace(-HALF_LENGTH, HALF_LENGTH, int(round(2 * HALF_LENGTH / step)) + 1)
    return np.column_stack([AMPLITUDE * np.sin(2 * math.pi * z / PERIOD), z])


def piece_pitch():
    """(X, Z) translation from one piece to the next in a chain."""
    c = piece_centreline()
    return c[-1] - c[0]


def _resample(line, step):
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    n = int(math.ceil(s[-1] / step))
    t = np.linspace(0.0, s[-1], n + 1)
    return np.column_stack([np.interp(t, s, line[:, k]) for k in range(line.shape[1])])


class ColonPhantom(Phantom):
    """One or more colon pieces chained end to end. Single route, called 'colon'."""

    def __init__(self, cfg):
        ph = cfg['phantom']
        self.cfg = ph
        self.r_in = ph['inner_radius']
        self.wall = ph['wall']
        self.pieces = int(ph.get('pieces', 1))
        self.half1_up = bool(ph.get('half1_up', False))
        a = math.radians(ph.get('rotation_deg', 0.0))
        rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        off = np.asarray(ph.get('offset', [0.0, 0.0]), float)
        self.tubes = {}
        self._fine = {}
        for i in range(self.pieces):
            plan = (piece_centreline() + i * piece_pitch()) * [1.0 if self.half1_up else -1.0, 1.0]
            xz = plan @ rot.T + off
            fine = np.column_stack([xz[:, 0], np.zeros(len(xz)), xz[:, 1]])
            self._fine[f'piece{i + 1}'] = fine
            self.tubes[f'piece{i + 1}'] = _resample(fine, ph['ring_spacing'])
        self.routes = {'colon': list(self.tubes)}
        self.junction_ends = set()

    # ----------------------------------------------------------------- geometry
    def _frame(self, line, s):
        """Point, unit tangent, side (90 deg about Y) and signed curvature at arc length s."""
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        h = 0.002

        def at(q):
            return np.array([np.interp(q, arc, line[:, k]) for k in range(3)])
        lo, hi = max(s - h, 0.0), min(s + h, arc[-1])
        p = at(s)
        d = at(hi) - at(lo)
        d /= np.linalg.norm(d)
        side = np.cross([0.0, 1.0, 0.0], d)
        k = 0.0
        if hi - lo > 1.9 * h:
            k = float((at(hi) - 2 * p + at(lo)) @ side) / h ** 2     # > 0: bends toward `side`
        return p, d, side, k

    def wall_tiles(self):
        """Smooth bore wall as boxes that overlap well past their neighbours.

        The overlap matters: with boxes laid edge to edge a taut thin cable gets pushed into the
        seams and out through the wall. Overlapping flat boxes only stick out behind the wall face
        (and under 0.3 mm into the lumen on the inside of the tightest bend)."""
        n = self.cfg['tiles_per_ring']
        r_mid = self.r_in + 0.5 * self.wall
        half_w = 1.3 * math.pi * (self.r_in + self.wall) / n
        line, arc = self.route_line('colon')
        out_c, out_q, out_s = [], [], []
        for s0, s1 in zip(arc[:-1], arc[1:]):
            p, d, side, k = self._frame(line, 0.5 * (s0 + s1))
            for th in 2 * math.pi * (np.arange(n) + 0.5) / n:
                radial = math.cos(th) * side + math.sin(th) * np.array([0.0, 1.0, 0.0])
                stretch = 1.0 - k * r_mid * math.cos(th)
                q = np.empty(4)
                mujoco.mju_mat2Quat(q, np.column_stack([radial, np.cross(d, radial), d]).flatten())
                out_c.append(p + r_mid * radial)
                out_q.append(q)
                out_s.append([0.5 * self.wall, half_w, 0.5 * (s1 - s0) * stretch * 1.5])
        return np.array(out_c), np.array(out_q), np.array(out_s)

    def folds(self):
        """List of (centre point, tangent, side, middle angle in rad) for every fold."""
        out = []
        for line in self._fine.values():
            for deg, first, count in FOLD_ROWS:
                th = math.radians(deg if self.half1_up else deg + 180.0)
                for i in range(count):
                    p, d, side, _ = self._frame(line, first + i * FOLD_PITCH)
                    out.append((p, d, side, th))
        return out

    def fold_capsules(self, parts=12):
        """Folds as chains of capsules: (from, to, radius) with the crest at the fold height.

        The rounded crest is the capsule; the flank below it is filled by more capsules down
        to the wall, so nothing can hook under a fold."""
        return [c for p, d, side, th in self.folds()
                for c in self._fold(p, side, th, FOLD_HEIGHT, FOLD_HALF_ANGLE, parts)]

    def _fold(self, p, side, th, fold_height, half_angle, parts):
        r = 0.5 * FOLD_THICKNESS
        up = np.array([0.0, 1.0, 0.0])
        phi = np.linspace(-1.0, 1.0, parts + 1) * half_angle * 0.98
        height = fold_height * np.sqrt(1.0 - (phi / half_angle) ** 2)
        out = []
        for layer in (0.0, 0.0022):
            rad = self.r_in - height + r + layer
            pts = [p + q * (math.cos(th + f) * side + math.sin(th + f) * up) for q, f in zip(rad, phi)]
            for i, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
                if min(rad[i], rad[i + 1]) < self.r_in + r:      # skip parts buried in the wall
                    out.append((a, b, r))
        return out

    def extra_geoms_xml(self):
        """MJCF for everything on top of the plain wall tiles."""
        rgba = ' '.join(str(v) for v in self.cfg.get('fold_rgba', self.cfg['rgba']))
        return '\n'.join(
            '<geom class="wall" type="capsule" fromto="{:.6f} {:.6f} {:.6f} {:.6f} {:.6f} {:.6f}" '
            'size="{:.5f}" rgba="{}"/>'.format(*a, *b, r, rgba) for a, b, r in self.fold_capsules())
