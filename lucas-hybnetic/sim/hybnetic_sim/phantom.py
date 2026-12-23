"""Tube-network phantom: smooth centrelines, wall tiles, and routes through it.

Each tube is a polyline in the X-Z plane (mm in the config), smoothed with a
Catmull-Rom spline and resampled. Tubes that share an end point form a junction.
The wall is approximated by rings of thin box tiles; any tile whose inner face
falls inside another tube's bore is removed so junctions stay open.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np


def _catmull_rom(points, step):
    p = np.asarray(points, dtype=float)
    if len(p) == 2:
        n = max(2, int(math.ceil(np.linalg.norm(p[1] - p[0]) / step)) + 1)
        return np.linspace(p[0], p[1], n)
    ext = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1:i + 3]
        n = max(2, int(math.ceil(np.linalg.norm(p2 - p1) / step)))
        for t in np.linspace(0.0, 1.0, n, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(p[-1])
    return np.array(out)


class Phantom:
    """Centrelines (T frame, metres, y = 0) and routes for a tube network."""

    def __init__(self, cfg):
        ph = cfg['phantom']
        self.cfg = ph
        self.r_in = ph['inner_radius']
        self.wall = ph['wall']
        step = ph['ring_spacing']
        self.tubes = {}
        for name, pts in ph['tubes'].items():
            xz = np.asarray(pts, dtype=float) * 1e-3
            # Plate placement under the head: rotate about the plate centre, then shift.
            a = math.radians(ph.get('rotation_deg', 0.0))
            rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            xz = xz @ rot.T + np.asarray(ph.get('offset', [0.0, 0.0]), float)
            c = _catmull_rom(xz, step)
            self.tubes[name] = np.column_stack([c[:, 0], np.zeros(len(c)), c[:, 1]])
        self.routes = {k: list(v) for k, v in ph['routes'].items()}
        # A tube end that is another tube's start is a junction.
        starts = {n: c[0] for n, c in self.tubes.items()}
        self.junction_ends = {
            n for n, c in self.tubes.items()
            if any(m != n and np.linalg.norm(c[-1] - s) < 1e-4 for m, s in starts.items())}

    # ----------------------------------------------------------------- geometry
    def _extended(self, name):
        """Centreline, carried on past a junction end so the outer elbow is closed."""
        c = self.tubes[name]
        if name not in self.junction_ends:
            return c
        d = c[-1] - c[-2]
        d /= np.linalg.norm(d)
        ext = self.r_in + self.wall
        n = int(math.ceil(ext / self.cfg['ring_spacing']))
        return np.vstack([c, c[-1] + np.outer(np.arange(1, n + 1) / n * ext, d)])

    @staticmethod
    def _dist_to_polyline(points, line):
        a, b = line[:-1], line[1:]
        ab = b - a
        L2 = np.maximum((ab * ab).sum(1), 1e-18)
        ap = points[:, None, :] - a[None]
        t = np.clip((ap * ab[None]).sum(2) / L2[None], 0.0, 1.0)
        closest = a[None] + t[..., None] * ab[None]
        return np.linalg.norm(points[:, None, :] - closest, axis=2).min(1)

    def _near_crotch(self, pts, name, other):
        """Points of tube `name` beside sibling branch `other` (both start at one junction)."""
        a, b = self.tubes[name][0], self.tubes[other][0]
        if np.linalg.norm(a - b) > 1e-4:
            return np.zeros(len(pts), dtype=bool)
        return np.linalg.norm(pts - a, axis=1) < 4 * (self.r_in + self.wall)

    def wall_tiles(self):
        """Return (centres, quats, half_sizes) arrays of box tiles."""
        r_in, wall, n = self.r_in, self.wall, self.cfg['tiles_per_ring']
        r_mid = r_in + 0.5 * wall
        half_w = 1.1 * math.pi * r_mid / n
        bores = {name: self._extended(name) for name in self.tubes}
        cut = self.cfg.get('crotch_cut', 0.5) * wall
        out_c, out_q, out_s = [], [], []
        th = 2 * math.pi * np.arange(n) / n
        for name, line in bores.items():
            seg = np.diff(line, axis=0)
            mids = 0.5 * (line[:-1] + line[1:])
            for m, d in zip(mids, seg):
                length = float(np.linalg.norm(d))
                d = d / length
                e1 = np.cross(d, [0.0, 1.0, 0.0])
                e1 /= np.linalg.norm(e1)
                e2 = np.cross(d, e1)
                radial = np.outer(np.cos(th), e1) + np.outer(np.sin(th), e2)
                inner = m + r_in * radial
                keep = np.ones(n, dtype=bool)
                for other, oline in bores.items():
                    if other != name:
                        dist = self._dist_to_polyline(inner, oline)
                        keep &= dist >= r_in - 1e-4
                        # Near a crotch, also drop tiles whose inner face sits inside the
                        # other tube's wall: their blunt ends would form a step the tip
                        # catches on (a real moulded crotch is a sharp edge).
                        keep &= ~((dist < r_in + cut) & (np.abs(inner[:, 1]) < r_in - 1e-4)
                                  & self._near_crotch(inner, name, other))
                for k in np.nonzero(keep)[0]:
                    rot = np.column_stack([radial[k], np.cross(d, radial[k]), d])
                    q = np.empty(4)
                    mujoco.mju_mat2Quat(q, rot.flatten())
                    out_c.append(m + r_mid * radial[k])
                    out_q.append(q)
                    out_s.append([0.5 * wall, half_w, 0.5 * length * 1.05])
        return np.array(out_c), np.array(out_q), np.array(out_s)

    # ------------------------------------------------------------------- routes
    def route_line(self, route):
        pts = [self.tubes[t] for t in self.routes[route]]
        line = np.vstack([pts[0]] + [p[1:] for p in pts[1:]])
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
        return line, s

    def entry(self):
        """Start point and direction of the first tube of the first route."""
        line, _ = self.route_line(next(iter(self.routes)))
        d = line[1] - line[0]
        return line[0], d / np.linalg.norm(d)

    def point_at(self, route, s):
        line, arc = self.route_line(route)
        s = float(np.clip(s, 0.0, arc[-1]))
        i = int(np.clip(np.searchsorted(arc, s) - 1, 0, len(line) - 2))
        f = (s - arc[i]) / max(arc[i + 1] - arc[i], 1e-12)
        d = line[i + 1] - line[i]
        return line[i] + f * d, d / np.linalg.norm(d)

    def project(self, route, p):
        """Arc length along the route of the closest point to p, and distance to it."""
        line, arc = self.route_line(route)
        a, b = line[:-1], line[1:]
        ab = b - a
        t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-18), 0, 1)
        closest = a + t[:, None] * ab
        dist = np.linalg.norm(closest - p, axis=1)
        i = int(np.argmin(dist))
        return float(arc[i] + t[i] * np.linalg.norm(ab[i])), float(dist[i])

    def nearest_tube(self, p):
        """Name of the tube whose centreline is closest to p."""
        p = np.asarray(p, float)[None]
        return min(self.tubes, key=lambda t: self._dist_to_polyline(p, self.tubes[t])[0])

    def in_tube(self, p, tube, depth=0.0):
        """True if p lies in the bore of `tube`, at least `depth` past its start."""
        line = self.tubes[tube]
        d = self._dist_to_polyline(np.asarray(p)[None], line)[0]
        if d > self.r_in + 1e-3:
            return False
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
        i = int(np.argmin(np.linalg.norm(line - p, axis=1)))
        return arc[i] >= depth

    def extra_geoms_xml(self):
        """MJCF for wall features beyond the tiles (none here; see colon.ColonPhantom)."""
        return ''


def make_phantom(cfg):
    """Phantom named by `phantom.kind`: "tubes" (default, centrelines in the config), "colon", or
    "shaped_colon" (any ColonShape, see colon_shapes)."""
    kind = cfg['phantom'].get('kind', 'tubes')
    if kind == 'colon':
        from .colon import ColonPhantom
        return ColonPhantom(cfg)
    if kind == 'shaped_colon':
        from .colon_shapes import ShapedColon
        return ShapedColon(cfg)
    if kind == 'tubes':
        return Phantom(cfg)
    raise ValueError(f'unknown phantom kind {kind!r}')
