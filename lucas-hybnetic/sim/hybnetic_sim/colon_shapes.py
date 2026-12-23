"""Random colon shapes, to test a driver on tubes it has never seen.

    python -m hybnetic_sim.colon_shapes --seed 500 --n 12 --out shapes.png     # look at some

Every seed gives another tube: number, direction, sharpness and spacing of the bends, length, bore,
and the size, spacing and placing of the folds. The ranges sit around Willow's phantom (24 mm bore,
bends of 29 mm radius, folds 4 mm tall every 20 mm in three rows); they are not taken from patients.
The first 30 mm have no folds: that is where the tip is put in. Tubes lie flat, because the magnet head only moves in one plane, and never cross themselves.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import numpy as np

from .colon import ColonPhantom, _resample

STEP = 0.0005


@dataclass
class ColonShape:
    line: np.ndarray           # (N, 2) centreline points (X, Z), m
    bore: float                # radius, m
    folds: list                # [(arc length m, middle angle rad, height m, half span rad)]
    seed: int = -1

    @property
    def length(self):
        return float(np.linalg.norm(np.diff(self.line, axis=0), axis=1).sum())

    def headings(self):
        d = np.diff(self.line, axis=0)
        return np.unwrap(np.arctan2(d[:, 0], d[:, 1]))

    def describe(self):
        h = self.headings()
        k = np.abs(np.diff(h)) / STEP
        return dict(length_mm=round(1e3 * self.length), bore_mm=round(2e3 * self.bore, 1),
                    turning_deg=round(math.degrees(np.abs(np.diff(h)).sum())),
                    tightest_bend_mm=round(1e3 / float(np.percentile(k, 99))),
                    furthest_heading_deg=round(math.degrees(np.abs(h).max())), folds=len(self.folds))


def _centreline(rng, length, max_heading, winding=False):
    """Straights and bends in turn, as heading over arc length, with softened starts and ends."""
    n = int(length / STEP)
    k, i = np.zeros(n), int(rng.uniform(0.010, 0.040) / STEP)
    heading = h0 = rng.uniform(-math.radians(45), math.radians(45))
    sign = rng.choice([-1, 1])
    while i < n:
        if winding:                                        # swing right across to the other side, sharply
            sign = -np.sign(heading)
            turn, radius = abs(heading) + math.radians(rng.uniform(50, 90)), rng.uniform(0.028, 0.036)
            m = int(turn * radius / STEP)
            k[i:i + m] = sign / radius
            heading += sign * turn
            i += m + int(rng.uniform(0.0, 0.020) / STEP)
            continue
        turn, radius = math.radians(rng.uniform(30, 130)), rng.uniform(0.030, 0.060)
        if abs(heading + sign * turn) > max_heading:
            sign = -sign
        if abs(heading + sign * turn) > max_heading:
            turn = 0.5 * turn
        m = int(turn * radius / STEP)
        k[i:i + m] = sign / radius
        heading += sign * turn
        i += m + int(rng.uniform(0.0, 0.040) / STEP)
        sign = sign if rng.random() < 0.3 else -sign      # mostly S-bends, sometimes twice the same way
    g = np.exp(-0.5 * (np.arange(-20, 21) * STEP / 0.003) ** 2)
    h = h0 + np.cumsum(np.convolve(k, g / g.sum(), 'same')) * STEP
    return np.vstack([[0, 0], np.cumsum(np.column_stack([np.sin(h), np.cos(h)]), axis=0) * STEP])


def _free(line, bore, wall):
    """No part touches another part, or the string where it comes in straight behind the entry."""
    p = line[::8]
    apart = 2 * (bore + wall) + 0.004
    d = np.linalg.norm(p[:, None] - p[None], axis=2)
    i = np.arange(len(p)) * 8 * STEP
    if (d[np.abs(i[:, None] - i[None]) > 1.8 * apart] < apart).any():
        return False
    axis = (line[1] - line[0]) / np.linalg.norm(line[1] - line[0])
    behind = (p - line[0]) @ axis
    aside = np.abs((p - line[0]) @ [axis[1], -axis[0]])
    return not ((behind < -0.005) & (aside < bore + wall + 0.010) & (i > 0.03)).any()


def random_shape(seed, max_heading_deg=135.0, wall=0.006, winding=False):
    """`max_heading_deg`: how far the tube may turn from the +Z axis of the magnet head.
    `winding`: only sharp bends to and fro, 100-180 deg each after the first, 28-36 mm radius."""
    rng = np.random.default_rng([seed, 77])
    bore = rng.uniform(0.0110, 0.0140)
    while True:
        line = _centreline(rng, rng.uniform(0.25, 0.42), math.radians(max_heading_deg), winding)
        if _free(line, bore, wall):
            break
    length = STEP * (len(line) - 1)
    pitch, height, half = rng.uniform(0.016, 0.026), rng.uniform(0.0025, 0.0045), math.radians(rng.uniform(40, 58))
    turn, first, folds = rng.uniform(0, 2 * math.pi), rng.uniform(0.030, 0.038), []
    for row in range(3):
        s = first + row * pitch / 3
        while s < length - 0.006:
            folds.append((s + rng.normal(0, 0.06 * pitch), turn + row * 2 * math.pi / 3 + rng.normal(0, 0.12),
                          height * rng.uniform(0.8, 1.1), half * rng.uniform(0.85, 1.1)))
            s += pitch
    return ColonShape(line, bore, folds, seed)


class ShapedColon(ColonPhantom):
    """ColonPhantom for any ColonShape. Config: phantom.kind = "shaped_colon", phantom.shape = the shape."""

    def __init__(self, cfg):
        ph = cfg['phantom']
        self.cfg, self.shape = ph, ph['shape']
        self.r_in, self.wall = self.shape.bore, ph['wall']
        xz = self.shape.line - 0.5 * (self.shape.line.min(0) + self.shape.line.max(0))
        fine = np.column_stack([xz[:, 0], np.zeros(len(xz)), xz[:, 1]])
        self._fine = {'piece1': fine}
        self.tubes = {'piece1': _resample(fine, ph['ring_spacing'])}
        self.routes = {'colon': ['piece1']}
        self.junction_ends = set()

    def folds(self):
        return [f[:4] for f in self._folds()]

    def _folds(self):
        for s, th, height, half in self.shape.folds:
            p, d, side, _ = self._frame(self._fine['piece1'], s)
            yield p, d, side, th, height, half

    def fold_capsules(self, parts=12):
        return [c for p, d, side, th, height, half in self._folds()
                for c in self._fold(p, side, th, height, half, parts)]


def use_shape(cfg, shape):
    """Put `shape` into a colon config, with a string long enough to reach its far end."""
    cfg['phantom'].update(kind='shaped_colon', shape=shape, inner_radius=shape.bore)
    length = shape.length + 0.07
    cfg['tether'].update(length=length, segments=int(round(length / 0.01)))
    cfg['feeder']['max_insertion'] = length
    return cfg


def main():
    import cv2
    import imageio
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n', type=int, default=12)
    ap.add_argument('--winding', action='store_true', help='only sharp bends to and fro')
    ap.add_argument('--out', default='shapes.png')
    a = ap.parse_args()
    tiles = []
    for s in range(a.seed, a.seed + a.n):
        sh = random_shape(s, winding=a.winding)
        img = np.full((300, 300, 3), 255, np.uint8)
        q = ((sh.line - 0.5 * (sh.line.min(0) + sh.line.max(0))) * [-740, 740] + 150)[:, ::-1]
        cv2.polylines(img, [np.round(q * 16).astype(np.int32)], False, (222, 170, 160), int(1480 * sh.bore), cv2.LINE_AA, 4)
        cv2.circle(img, tuple(np.round(q[0]).astype(int).tolist()), 5, (40, 130, 70), -1, cv2.LINE_AA)
        cv2.putText(img, str(s), (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
        tiles.append(img)
        print(s, sh.describe())
    tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % 6)
    imageio.imwrite(a.out, np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]))


if __name__ == '__main__':
    main()
