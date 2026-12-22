"""Find the way ahead in one tip-camera image: the opening is the deep, dark part of the picture.

The LED sits next to the camera, so what is near is bright and what is far is dark. No training and
no knowledge of the tube. Any object with the same `find(image) -> Opening` can replace it.

    MUJOCO_GL=egl python -m hybnetic_sim.opening --frames 1000      # error on random tip poses
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Opening:
    u: float                   # image position, 0..1 from the top left
    v: float
    confidence: float          # 0 = nothing that looks like an opening, 1 = clear
    size: float                # fraction of the image
    exit: float = 0.0          # fraction of the image that is daylight from an open end


class OpeningFinder:
    """`fovy` in degrees. The LED is weaker off its axis; `led_exponent` undoes that shading
    (on the bench: photograph a white card once and fit it)."""

    def __init__(self, fovy=100.0, led_exponent=1.0, blur=0.03, level=0.30):
        self.tan = math.tan(math.radians(0.5 * fovy))
        self.led_exponent, self.blur, self.level = led_exponent, blur, level
        self._flat = None

    def _flat_field(self, shape):
        if self._flat is None or self._flat.shape != shape:
            h, w = shape
            x = (2 * (np.arange(w) + 0.5) / w - 1) * self.tan * w / h
            y = (2 * (np.arange(h) + 0.5) / h - 1) * self.tan
            self._flat = ((1 + x[None] ** 2 + y[:, None] ** 2) ** (0.5 * self.led_exponent)).astype(np.float32)
        return self._flat

    def find(self, image):
        h, w = image.shape[:2]
        rgb = cv2.GaussianBlur(image, (0, 0), 1.0)
        daylight = self._daylight(rgb)
        g = rgb.max(2).astype(np.float32) * self._flat_field((h, w))
        g[daylight] = 0.0                                   # the open end is as far as one can see
        g = cv2.GaussianBlur(g, (0, 0), self.blur * h)      # thin shadows behind folds vanish
        lo, hi = float(np.percentile(g, 1)), float(np.percentile(g, 60))
        contrast = (hi - lo) / max(hi, 1.0)
        n, lab, stats, _ = cv2.connectedComponentsWithStats((g < lo + self.level * (hi - lo)).astype(np.uint8))
        if n < 2:
            return Opening(0.5, 0.5, 0.0, 0.0)
        depth = np.clip(lo + self.level * (hi - lo) - g, 0, None)
        k = 1 + int(np.argmax([depth[lab == i].sum() for i in range(1, n)]))
        blob = lab == k
        weight = depth * blob
        total = float(weight.sum())
        if total <= 0:
            return Opening(0.5, 0.5, 0.0, 0.0)
        v, u = np.indices((h, w))
        u, v = float((u * weight).sum() / total + 0.5) / w, float((v * weight).sum() / total + 0.5) / h
        size = float(blob.mean())
        # An opening has brighter wall on every side. A dark patch cut by the picture's edge may be one.
        x0, y0, bw, bh = stats[k, :4]
        rim = cv2.dilate(blob.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~blob
        edge = blob[0].sum() + blob[-1].sum() + blob[:, 0].sum() + blob[:, -1].sum()
        closed = 1.0 - edge / max(edge + rim.sum(), 1)
        ramp = lambda x, a, b: float(np.clip((x - a) / (b - a), 0.0, 1.0))                 # noqa: E731
        # The gap between two folds pressed against the lens is dark too, but long and thin.
        m = cv2.moments(blob.astype(np.uint8), True)
        a, b, c = m['mu20'] / m['m00'], m['mu11'] / m['m00'], m['mu02'] / m['m00']
        root = math.sqrt((a - c) ** 2 + 4 * b * b)
        thin = math.sqrt(max(a + c - root, 0.0) / max(a + c + root, 1e-9))      # 1 = round, 0 = a line
        solid = stats[k, cv2.CC_STAT_AREA] / max(bw * bh, 1)
        conf = (ramp(contrast, 0.20, 0.45) * ramp(closed, 0.3, 0.9) * ramp(solid, 0.15, 0.5) * ramp(thin, 0.15, 0.4)
                * ramp(-size, -0.5, -0.3))
        return Opening(u, v, conf, size, float(daylight.mean()))

    @staticmethod
    def _daylight(rgb):
        """Flat, colourless, bright patches with a sharp dark border. LED glare fades out instead."""
        white = ((rgb.min(2) > 215)).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(white)
        out = np.zeros(white.shape, bool)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 12:
                continue
            blob = (lab == i).astype(np.uint8)
            k = np.ones((3, 3), np.uint8)
            ring = cv2.dilate(blob, k, iterations=5) - cv2.dilate(blob, k, iterations=3)
            if ring.any() and float((rgb.max(2)[ring > 0] < 190).mean()) > 0.7:
                out |= cv2.dilate(blob, k, iterations=3) > 0
        return out

    def ray(self, o, rot):
        """World direction of the opening. rot columns: image right, image up, backwards."""
        d = rot @ np.array([(2 * o.u - 1) * self.tan, (1 - 2 * o.v) * self.tan, -1.0])
        return d / np.linalg.norm(d)


def evaluate(frames, seed=0, murky=0.0, finder=None, keep=0):
    """Compare with the simulator's depth image on random tip poses.

    Per frame: confidence, angle (deg) to the deepest 2 % of the picture, angle to the tube 25 mm
    ahead, and how deep the picture goes (mm). The tube is used for scoring only."""
    from .colon_lesions import Lesions
    from .sim import YTubeSim
    from .spotter import REACH, SIZE, PoseSampler, hide_robot, inspection_config, sample_view
    from .tip_camera import TipCamera
    rng = np.random.default_rng(seed)
    finder = finder or OpeningFinder()
    sim = YTubeSim(inspection_config())
    hide_robot(sim)
    cam = TipCamera(sim, SIZE, SIZE, fast=True, fog=True)
    cam.reach = REACH
    les, pose = Lesions(sim), PoseSampler(sim, cam)
    total = pose.ph.route_line('colon')[1][-1]
    deep = cam._small_renderer()
    deep.enable_depth_rendering()
    grid = (np.arange(SIZE) + 0.5) / SIZE
    rows, pics = [], []
    for k in range(frames):
        if k % 20 == 0:
            cam.view = sample_view(rng, murky)
            les.place(rng, cam.view.wall_rgba[:3])
        s = rng.uniform(0.02, total - 0.05)
        p, rot = pose(rng, s)
        img = cam.render(rng)
        cam._update(deep)
        z = np.minimum(deep.render(), REACH)
        far = z >= np.percentile(z, 98)
        v, u = np.nonzero(far)
        o = finder.find(img)
        got = finder.ray(o, rot)
        want = finder.ray(Opening(grid[u].mean(), grid[v].mean(), 1, 0), rot)
        s_cam, _ = pose.ph.project('colon', p)
        tube = pose.ph.point_at('colon', min(s_cam + 0.025, total))[0] - p
        deg = lambda a, b: math.degrees(math.acos(np.clip(a @ b / np.linalg.norm(b), -1, 1)))      # noqa: E731
        rows.append((o.confidence, deg(got, want), deg(got, tube), 1e3 * np.percentile(z, 98), o.exit))
        if k < keep:
            pics.append((img, o, grid[u].mean(), grid[v].mean()))
    deep.close()
    cam.close()
    sim.close()
    return np.array(rows), pics


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--frames', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--murky', type=float, default=0.0)
    a = ap.parse_args()
    r, _ = evaluate(a.frames, a.seed, a.murky)
    open_view = r[:, 3] > 30
    out = {}
    for name, m in (('all', slice(None)), ('confident', r[:, 0] >= 0.5), ('way ahead in view', open_view),
                    ('way ahead not in view', ~open_view)):
        q = r[m]
        if len(q):
            out[name] = dict(frames=len(q), confident=round(float((q[:, 0] >= 0.5).mean()), 3),
                             deg_to_deepest_median=round(float(np.median(q[:, 1])), 1),
                             deg_to_deepest_p90=round(float(np.percentile(q[:, 1], 90)), 1),
                             deg_to_tube_median=round(float(np.median(q[:, 2])), 1),
                             deg_to_tube_p90=round(float(np.percentile(q[:, 2], 90)), 1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
