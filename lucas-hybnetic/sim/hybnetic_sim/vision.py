"""Image-guided pose: run the repository's tip tracker on rendered camera frames."""
from __future__ import annotations

import sys

import cv2
import numpy as np

from .field_grid import REPO_SRC

_TRACKING = REPO_SRC / 'hybnetic_tracking'
if str(_TRACKING) not in sys.path:
    sys.path.insert(0, str(_TRACKING))

from hybnetic_tracking.tip_tracking import (  # noqa: E402
    TipAssociation, TipPoseSmoother, calibrated_tip_pose, detect_tip)


class SimTipTracker:
    """Same detector, calibration mapping and smoothing as the FLIR tip tracker."""

    def __init__(self, sim, detector_params=None, smooth=True):
        self.cal = sim.camera_calibration()
        self.params = dict(threshold=80, min_area=50.0, max_area=5000.0)
        self.params.update(detector_params or {})
        self.association = TipAssociation()
        self.smoother = TipPoseSmoother() if smooth else None
        self.last_detection = None

    def reset(self):
        self.association.reset()
        if self.smoother:
            self.smoother.reset()

    def track(self, frame_rgb, stamp):
        """Return (x, z, angle) in metres/radians (T frame), or None if the tip is lost."""
        bgr = cv2.cvtColor(np.ascontiguousarray(frame_rgb), cv2.COLOR_RGB2BGR)
        det, _, _ = detect_tip(bgr, association=self.association, stamp=stamp, **self.params)
        self.last_detection = det
        if det is None or det.marker is None:
            return None
        cal = self.cal
        pos, angle = calibrated_tip_pose(
            det.marker, det.direction, px_per_mm=cal['px_per_mm'],
            origin_u=cal['origin_u'], origin_v=cal['origin_v'],
            sign_x=-1.0 if cal['flip_x'] else 1.0, sign_z=-1.0 if cal['flip_z'] else 1.0,
            y_mm=0.0)
        if self.smoother:
            xz, angle = self.smoother.update(np.array([pos[0], pos[2]]), angle, stamp)
            return float(xz[0]), float(xz[1]), float(angle)
        return float(pos[0]), float(pos[2]), float(angle)


class MagnetBlobTracker:
    """Find a bare magnet seen through a translucent tube by background subtraction.

    The phantom and camera are static, so a frame of the empty phantom is the
    background. Each frame is differenced against it, restricted to a mask of the
    tube corridor, and the blob nearest the last position is taken as the magnet.
    The magnet's axis is not measured (a 4x5 mm blob has no reliable long axis);
    in a 5 mm bore it lies along the tube, so the controller uses the route tangent.
    This works on bench video the same way: grab one frame before inserting the magnet.
    """

    def __init__(self, background_rgb, tube_mask, cal, threshold=18, min_area=4,
                 max_area=400, max_jump_px=40, open_size=2):
        self.bg = cv2.GaussianBlur(background_rgb.astype(np.int16), (3, 3), 0)
        self.mask = tube_mask
        self.cal = cal
        self.threshold = threshold
        self.min_area, self.max_area = min_area, max_area
        self.max_jump = max_jump_px
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_size, open_size))
        self.last_px = None

    @classmethod
    def for_sim(cls, sim, **kw):
        """Background = render with the tip and string hidden; mask = tube corridor."""
        m = sim.model
        hide = [g for g in range(m.ngeom) if m.geom_bodyid[g] > 0
                and m.body(m.geom_bodyid[g]).name.startswith('T')]
        saved = m.geom_rgba[hide, 3].copy()
        m.geom_rgba[hide, 3] = 0.0
        bg = sim.render()
        m.geom_rgba[hide, 3] = saved
        cal = sim.camera_calibration()
        mask = np.zeros(bg.shape[:2], np.uint8)
        s = cal['px_per_mm'] * 1000.0
        width = max(3, int(round(2 * sim.info['phantom'].r_in * s)) + 2)
        for line in sim.info['phantom'].tubes.values():
            uv = np.column_stack([cal['origin_u'] - line[:, 2] * s, cal['origin_v'] + line[:, 0] * s])
            cv2.polylines(mask, [np.round(uv).astype(np.int32)], False, 255, width)
        return cls(bg, mask, cal, **kw)

    def reset(self):
        self.last_px = None

    def detect(self, frame_rgb):
        f = cv2.GaussianBlur(frame_rgb.astype(np.int16), (3, 3), 0)
        diff = np.abs(f - self.bg).max(axis=2).astype(np.uint8)
        _, fg = cv2.threshold(diff, self.threshold, 255, cv2.THRESH_BINARY)
        fg &= self.mask
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.kernel)
        n, _, stats, cents = cv2.connectedComponentsWithStats(fg)
        best = None
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            if not self.min_area <= area <= self.max_area:
                continue
            c = cents[i]
            # Prefer the largest blob on acquisition, then the one nearest the last fix.
            score = -area if self.last_px is None else np.linalg.norm(c - self.last_px)
            if self.last_px is not None and score > self.max_jump:
                continue
            if best is None or score < best[0]:
                best = (score, c)
        return None if best is None else best[1], fg

    def track(self, frame_rgb, stamp=None):
        """Return (x, z, None) in metres (T frame), or None if the magnet is not found."""
        c, _ = self.detect(frame_rgb)
        if c is None:
            return None
        self.last_px = c
        cal = self.cal
        sx = -1.0 if cal['flip_x'] else 1.0
        sz = -1.0 if cal['flip_z'] else 1.0
        x = sx * (c[1] - cal['origin_v']) / cal['px_per_mm'] / 1000.0
        z = sz * (c[0] - cal['origin_u']) / cal['px_per_mm'] / 1000.0
        return float(x), float(z), None
