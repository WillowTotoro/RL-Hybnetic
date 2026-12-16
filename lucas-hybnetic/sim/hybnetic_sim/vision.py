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
