"""Image-guided pose: run the repository's tip tracker on rendered camera frames."""
from __future__ import annotations

import sys
from dataclasses import replace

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


def empty_phantom_frame(sim):
    """Render the phantom with the tip and string hidden (the bench equivalent is one
    frame grabbed before the magnet goes in)."""
    m = sim.model
    hide = [g for g in range(m.ngeom) if m.geom_bodyid[g] > 0
            and m.body(m.geom_bodyid[g]).name.startswith('T')]
    saved = m.geom_rgba[hide, 3].copy()
    m.geom_rgba[hide, 3] = 0.0
    bg = sim.render()
    m.geom_rgba[hide, 3] = saved
    return bg


def tube_masks(sim, shape):
    """One uint8 mask per tube segment of the phantom, drawn along its centreline."""
    cal = sim.camera_calibration()
    s = cal['px_per_mm'] * 1000.0
    ph = sim.info['phantom']
    width = max(3, int(round(2 * ph.r_in * s)) + 2)
    masks = {}
    for name, line in ph.tubes.items():
        mask = np.zeros(shape, np.uint8)
        uv = np.column_stack([cal['origin_u'] - line[:, 2] * s, cal['origin_v'] + line[:, 0] * s])
        cv2.polylines(mask, [np.round(uv).astype(np.int32)], False, 255, width)
        masks[name] = mask
    return masks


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
        bg = empty_phantom_frame(sim)
        masks = tube_masks(sim, bg.shape[:2])
        return cls(bg, np.maximum.reduce(list(masks.values())), sim.camera_calibration(), **kw)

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


# Unit chromaticity directions (frame / background ratio, minus neutral grey) of the
# marker colours. Dividing by the empty-phantom frame cancels the tube's tint and the
# backlight's colour, so the same numbers hold through amber silicone or clear PVC.
_CUE_DIRECTIONS = {
    'red': (2.0, -1.0, -1.0),
    'green': (-1.0, 2.0, -1.0),
    'blue': (-1.0, -1.0, 2.0),
    'yellow': (1.0, 1.0, -2.0),
}


class ColourCueFinder:
    """Find the tip from a `TrackingCue`: colour pixels in the foreground, inside a region.

    A pixel matches when it differs from the empty phantom (foreground) and, after
    dividing by the empty phantom, its colour leans toward the cue colour by at least
    `min_chroma`. The 'dark' cue matches any foreground pixel darker than the
    background (an unmarked magnet). The largest matching blob wins.
    """

    def __init__(self, background_rgb, masks, routes, cal, diff_threshold=18,
                 min_chroma=0.03, min_area=4, max_area=400, region_margin_px=6, open_size=3):
        self.bg = cv2.GaussianBlur(background_rgb, (3, 3), 0).astype(np.float32) + 1.0
        self.masks = masks
        self.cal = cal
        self.diff_threshold = diff_threshold
        self.min_chroma = min_chroma
        self.min_area, self.max_area = min_area, max_area
        self._names = list(_CUE_DIRECTIONS)
        d = np.array([_CUE_DIRECTIONS[n] for n in self._names], np.float32)
        self._dirs = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_size, open_size))
        all_tubes = np.maximum.reduce(list(masks.values()))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * region_margin_px + 1,) * 2)
        self.regions = {'anywhere': all_tubes}
        for name, m in masks.items():
            self.regions[name] = cv2.dilate(m, k) & all_tubes
        for route, tubes in routes.items():
            # A route's region is its branch: the tubes after the shared entry tube.
            parts = tubes[1:] or tubes
            self.regions[route] = np.maximum.reduce([self.regions[t] for t in parts])

    @classmethod
    def for_sim(cls, sim, background=None, **kw):
        bg = empty_phantom_frame(sim) if background is None else background
        ph = sim.info['phantom']
        return cls(bg, tube_masks(sim, bg.shape[:2]), ph.routes, sim.camera_calibration(), **kw)

    def match_mask(self, frame_rgb, cue, near=None, radius=30):
        """uint8 mask of pixels inside the cue's region that match the cue colour.

        near: optional pixel (u, v); only pixels within `radius` of it are tested.
        """
        region = self.regions.get(cue.region, self.regions['anywhere'])
        if near is not None:
            u, v = int(round(near[0])), int(round(near[1]))
            window = np.zeros_like(region)
            window[max(0, v - radius):v + radius + 1, max(0, u - radius):u + radius + 1] = 255
            region = region & window
        idx = np.nonzero(region)
        f = cv2.GaussianBlur(frame_rgb, (3, 3), 0)[idx].astype(np.float32) + 1.0
        bg = self.bg[idx]
        ratio = f / bg
        fg = np.abs(f - bg).max(axis=1) > self.diff_threshold
        if cue.colour == 'dark':
            hit = fg & (ratio.mean(axis=1) < 1.0)
        else:
            # A pixel takes the colour it leans toward most, and only if it leans far enough.
            chroma = ratio / ratio.sum(axis=1, keepdims=True) - 1.0 / 3.0
            scores = chroma @ self._dirs.T
            want = self._names.index(cue.colour)
            hit = fg & (scores.argmax(axis=1) == want) & (scores[:, want] > self.min_chroma)
        out = np.zeros(region.shape, np.uint8)
        out[idx] = hit.astype(np.uint8) * 255
        # Opening drops the 1-2 px wide string and edge speckle; the tip survives.
        return cv2.morphologyEx(out, cv2.MORPH_OPEN, self.kernel)

    def find(self, frame_rgb, cue, near=None, radius=30):
        """Pixel centre (u, v) of the best matching blob, or None."""
        hit = self.match_mask(frame_rgb, cue, near, radius)
        n, _, stats, cents = cv2.connectedComponentsWithStats(hit)
        best = None
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            if self.min_area <= area <= self.max_area and (best is None or area > best[0]):
                best = (area, cents[i])
        return None if best is None else best[1]


class LanguageGuidedTracker:
    """A sentence picks the target; background subtraction follows it every frame.

    States:
      'idle'    no cue given yet; returns None.
      'search'  run the colour cue finder each frame until it finds the target.
      'track'   per-frame `MagnetBlobTracker`, seeded at the found position.
      'wait'    lost, and `auto_reacquire` is off: hold until the operator speaks.
    After `lost_frames` frames in a row without a fix, it drops back to 'search'
    with the same cue (or to 'wait'). `set_cue()` with a new sentence restarts the
    search at any time, which is how an operator corrects or re-points the tracker.
    """

    def __init__(self, blob_tracker, finder, regions, lost_frames=5, use_llm='auto',
                 parse=None, auto_reacquire=True, refine_radius=30, refine_min_px=3.0):
        from .language_cue import parse_cue

        self.blob = blob_tracker
        self.finder = finder
        self.region_names = tuple(regions)
        self.lost_frames = lost_frames
        self.auto_reacquire = auto_reacquire
        self.refine_radius = refine_radius
        self.refine_min_px = refine_min_px
        self.use_llm = use_llm
        self._parse = parse or parse_cue
        self.cue = None
        self.state = 'idle'
        self.misses = 0
        self.events = []          # (stamp, event, detail) log for the demo overlay and tests

    @classmethod
    def for_sim(cls, sim, **kw):
        bg = empty_phantom_frame(sim)
        masks = tube_masks(sim, bg.shape[:2])
        blob = MagnetBlobTracker(bg, np.maximum.reduce(list(masks.values())),
                                 sim.camera_calibration())
        ph = sim.info['phantom']
        finder = ColourCueFinder(bg, masks, ph.routes, sim.camera_calibration())
        return cls(blob, finder, [*ph.routes, *ph.tubes], **kw)

    def set_cue(self, text, stamp=None):
        """Parse an operator sentence and (re)start the search. Returns the cue."""
        self.cue = self._parse(text, self.region_names, use_llm=self.use_llm)
        self.state = 'search'
        self.misses = 0
        self.blob.reset()
        self.events.append((stamp, 'cue', self.cue))
        return self.cue

    def reset(self):
        self.blob.reset()
        self.state = 'search' if self.cue is not None else 'idle'
        self.misses = 0

    def _to_pose(self, c):
        cal = self.blob.cal
        sx = -1.0 if cal['flip_x'] else 1.0
        sz = -1.0 if cal['flip_z'] else 1.0
        x = sx * (c[1] - cal['origin_v']) / cal['px_per_mm'] / 1000.0
        z = sz * (c[0] - cal['origin_u']) / cal['px_per_mm'] / 1000.0
        return float(x), float(z), None

    def track(self, frame_rgb, stamp=None):
        """Return (x, z, None) in metres (T frame), or None while searching or lost."""
        if self.state in ('idle', 'wait'):
            return None
        if self.state == 'search':
            c = self.finder.find(frame_rgb, self.cue)
            if c is None:
                return None
            self.blob.last_px = np.asarray(c, float)
            self.state = 'track'
            self.misses = 0
            self.events.append((stamp, 'acquired', tuple(np.round(c, 1))))
            return self._to_pose(c)
        c, _ = self.blob.detect(frame_rgb)
        coloured = self.cue.colour != 'dark'
        if c is None and coloured and self.blob.last_px is not None:
            # No usable foreground blob (e.g. merged with a dark string): follow the
            # coloured feature near the last fix instead.
            c = self.finder.find(frame_rgb, replace(self.cue, region='anywhere'),
                                 near=self.blob.last_px, radius=int(self.blob.max_jump))
        elif c is not None and coloured:
            # If the foreground blob also covers a sleeve or string behind the magnet, its
            # centre drifts off the described feature (the LED or paint): report the
            # feature instead. When the two agree within a pixel or two, the blob centre
            # is the steadier of the two. The region is ignored here: once found, the
            # tip may leave the named region.
            c_cue = self.finder.find(frame_rgb, replace(self.cue, region='anywhere'),
                                     near=c, radius=self.refine_radius)
            if c_cue is not None and np.linalg.norm(c_cue - c) > self.refine_min_px:
                c = c_cue
        if c is None:
            self.misses += 1
            if self.misses >= self.lost_frames:
                self.state = 'search' if self.auto_reacquire else 'wait'
                self.blob.reset()
                self.events.append((stamp, 'lost', self.misses))
            return None
        self.misses = 0
        self.blob.last_px = np.asarray(c, float)
        return self._to_pose(c)
