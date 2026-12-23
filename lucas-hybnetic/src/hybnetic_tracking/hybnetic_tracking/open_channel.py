"""Track a bare magnet from above in one open half of Willow's silicone colon.

The camera sees one cast half lying flat, channel side up. Everything here is in the frame of
`hybnetic_sim.colon.ColonPhantom` (one piece, no offset or rotation), in millimetres:

* X, Z in the plane of the cast, centreline X = +-38 sin(2 pi Z / 210), Z from -112 to 112
* Y up, 0 on the flat face of the cast, which is the axis of the closed tube

`fit_camera` finds where the camera is from the pin holes and the outline of the cast.
`detect_magnet` finds the magnet in a frame, `locate` puts it in millimetres, and
`OpenChannelTracker` does both for each frame of a fixed camera.

No ROS and no simulator needed: numpy, OpenCV and scipy only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math

import cv2
import numpy as np
from scipy.optimize import least_squares

AMPLITUDE = 38.0
PERIOD = 210.0
HALF_LENGTH = 112.0
BORE_RADIUS = 12.0
CAST_HALF_WIDTH = 24.0
CAST_THICKNESS = 22.0

# Pin holes (X, Z) with the half that has the smooth gutter on its floor lying channel up
# (`phantom.half1_up = false`, the sim's default). Measured on the mould STL.
_HOLES_GUTTER = {
    'a': (-6.5, -86.1), 'b': (48.6, -79.8), 'c': (47.9, -24.0),
    'd': (-7.3, -18.3), 'e': (-11.8, 37.0), 'f': (-50.2, 76.9)}


def holes(half='gutter'):
    """Name -> (X, Z) of the six pin holes. half: 'gutter', or 'ridged' (folds across its floor)."""
    if half not in ('gutter', 'ridged'):
        raise ValueError("half must be 'gutter' or 'ridged'")
    s = 1.0 if half == 'gutter' else -1.0
    return {k: (s * x, z) for k, (x, z) in _HOLES_GUTTER.items()}


def centreline(z, half='gutter'):
    s = -1.0 if half == 'gutter' else 1.0
    return s * AMPLITUDE * np.sin(2 * math.pi * np.asarray(z, float) / PERIOD)


def _edge(offset, half, step=2.0):
    """(N, 2) points `offset` mm to the side of the centreline, and unit normals pointing away."""
    z = np.arange(-HALF_LENGTH - 30, HALF_LENGTH + 30, 0.25)
    x = centreline(z, half)
    n = np.column_stack([np.ones_like(z), -np.gradient(x, z)])
    n *= math.copysign(1.0, offset) / np.linalg.norm(n, axis=1)[:, None]
    p = np.column_stack([x, z]) + abs(offset) * n
    keep = np.abs(p[:, 1]) <= HALF_LENGTH
    p, n = p[keep], n[keep]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    i = np.searchsorted(s, np.arange(0, s[-1], step))
    return p[i], n[i]


def channel_polygon(half='gutter', shrink=0.0):
    a, _ = _edge(BORE_RADIUS - shrink, half)
    b, _ = _edge(-(BORE_RADIUS - shrink), half)
    return np.vstack([a, b[::-1]])


# -------------------------------------------------------------------------------- camera
@dataclass
class CameraFit:
    """Pinhole camera fixed over the phantom. Pixels = K (R p + t), p in phantom mm."""

    focal: float
    centre: tuple
    rvec: np.ndarray
    tvec: np.ndarray
    half: str = 'gutter'
    quality: dict = field(default_factory=dict)

    @property
    def R(self):
        return cv2.Rodrigues(np.asarray(self.rvec, float))[0]

    @property
    def position(self):
        """Camera position in phantom mm."""
        return -self.R.T @ np.asarray(self.tvec, float)

    def project(self, p):
        q = np.atleast_2d(np.asarray(p, float)) @ self.R.T + self.tvec
        return self.focal * q[:, :2] / q[:, 2:] + np.asarray(self.centre, float)

    def ray(self, uv):
        d = np.append((np.asarray(uv, float) - self.centre) / self.focal, 1.0) @ self.R
        return self.position, d / np.linalg.norm(d)

    def on_height(self, uv, y):
        """Phantom point seen at pixel uv, if it lies at height y."""
        o, d = self.ray(uv)
        return o + d * (y - o[1]) / d[1]

    def save(self, path):
        with open(path, 'w') as f:
            json.dump({'focal': self.focal, 'centre': list(map(float, self.centre)),
                       'rvec': list(map(float, self.rvec)), 'tvec': list(map(float, self.tvec)),
                       'half': self.half, 'quality': self.quality}, f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        return cls(d['focal'], tuple(d['centre']), np.array(d['rvec']), np.array(d['tvec']),
                   d['half'], d.get('quality', {}))


def _face(points):
    p = np.asarray(points, float)
    return np.column_stack([p[:, 0], np.zeros(len(p)), p[:, 1]])


def _start(world, uv, focal, centre, tilt, towards):
    """Camera looking at the holes from `tilt` rad off vertical, on the side `towards` (rad)."""
    w = world[:, [0, 2]] - world[:, [0, 2]].mean(0)
    c = uv - uv.mean(0)
    # Seen from above, X right and Z down is a proper rotation of the picture.
    zc = np.sum((w[:, 0] - 1j * w[:, 1]) * (c[:, 0] + 1j * c[:, 1]))
    scale = abs(zc) / np.sum(w ** 2)
    a = np.angle(zc)
    R = np.array([[math.cos(a), 0, -math.sin(a)], [math.sin(a), 0, math.cos(a)], [0, -1, 0]])
    axis = np.array([-math.sin(towards), math.cos(towards), 0.0]) * tilt
    R = cv2.Rodrigues(axis)[0] @ R
    depth = focal / scale
    t = np.append((uv.mean(0) - centre) / focal * depth, depth) - R @ world.mean(0)
    return np.r_[cv2.Rodrigues(R)[0].ravel(), t, math.log(focal)]


def _silhouette(cam, half):
    """Outline of the cast in the picture: the top edge, or the bottom one where the side shows."""
    pts, ns = [], []
    for off in (CAST_HALF_WIDTH, -CAST_HALF_WIDTH):
        p, n = _edge(off, half)
        top = _face(p)
        bottom = top - [0, CAST_THICKNESS, 0]
        u = cam.project(top)
        d = cam.project(top + np.column_stack([n[:, 0], np.zeros(len(n)), n[:, 1]])) - u
        d /= np.linalg.norm(d, axis=1)[:, None]
        side = np.sum((cam.project(bottom) - u) * d, axis=1) > 0
        pts.append(np.where(side[:, None], bottom, top))
        ns.append(d)
    return np.vstack(pts), np.vstack(ns)


def _find_edges(lab, uv, normal, reach):
    """Strongest colour step within +-reach px along each normal: offset, strength."""
    t = np.arange(-reach - 6, reach + 7)
    mx = (uv[:, :1] + normal[:, :1] * t).astype(np.float32)
    my = (uv[:, 1:] + normal[:, 1:] * t).astype(np.float32)
    h, w = lab.shape[:2]
    inside = (mx > 0) & (mx < w - 1) & (my > 0) & (my < h - 1)
    prof = cv2.remap(lab, mx, my, cv2.INTER_LINEAR).astype(float)
    c = np.cumsum(np.pad(prof, ((0, 0), (1, 0), (0, 0))), axis=1)
    k = 6
    i = np.arange(k, len(t) - k)
    step = np.linalg.norm((c[:, i + k] - c[:, i]) - (c[:, i] - c[:, i - k]), axis=2) / k
    best = step.argmax(1)
    ok = inside.all(1)
    return t[i][best], np.where(ok, step.max(1), 0.0)


def fit_camera(frame, clicked, *, half='gutter', focal=None, use_outline=True, min_step=6.0):
    """Fit the camera to a frame.

    clicked: hole name -> (u, v) pixel of the hole's rim centre; at least two.
    focal: focal length in pixels if known. Otherwise it is fitted too, which only works when the
    camera is tilted and leaves the camera height uncertain; calibrate it on the bench.
    """
    known = holes(half)
    if len(clicked) < 2 or set(clicked) - set(known):
        raise ValueError(f'Need at least two holes named from {sorted(known)}')
    if not use_outline and len(clicked) < 4:
        raise ValueError('Without the outline at least four holes are needed')
    h, w = frame.shape[:2]
    centre = (w / 2.0, h / 2.0)
    world = _face([known[k] for k in clicked])
    uv = np.array([clicked[k] for k in clicked], float)
    f0 = focal or 1.2 * max(h, w)
    # Weak belief in an ordinary lens, so that an untilted view cannot run away.
    f_sd = 0.002 if focal else 0.35

    def cam(q):
        return CameraFit(math.exp(q[6]), centre, q[:3], q[3:6], half)

    def solve(x, pts, target, normal, loss_px):
        def res(q):
            c = cam(q)
            r = [((c.project(world) - uv) / 2.0).ravel(), [(q[6] - math.log(f0)) / f_sd]]
            if len(pts):
                e = np.sum((c.project(pts) - target) * normal, axis=1) / loss_px
                # Soft-l1, scaled so all outline points together weigh like a handful of holes.
                e = np.sign(e) * np.sqrt(2 * (np.sqrt(1 + e ** 2) - 1))
                r.append(e * math.sqrt(20.0 / len(e)))
            return np.concatenate(r)
        return least_squares(res, x, x_scale=np.r_[.01, .01, .01, 1, 1, 5, .02], max_nfev=60).x

    quality = {'holes_used': sorted(clicked)}
    starts = [_start(world, uv, f0, centre, t, k * math.pi / 4)
              for t in np.radians([0, 12, 25, 38]) for k in range(8 if t else 1)]
    nothing = (np.empty((0, 3)), None, None, 3.0)
    if use_outline:
        lab = cv2.cvtColor(cv2.GaussianBlur(frame, (0, 0), 2), cv2.COLOR_BGR2LAB)
        size = max(h, w)

        def edges(x, reach):
            c = cam(x)
            pts, normal = _silhouette(c, half)
            here = c.project(pts)
            off, strength = _find_edges(lab, here, normal, int(reach * size))
            return pts, here, normal, off, strength > min_step

        def misfit(x):
            reach = 0.02
            _, here, _, off, ok = edges(x, reach)
            seen = np.all((here > 0) & (here < (w, h)), axis=1)
            miss = np.where(ok, np.abs(off), reach * size)[seen]
            return miss.mean() if seen.sum() >= 20 else np.inf

        def refine(x, reaches):
            for reach in reaches:
                pts, here, normal, off, ok = edges(x, reach)
                if ok.sum() < 20:
                    break
                x = solve(x, pts[ok], (here + normal * off[:, None])[ok], normal[ok], 3.0)
            return x
        # The outline fit only works from nearby, so try several viewing directions.
        tries = sorted((refine(x, (0.06, 0.04, 0.03)) for x in starts), key=misfit)[:4]
        x = min((refine(x, (0.03, 0.02, 0.012, 0.012, 0.008, 0.008)) for x in tries), key=misfit)
        quality['outline_misfit_px'] = round(float(misfit(x)), 1)
        _, _, _, off, ok = edges(x, 0.012)
        if ok.sum() < 20:
            raise RuntimeError('Outline of the cast not found: check the hole names')
        quality['outline_points'] = int(ok.sum())
        quality['outline_median_px'] = float(np.median(np.abs(off[ok])))
    else:
        fits = [solve(x, *nothing) for x in starts[:9]]
        x = min(fits, key=lambda q: np.sum((cam(q).project(world) - uv) ** 2))
    out = cam(x)
    quality['hole_error_px'] = {k: round(float(e), 1) for k, e in
                                zip(clicked, np.linalg.norm(out.project(world) - uv, axis=1))}
    out.quality = quality
    return out


# -------------------------------------------------------------------------------- magnet
@dataclass
class Magnet:
    """One detection. Position is the magnet's centre in phantom mm."""

    position: np.ndarray        # X, Y, Z in mm; Y is assumed from resting on the bore, not measured
    direction: np.ndarray       # unit (X, Z), nose first (away from the string) if `directed`
    directed: bool              # False: the string end was not seen, so nose and tail may be swapped
    pixel: np.ndarray
    size_mm: tuple              # length, width as seen
    along_mm: float             # distance along the channel's centreline from its -Z end
    lift_shift_mm: float        # sideways error if it actually sits 4 mm higher, on a fold

    @property
    def angle(self):
        """0 along +Z, +90 deg along +X, like the FLIR tip pose."""
        return math.atan2(self.direction[0], self.direction[1])

    @property
    def sim_position(self):
        """Metres, as `sim.tip_pos()` gives them for one piece without offset or rotation."""
        return self.position / 1000.0


class TopView:
    """Turns frames into a view from straight above at the magnet's height, a fixed number of
    pixels per mm. Columns are Z, rows are -X, which is how the cast looks from above."""

    def __init__(self, camera, magnet=(5.0, 4.0), px_per_mm=8.0):
        self.camera, self.scale = camera, px_per_mm
        self.length, self.diameter = magnet
        self.rho = BORE_RADIUS - self.diameter / 2          # magnet centre when lying on the wall
        self.x_max = AMPLITUDE + BORE_RADIUS + 4.0
        rows, cols = int(2 * self.x_max * px_per_mm), int(2 * HALF_LENGTH * px_per_mm)
        z = -HALF_LENGTH + (np.arange(cols) + 0.5) / px_per_mm
        x = self.x_max - (np.arange(rows) + 0.5) / px_per_mm
        X, Z = np.meshgrid(x, z, indexing='ij')
        P = np.column_stack([X.ravel(), np.full(X.size, -self.rho), Z.ravel()])
        uv = camera.project(P).astype(np.float32).reshape(rows, cols, 2)
        self.map1, self.map2 = cv2.convertMaps(uv[..., 0], uv[..., 1], cv2.CV_16SC2)
        line = np.arange(-HALF_LENGTH, HALF_LENGTH, 0.1)
        self.line = np.column_stack([centreline(line, camera.half), line])
        self.arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.line, axis=0), axis=1))]
        # Search only the channel, a little in from its edge where shadows are dark.
        self.channel = np.zeros((rows, cols), np.uint8)
        poly = np.array([self.to_px(p) for p in channel_polygon(camera.half, 0.5)])
        cv2.fillPoly(self.channel, [np.round(poly).astype(np.int32)], 255)

    def to_px(self, xz):
        return np.array([(xz[1] + HALF_LENGTH) * self.scale - 0.5,
                         (self.x_max - xz[0]) * self.scale - 0.5])

    def to_xz(self, px):
        return np.array([self.x_max - (px[1] + 0.5) / self.scale,
                         (px[0] + 0.5) / self.scale - HALF_LENGTH])

    def view(self, frame, window=None):
        r0, r1, c0, c1 = window or (0, self.map1.shape[0], 0, self.map1.shape[1])
        return cv2.remap(frame, self.map1[r0:r1, c0:c1], self.map2[r0:r1, c0:c1],
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def nearest(self, xz):
        """Distance from the centreline and distance along it."""
        d = np.linalg.norm(self.line - xz, axis=1)
        i = d.argmin()
        return float(d[i]), float(self.arc[i])

    def locate(self, pixel):
        """Phantom position of a magnet resting on the bore wall and seen at `pixel`."""
        y = -self.rho
        for _ in range(30):
            p = self.camera.on_height(pixel, y)
            off, along = self.nearest(p[[0, 2]])
            y += 0.5 * (-math.sqrt(max(self.rho ** 2 - off ** 2, 0.0)) - y)
        return self.camera.on_height(pixel, y), along

    def detect(self, frame, near=None, reach=None, min_contrast=0.12):
        """Best magnet-like blob, or None. near: (X, Z) mm to search within `reach` mm of.
        min_contrast: how much darker than the silicone around it, as a fraction."""
        rows, cols = self.channel.shape
        s = self.scale
        window = (0, rows, 0, cols)
        if near is not None:
            u, v = self.to_px(near)
            m = (reach + 2.5 * self.length) * s
            window = (max(int(v - m), 0), min(int(v + m), rows),
                      max(int(u - m), 0), min(int(u + m), cols))
            if window[1] - window[0] < 3 * s or window[3] - window[2] < 3 * s:
                return None
        img = self.view(frame, window)
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        channel = self.channel[window[0]:window[1], window[2]:window[3]]
        # Local brightness of the silicone, from a small copy: a median ignores the magnet.
        small = cv2.resize(gray, None, fx=2 / s, fy=2 / s, interpolation=cv2.INTER_AREA)
        k = int(1.8 * self.length * 2) | 1
        back = cv2.resize(cv2.medianBlur(small, k), gray.shape[::-1])
        dark = ((gray < (1.0 - min_contrast) * back) & (channel > 0)).astype(np.uint8)

        def disc(mm):
            n = max(int(round(mm * s)), 1) | 1
            return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
        # Closing fills the bright reflection along the metal; opening drops the string.
        # A wide reflection needs the larger closing, which also blunts the outline a little.
        expected = self.length * self.diameter
        blobs = []
        for size in (0.35, 0.5):
            filled = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, disc(size * self.diameter))
            contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(filled, contours, -1, 1, -1)
            body = cv2.morphologyEx(filled, cv2.MORPH_OPEN, disc(0.4 * self.diameter))
            blobs += cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        best, best_score = None, 0.0
        for c in blobs:
            if not 0.4 * expected < cv2.contourArea(c) / s ** 2 < 2.5 * expected:
                continue
            mask = np.zeros_like(gray)
            cv2.drawContours(mask, [c], -1, 1, -1)
            px = np.argwhere(mask > 0)[:, ::-1].astype(np.float32)
            centre, axis, length, width, directed = self._fit_cylinder(px)
            size = length * width
            if not 0.5 * expected < size < 1.8 * expected or length > 1.6 * self.length:
                continue
            # Metal is dark at the rim and may shine brighter than the silicone inside it.
            contrast = float(np.mean(np.abs(1.0 - gray[mask > 0] / np.maximum(back[mask > 0], 1.0))))
            score = min(size / expected, expected / size) * np.clip(contrast / 0.2, 0.0, 1.0)
            if near is not None:
                here = self.to_xz(centre + [window[2], window[0]])
                if np.linalg.norm(here - near) > reach:
                    continue
            if score > best_score:
                best, best_score = (centre, axis, length, width, directed), score
        if best is None or best_score < 0.2:
            return None
        centre, axis, length, width, directed = best
        centre = centre + [window[2], window[0]]
        xz = self.to_xz(centre)
        pixel = self.camera.project([[xz[0], -self.rho, xz[1]]])[0]
        position, dist = self.locate(pixel)
        lifted = self.camera.on_height(pixel, position[1] + 4.0)
        return Magnet(position, np.array([-axis[1], axis[0]]), directed, pixel, (length, width),
                      dist, float(np.linalg.norm((lifted - position)[[0, 2]])))


    def _fit_cylinder(self, px):
        """Rectangle of the magnet alone from the pixels of a blob that may include the crimp
        joining the string. Returns centre, axis (nose first if directed), length, width, directed."""
        s = self.scale
        box, start = px, None
        for _ in range(3):
            _, (a, b), deg = cv2.minAreaRect(box)
            th = math.radians(deg)
            axes = [np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])]
            # With the crimp the blob is long along the magnet. On later rounds keep that side,
            # because the magnet alone is nearly square.
            axis = axes[0 if a >= b else 1] if start is None else max(axes, key=lambda v: abs(v @ start))
            start = axis if start is None else start
            along = px @ axis
            bins = np.floor(along - along.min()).astype(int)
            wide = np.bincount(bins)                        # blob width at each step along the axis
            keep = wide > 0.7 * np.percentile(wide, 85)
            i = np.flatnonzero(keep)
            inside = (bins >= i[0]) & (bins <= i[-1])
            box = px[inside]
        (cu, cv), (a, b), deg = cv2.minAreaRect(box)
        th = math.radians(deg)
        axes = [(np.array([math.cos(th), math.sin(th)]), a, b), (np.array([-math.sin(th), math.cos(th)]), b, a)]
        axis, length, width = max(axes, key=lambda v: abs(v[0] @ start))
        centre = np.array([cu, cv])
        rest = (px[~inside] - centre) @ axis / s
        plus, minus = np.sum(rest > 0) / s ** 2, np.sum(rest < 0) / s ** 2
        directed = bool(max(plus, minus) > 0.6 and max(plus, minus) > 2 * min(plus, minus))
        if directed and plus > minus:
            axis = -axis
        return centre, axis, (length + 1) / s, (width + 1) / s, directed


class OpenChannelTracker:
    """Follows the magnet from frame to frame with a camera and cast that do not move.

    Looks near the last position first. Returns None when the magnet is not seen; it never
    guesses a position. After `reset_gap` seconds unseen it searches the whole channel again.
    """

    def __init__(self, camera, magnet=(5.0, 4.0), max_speed=150.0, reset_gap=0.5, **detect):
        self.top = TopView(camera, magnet)
        self.max_speed, self.reset_gap, self.options = max_speed, reset_gap, detect
        self.last, self.stamp = None, None

    def update(self, frame, stamp):
        near = reach = None
        if self.last is not None and 0 <= stamp - self.stamp <= self.reset_gap:
            near = self.top.to_xz(self._view_px(self.last))
            reach = 4.0 + self.max_speed * (stamp - self.stamp)
        found = self.top.detect(frame, near, reach, **self.options)
        if found is None:
            return None
        if not found.directed and near is not None and found.direction @ self.last.direction < 0:
            found.direction = -found.direction
        self.last, self.stamp = found, stamp
        return found

    def _view_px(self, magnet):
        p = self.top.camera.on_height(magnet.pixel, -self.top.rho)
        return self.top.to_px(p[[0, 2]])


# -------------------------------------------------------------------------------- pictures
def draw_model(frame, camera, magnet=None, thickness=None):
    """Copy of the frame with the cast's edges, holes and the magnet drawn on it."""
    out = frame.copy()
    t = thickness or max(1, round(max(frame.shape[:2]) / 900))
    for off, colour in ((24, (40, 40, 230)), (-24, (40, 40, 230)), (12, (220, 120, 0)), (-12, (220, 120, 0))):
        p, _ = _edge(off, camera.half)
        cv2.polylines(out, [np.round(camera.project(_face(p))).astype(np.int32)], False, colour, t, cv2.LINE_AA)
    for name, xz in holes(camera.half).items():
        a = np.linspace(0, 2 * math.pi, 40)
        ring = _face(np.asarray(xz) + 2.0 * np.column_stack([np.cos(a), np.sin(a)]))
        uv = np.round(camera.project(ring)).astype(np.int32)
        cv2.polylines(out, [uv], True, (0, 170, 0), t, cv2.LINE_AA)
        cv2.putText(out, name, tuple(int(v) for v in uv[0] + [2 * t, -2 * t]), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5 * t, (0, 130, 0), t, cv2.LINE_AA)
    if magnet is not None:
        tip = magnet.position + 8.0 * np.array([magnet.direction[0], 0, magnet.direction[1]])
        a, b = np.round(camera.project([magnet.position, tip])).astype(int).tolist()
        cv2.arrowedLine(out, a, b, (200, 0, 200), 2 * t, cv2.LINE_AA, tipLength=0.3)
        cv2.circle(out, a, 3 * t, (200, 0, 200), -1, cv2.LINE_AA)
    return out


def _parse_holes(text):
    out = {}
    for part in text.split():
        name, uv = part.split(':')
        u, v = uv.split(',')
        out[name] = (float(u), float(v))
    return out


def main(argv=None):
    import argparse
    import csv
    ap = argparse.ArgumentParser(description='Track the magnet in an open half of the colon phantom')
    ap.add_argument('source', help='photo or video')
    ap.add_argument('--holes', help="clicked holes, e.g. 'd:1355,892 e:1332,1476 f:912,1981'")
    ap.add_argument('--camera', help='camera file saved earlier; use instead of --holes')
    ap.add_argument('--save-camera')
    ap.add_argument('--half', default='gutter', choices=('gutter', 'ridged'))
    ap.add_argument('--focal', type=float, help='focal length in pixels, if known')
    ap.add_argument('--magnet', type=float, nargs=2, default=(5.0, 4.0), metavar=('LENGTH', 'DIAMETER'))
    ap.add_argument('--out', help='annotated photo or video')
    ap.add_argument('--csv', help='positions, one row per frame')
    a = ap.parse_args(argv)
    if bool(a.holes) == bool(a.camera):
        ap.error('give either --holes or --camera')
    frame = cv2.imread(a.source)
    video = None
    if frame is None:
        video = cv2.VideoCapture(a.source)
        ok, frame = video.read()
        if not ok:
            ap.error(f'cannot read {a.source}')
    if a.camera:
        camera = CameraFit.load(a.camera)
    else:
        camera = fit_camera(frame, _parse_holes(a.holes), half=a.half, focal=a.focal)
        print('camera fit:', json.dumps(camera.quality))
    if a.save_camera:
        camera.save(a.save_camera)
    tracker = OpenChannelTracker(camera, tuple(a.magnet))
    fps = (video.get(cv2.CAP_PROP_FPS) or 30.0) if video else 30.0
    writer, rows, n = None, [], 0
    while frame is not None:
        m = tracker.update(frame, n / fps)
        rows.append([n, round(n / fps, 4)] + ([''] * 6 if m is None else [
            *np.round(m.position, 2), round(math.degrees(m.angle), 1), int(m.directed), round(m.along_mm, 1)]))
        if video is None:
            if m is None:
                print('magnet not found')
            else:
                print(f'magnet: X {m.position[0]:.1f}  Y {m.position[1]:.1f} (assumed)  Z {m.position[2]:.1f} mm, '
                      f'{m.along_mm:.0f} mm along the channel, seen as {m.size_mm[0]:.1f} x {m.size_mm[1]:.1f} mm, '
                      f'angle {math.degrees(m.angle):.0f} deg{"" if m.directed else " (or opposite)"}')
        if a.out:
            pic = draw_model(frame, camera, m)
            if video is None:
                cv2.imwrite(a.out, pic)
            else:
                writer = writer or cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*'mp4v'), fps, pic.shape[1::-1])
                writer.write(pic)
        n += 1
        frame = video.read()[1] if video else None
    if writer:
        writer.release()
    if a.csv:
        with open(a.csv, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['frame', 'time_s', 'x_mm', 'y_mm_assumed', 'z_mm', 'angle_deg', 'directed', 'along_mm'])
            w.writerows(rows)
    if video:
        print(f'{sum(r[2] != "" for r in rows)} of {n} frames with the magnet')


if __name__ == '__main__':
    main()
