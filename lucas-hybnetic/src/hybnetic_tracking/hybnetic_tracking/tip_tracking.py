"""Detect a dark elongated body with a coloured marker at its magnet end."""
from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass
class TipDetection:
    """Full image or ROI pixel coordinates, depending on the input frame."""

    centre: np.ndarray
    marker: np.ndarray | None
    direction: np.ndarray
    box: np.ndarray
    marker_observed: bool = True
    marker_age: float = 0.0


def detect_tip(frame, *, threshold=80, min_area=50.0, max_area=5000.0,
               marker_h_low=170, marker_h_high=10, marker_s_min=60,
               marker_v_min=25, marker_min_area=5.0, marker_max_area=2000.0,
               body_open_size=5, marker_gap=30.0, association=None, stamp=None,
               offset=(0, 0)):
    """Return one unambiguous body/marker pair and diagnostic binary masks.

    The long body axis is signed toward the marker. Reject markers beside the
    middle of the body, distant markers, near-square bodies, and multiple pairs.
    Opening removes thin tether/edge connections; colour pixels are excluded
    from the dark body so the coloured tip does not contribute to the body axis.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lo = (marker_h_low, marker_s_min, marker_v_min)
    hi = (marker_h_high, 255, 255)
    if marker_h_low <= marker_h_high:
        marker_mask = cv2.inRange(hsv, lo, hi)
    else:  # Hue wrap allows red tape, e.g. low=170, high=10.
        marker_mask = cv2.bitwise_or(
            cv2.inRange(hsv, (0, marker_s_min, marker_v_min), hi),
            cv2.inRange(hsv, lo, (179, 255, 255)))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, body_mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
    body_mask[marker_mask != 0] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (body_open_size, body_open_size))
    body_mask = cv2.morphologyEx(body_mask, cv2.MORPH_OPEN, kernel)
    bodies, _ = cv2.findContours(body_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    markers, _ = cv2.findContours(marker_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    centres = []
    for contour in markers:
        area = cv2.contourArea(contour)
        if not marker_min_area <= area <= marker_max_area or area <= 0:
            continue
        m = cv2.moments(contour)
        centres.append(np.array([m['m10'] / m['m00'], m['m01'] / m['m00']]))
    pairs = []
    body_candidates = []
    for contour in bodies:
        area = cv2.contourArea(contour)
        if not min_area <= area <= max_area or len(contour) < 3:
            continue
        rect = cv2.minAreaRect(contour)
        centre, (rw, rh), degrees = rect
        length, width = max(rw, rh), min(rw, rh)
        if width <= 0 or length < 1.3 * width or area < 0.55 * length * width:
            continue
        # Principal axis of the filled black region: use all its area, not
        # just the extreme points that determine minAreaRect's angle.
        # The coloured marker never participates in this orientation fit.
        moments = cv2.moments(contour)
        theta = 0.5 * math.atan2(2.0 * moments['mu11'],
                                 moments['mu20'] - moments['mu02'])
        axis = np.array([math.cos(theta), math.sin(theta)])
        centre = np.array([moments['m10'] / moments['m00'],
                           moments['m01'] / moments['m00']])
        box = cv2.boxPoints(rect)
        body_candidates.append(TipDetection(centre, None, axis, box, False))
        for marker in centres:
            delta = marker - centre
            along = float(np.dot(delta, axis))
            across = abs(float(delta[0] * axis[1] - delta[1] * axis[0]))
            if (0.3 * length <= abs(along) <= length / 2.0 + marker_gap
                    and across <= 0.65 * width):
                direction = axis if along > 0 else -axis
                pairs.append(TipDetection(centre, marker, direction, box))
    if association is None:
        detection = pairs[0] if len(pairs) == 1 else None
    else:
        # Track in full-frame coordinates so ROI slider changes do not look
        # like device motion. The caller still receives ROI coordinates.
        shift = np.asarray(offset)
        detection = association.select(
            [_shift_detection(d, shift) for d in pairs],
            [_shift_detection(d, shift) for d in body_candidates], stamp)
        if detection is not None:
            detection = _shift_detection(detection, -shift)
    return detection, body_mask, marker_mask


def _shift_detection(detection, offset):
    return TipDetection(
        detection.centre + offset,
        None if detection.marker is None else detection.marker + offset,
        detection.direction.copy(), detection.box + offset,
        detection.marker_observed, detection.marker_age)


class TipAssociation:
    """Associate one body over time and bridge a brief loss of its end marker.

    Continuations require a new, unique matching black-body detection. They
    never refresh the last marker timestamp, and never extrapolate a lost body.
    """

    def __init__(self, marker_grace=0.15, max_jump=40.0, reset_gap=0.2):
        self.marker_grace = marker_grace
        self.max_jump = max_jump
        self.reset_gap = reset_gap
        self.reset()

    def reset(self):
        self._previous = None
        self._body_stamp = None
        self._marker_stamp = None
        self._marker_offset = None

    def _matches(self, candidate):
        previous = self._previous
        area = abs(cv2.contourArea(previous.box.astype(np.float32)))
        candidate_area = abs(cv2.contourArea(candidate.box.astype(np.float32)))
        return (np.linalg.norm(candidate.centre - previous.centre) <= self.max_jump
                and abs(float(candidate.direction @ previous.direction)) >= math.cos(math.pi / 4)
                and area > 0 and 0.5 <= candidate_area / area <= 2.0)

    def select(self, pairs, bodies, stamp):
        if stamp is None or not math.isfinite(stamp):
            raise ValueError('Association requires a finite timestamp')
        if self._body_stamp is not None and not 0 < stamp - self._body_stamp <= self.reset_gap:
            self.reset()
        if self._previous is None:
            if len(pairs) != 1:
                return None
            selected = pairs[0]
        else:
            nearby_pairs = [p for p in pairs if self._matches(p)]
            if nearby_pairs:
                # A conflicting marker or multiple plausible pairs must not
                # be hidden by continuing the previous orientation.
                if (len(nearby_pairs) != 1
                        or float(nearby_pairs[0].direction @ self._previous.direction) <= 0):
                    return None
                selected = nearby_pairs[0]
            else:
                age = stamp - self._marker_stamp
                if self.marker_grace == 0 or not 0 <= age <= self.marker_grace:
                    return None
                nearby_bodies = [b for b in bodies if self._matches(b)]
                if len(nearby_bodies) != 1:
                    return None
                body = nearby_bodies[0]
                direction = body.direction.copy()
                if direction @ self._previous.direction < 0:
                    direction = -direction
                normal = np.array([-direction[1], direction[0]])
                marker = (body.centre + self._marker_offset[0] * direction
                          + self._marker_offset[1] * normal)
                selected = TipDetection(body.centre, marker, direction, body.box, False, age)
        if selected.marker_observed:
            self._marker_stamp = stamp
            delta = selected.marker - selected.centre
            direction = selected.direction
            normal = np.array([-direction[1], direction[0]])
            self._marker_offset = (float(delta @ direction), float(delta @ normal))
        self._previous = selected
        self._body_stamp = stamp
        return selected


def calibrated_tip_pose(marker, direction, *, px_per_mm, origin_u, origin_v,
                        sign_x, sign_z, y_mm, marker_offset_mm=0.0):
    """Map image coordinates to metres and angle from +Z toward +X in frame T.

    marker_offset_mm moves from the visible marker centroid toward the magnet
    centre along the signed axis. Zero assumes tape centred on the magnet.
    """
    if not math.isfinite(px_per_mm) or px_per_mm <= 0:
        raise ValueError('px_per_mm must be positive and finite')
    axis_x, axis_z = sign_x * direction[1], sign_z * direction[0]
    angle = math.atan2(axis_x, axis_z)
    position = np.array([
        sign_x * (marker[1] - origin_v) / px_per_mm,
        y_mm,
        sign_z * (marker[0] - origin_u) / px_per_mm,
    ])
    position += marker_offset_mm * np.array([math.sin(angle), 0.0, math.cos(angle)])
    return position / 1000.0, angle


class TipPoseSmoother:
    """Time-based exponential smoothing of a marker centre and directed angle.

    Short detection gaps retain filter history but generate no extra samples.
    A long gap or clock discontinuity starts directly from the next detection.
    """

    def __init__(self, position_tau=0.08, angle_tau=0.05, reset_gap=0.2):
        self.position_tau = position_tau
        self.angle_tau = angle_tau
        self.reset_gap = reset_gap
        self.reset()

    def reset(self):
        self._position = None
        self._angle = None
        self._stamp = None

    def update(self, position, angle, stamp):
        position = np.asarray(position, dtype=float)
        if position.shape != (2,) or not np.isfinite(position).all() or not math.isfinite(angle + stamp):
            raise ValueError('Smoothing requires a finite 2D centre, angle and timestamp')
        dt = None if self._stamp is None else stamp - self._stamp
        if dt is None or dt <= 0 or dt > self.reset_gap:
            self._position = position.copy()
            self._angle = angle
        else:
            alpha_p = 1.0 if self.position_tau == 0 else -math.expm1(-dt / self.position_tau)
            alpha_a = 1.0 if self.angle_tau == 0 else -math.expm1(-dt / self.angle_tau)
            self._position += alpha_p * (position - self._position)
            delta = (angle - self._angle + math.pi) % (2 * math.pi) - math.pi
            self._angle += alpha_a * delta
        self._angle = (self._angle + math.pi) % (2 * math.pi) - math.pi
        self._stamp = stamp
        return self._position.copy(), self._angle
