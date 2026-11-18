"""Camera projection and rendering of measured and commanded planar axes."""
import math

import cv2
import numpy as np


def image_axis(angle, sign_x, sign_z):
    """Invert the tracker's X/Z calibration for a unit image direction."""
    return np.array([sign_z * math.cos(angle), sign_x * math.sin(angle)])


def draw_tip_axes(frame, origin, tracked_angle, desired_angle, sign_x, sign_z):
    """Draw directed axes at the calibrated magnet centre; angles are in T."""
    start = tuple(np.rint(origin).astype(int))
    for angle, length, colour, label, row in (
        (desired_angle, 100, (255, 180, 0), 'Desired', 60),
        (tracked_angle, 70, (0, 200, 0), 'Tracked', 30),
    ):
        if angle is None:
            cv2.putText(frame, f'{label}: unavailable / stale', (8, row),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 180, 255), 2)
            continue
        end = tuple(np.rint(origin + length * image_axis(angle, sign_x, sign_z)).astype(int))
        cv2.arrowedLine(frame, start, end, colour, 2, cv2.LINE_AA, tipLength=0.2)
        cv2.putText(frame, f'{label}: {math.degrees(angle) % 360:.1f} deg', (8, row),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
