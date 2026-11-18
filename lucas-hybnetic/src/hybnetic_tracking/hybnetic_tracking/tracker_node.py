#!/usr/bin/env python3
"""
tracker_node.py — ROS2 node that detects a black cylindrical capsule robot
on a white background inside an octagonal workspace mask.

Subscribes:
  /hybnetic/camera/image_raw    (sensor_msgs/Image)

Publishes:
  /hybnetic/tracker/pose        (geometry_msgs/Pose2D)  — x,y [px], theta [rad]
  /hybnetic/tracker/debug_image (sensor_msgs/Image)     — annotated frame (BGR)

Parameters (set at launch, fine-tuned live via sliders):
  image_topic   (str,   default '/hybnetic/camera/image_raw')
  threshold     (int,   default 80)      — inverse-binary threshold (0–255)
  min_area      (float, default 200.0)   — minimum contour area [px²]
  max_area      (float, default 80000.0) — maximum contour area [px²]
  show_window   (bool,  default True)    — show combined debug window with sliders
  oct_cx        (float, default -1.0)    — octagon centre x  (-1 → image centre)
  oct_cy        (float, default -1.0)    — octagon centre y  (-1 → image centre)
  oct_radius    (float, default -1.0)    — circumradius [px] (-1 → 40% of min dim)

Detection pipeline:
  1. Build an octagonal mask — white inside the workspace, black outside.
  2. Apply the mask to the grayscale frame (zero out everything outside).
  3. Inverse-binary threshold: pixels darker than 'threshold' → 255 (foreground).
     Re-apply mask to remove the outside region that the inversion would flip white.
  4. Find contours (boundaries of connected foreground blobs).
  5. Filter by area to keep only blobs plausibly the size of the capsule.
  6. Fit cv2.minAreaRect to the largest surviving blob → centre (x,y) + long-axis angle.
  7. Publish pose. Show annotated + binary views side-by-side with live sliders.
"""

import math

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Pose2D
from rclpy.node import Node
from sensor_msgs.msg import Image

_WIN = 'HybNetic Tracker'


def _build_octagon_mask(h: int, w: int, cx: float, cy: float, radius: float) -> np.ndarray:
    """
    Return a uint8 mask: 255 inside a regular octagon, 0 outside.

    The octagon is placed with a 22.5° rotation offset so it has flat top/bottom
    edges, matching the typical appearance of the physical workspace boundary.
    """
    mask = np.zeros((h, w), dtype=np.uint8)
    angles = [math.pi / 8 + i * math.pi / 4 for i in range(8)]
    pts = np.array(
        [[int(cx + radius * math.cos(a)), int(cy + radius * math.sin(a))] for a in angles],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [pts], 255)
    return mask


class TrackerNode(Node):

    def __init__(self):
        super().__init__('tracker_node')

        # ── Parameters (initial values — all can be changed live via sliders) ─
        self.declare_parameter('image_topic',  '/hybnetic/camera/image_raw')
        self.declare_parameter('threshold',    90)
        self.declare_parameter('min_area',     30.0)
        self.declare_parameter('max_area',     170.0)
        self.declare_parameter('show_window',  True)
        self.declare_parameter('oct_cx',       508.0)
        self.declare_parameter('oct_cy',       494.0)
        self.declare_parameter('oct_radius',   510.0)

        image_topic       = self.get_parameter('image_topic').value
        self._threshold   = self.get_parameter('threshold').value
        self._min_area    = self.get_parameter('min_area').value
        self._max_area    = self.get_parameter('max_area').value
        self._show_window = self.get_parameter('show_window').value
        self._oct_cx      = self.get_parameter('oct_cx').value
        self._oct_cy      = self.get_parameter('oct_cy').value
        self._oct_radius  = self.get_parameter('oct_radius').value

        # Internal state
        self._mask          = None   # rebuilt when octagon params change
        self._last_oct_key  = None   # (cx, cy, radius) used to detect changes
        self._window_ready  = False  # trackbars are created once, on first frame
        self._binary_mode   = False  # press B to toggle binary view for tuning

        # ── Publishers / subscribers ──────────────────────────────────────────
        self._pose_pub  = self.create_publisher(Pose2D, '/hybnetic/tracker/pose', 1)
        self._debug_pub = self.create_publisher(Image,  '/hybnetic/tracker/debug_image', 1)
        self.create_subscription(Image, image_topic, self._image_cb, 1)

        self.get_logger().info(f'Tracker node started, subscribing to {image_topic}')

    # ── Window / trackbar helpers ─────────────────────────────────────────────

    def _setup_window(self, h: int, w: int):
        """Create the combined window and attach all sliders. Called once."""
        cv2.namedWindow(_WIN, cv2.WINDOW_NORMAL)

        cx = int(self._oct_cx     if self._oct_cx     > 0 else w // 2)
        cy = int(self._oct_cy     if self._oct_cy     > 0 else h // 2)
        r  = int(self._oct_radius if self._oct_radius > 0 else 0.40 * min(h, w))

        # Slider callbacks are no-ops — we read values each frame instead.
        noop = lambda _: None
        cv2.createTrackbar('Threshold  (0–255)',   _WIN, self._threshold,         255,        noop)
        cv2.createTrackbar('Min area   (px²)',      _WIN, int(self._min_area),     10000,     noop)
        cv2.createTrackbar('Max area   (px² / 10)', _WIN, int(self._max_area),     50000,     noop)
        cv2.createTrackbar('Oct centre X',          _WIN, cx,                     w,          noop)
        cv2.createTrackbar('Oct centre Y',          _WIN, cy,                     h,          noop)
        cv2.createTrackbar('Oct radius',            _WIN, r,                      min(h, w),  noop)

        self._window_ready = True

    def _read_trackbars(self):
        """
        Pull the current slider positions and update detection parameters.
        If the octagon sliders moved, invalidate the cached mask so it is rebuilt.
        """
        self._threshold = cv2.getTrackbarPos('Threshold  (0–255)',   _WIN)
        self._min_area  = float(cv2.getTrackbarPos('Min area   (px²)',       _WIN))
        self._max_area  = float(cv2.getTrackbarPos('Max area   (px² / 10)', _WIN) * 10)

        new_cx = cv2.getTrackbarPos('Oct centre X', _WIN)
        new_cy = cv2.getTrackbarPos('Oct centre Y', _WIN)
        new_r  = cv2.getTrackbarPos('Oct radius',   _WIN)
        new_oct_key = (new_cx, new_cy, new_r)

        if new_oct_key != self._last_oct_key:
            self._oct_cx     = float(new_cx)
            self._oct_cy     = float(new_cy)
            self._oct_radius = float(new_r)
            self._mask       = None            # force mask rebuild on next frame
            self._last_oct_key = new_oct_key

    # ── Mask ─────────────────────────────────────────────────────────────────

    def _get_mask(self, h: int, w: int) -> np.ndarray:
        """Return the cached octagonal mask, building it if needed."""
        if self._mask is not None:
            return self._mask
        cx = self._oct_cx     if self._oct_cx     > 0 else w / 2.0
        cy = self._oct_cy     if self._oct_cy     > 0 else h / 2.0
        r  = self._oct_radius if self._oct_radius > 0 else 0.40 * min(h, w)

        self._mask = _build_octagon_mask(h, w, cx, cy, r)
        self._last_oct_key = (int(cx), int(cy), int(r))
        self.get_logger().info(f'Mask rebuilt: centre=({cx:.0f},{cy:.0f}), radius={r:.0f} px')
        return self._mask

    # ── Image callback ────────────────────────────────────────────────────────

    def _image_cb(self, msg: Image):
        h, w = msg.height, msg.width

        # One-time window setup (needs image size for slider ranges)
        if self._show_window and not self._window_ready:
            self._setup_window(h, w)

        # Pull latest slider values (no-op if window is disabled)
        if self._window_ready:
            self._read_trackbars()

        # ── Step 1: Reconstruct frame from raw bytes ──────────────────────────
        frame = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(h, w)

        # ── Step 2: Apply octagonal mask ─────────────────────────────────────
        mask   = self._get_mask(h, w)
        masked = cv2.bitwise_and(frame, frame, mask=mask)

        # ── Step 3: Inverse-binary threshold ─────────────────────────────────
        # Pixels darker than threshold → 255 (the dark capsule becomes white).
        # Re-apply mask: THRESH_BINARY_INV would turn the zero-padded outside
        # region white too (0 < threshold), so we zero it out again.
        _, binary = cv2.threshold(masked, self._threshold, 255, cv2.THRESH_BINARY_INV)
        binary = cv2.bitwise_and(binary, binary, mask=mask)

        # ── Step 4: Find contours ─────────────────────────────────────────────
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            areas = sorted([cv2.contourArea(c) for c in contours], reverse=True)
            self.get_logger().info(
                'Contour areas (top 5): ' + ', '.join(f'{a:.0f}' for a in areas[:5]),
                throttle_duration_sec=1.0,
            )
        else:
            self.get_logger().warn(
                'No contours — capsule not visible or threshold needs adjusting.',
                throttle_duration_sec=2.0,
            )

        # ── Step 5: Filter by area ────────────────────────────────────────────
        valid = [c for c in contours
                 if self._min_area <= cv2.contourArea(c) <= self._max_area]

        # ── Build annotated (colour) view ─────────────────────────────────────
        debug = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

        # Draw octagon boundary (cyan)
        oct_contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(debug, oct_contours, -1, (0, 255, 255), 2)

        # ── Step 6: Fit rotated rectangle to largest valid blob ───────────────
        if valid:
            largest = max(valid, key=cv2.contourArea)

            if len(largest) >= 5:
                rect = cv2.minAreaRect(largest)
                (cx, cy_), (w_rect, h_rect), angle_deg = rect

                # cv2.minAreaRect returns angle in [-90, 0).
                # 'width' is the side that makes that angle with the x-axis.
                # We want the angle of the *long* axis.
                if w_rect < h_rect:
                    long_angle_deg = angle_deg + 90.0   # long side is h_rect
                else:
                    long_angle_deg = angle_deg           # long side is w_rect

                # Normalise to (−90°, 90°] then convert to radians
                long_angle_deg = ((long_angle_deg + 90.0) % 180.0) - 90.0
                theta_rad = math.radians(long_angle_deg)

                # Publish pose
                self._pose_pub.publish(
                    Pose2D(x=float(cx), y=float(cy_), theta=theta_rad)
                )

                # Draw rotated bounding box (green)
                box = cv2.boxPoints(rect).astype(np.int32)
                cv2.drawContours(debug, [box], 0, (0, 255, 0), 2)

                # Centre dot (red)
                cv2.circle(debug, (int(cx), int(cy_)), 5, (0, 0, 255), -1)

                # Orientation arrow along the long axis (blue)
                half_len = max(w_rect, h_rect) / 2.0
                dx = half_len * math.cos(theta_rad)
                dy = half_len * math.sin(theta_rad)
                cv2.arrowedLine(
                    debug,
                    (int(cx), int(cy_)),
                    (int(cx + dx), int(cy_ + dy)),
                    (255, 80, 0), 2, tipLength=0.25,
                )

                # Text label
                cv2.putText(
                    debug,
                    f'({cx:.0f}, {cy_:.0f})  {long_angle_deg:.1f}\xb0',
                    (int(cx) + 8, int(cy_) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                )

        # ── Publish debug image (annotated only, for ROS consumers) ───────────
        dbg_msg = Image()
        dbg_msg.header   = msg.header
        dbg_msg.height, dbg_msg.width = debug.shape[:2]
        dbg_msg.encoding = 'bgr8'
        dbg_msg.is_bigendian = False
        dbg_msg.step     = dbg_msg.width * 3
        dbg_msg.data     = debug.tobytes()
        self._debug_pub.publish(dbg_msg)

        # ── Step 7: Display ────────────────────────────────────────────────────
        if self._show_window:
            # Show at native resolution — window is resizable by dragging the corner.
            # Press B to toggle between annotated view and binary view for tuning.
            if self._binary_mode:
                display = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
                cv2.putText(display, 'BINARY MODE — press B to return',
                            (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
            else:
                display = debug

            cv2.imshow(_WIN, display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                rclpy.shutdown()
            elif key == ord('b') or key == ord('B'):
                self._binary_mode = not self._binary_mode
                mode = 'binary' if self._binary_mode else 'annotated'
                self.get_logger().info(f'Display switched to {mode} mode')

    def destroy_node(self):
        cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = TrackerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
