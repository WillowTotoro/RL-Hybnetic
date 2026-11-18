#!/usr/bin/env python3
"""
camera_tracker_node.py — Combined camera capture + robot tracker in a single node.

Grabs frames directly from the Basler camera and runs the tracking pipeline
without an intermediate image topic.

Publishes:
  /hybnetic/tracker/pose        (geometry_msgs/Pose2D)  — x,y [px], theta [rad]
  /hybnetic/tracker/debug_image (sensor_msgs/Image)     — annotated frame (BGR8)

Parameters:
  frame_rate  (float, default 30.0)   — camera capture rate [fps]
  threshold   (int,   default 80)     — inverse-binary threshold (0–255)
  min_area    (float, default 200.0)  — minimum contour area [px²]
  max_area    (float, default 2000.0) — maximum contour area [px²]
  show_window (bool,  default True)   — show combined debug window with sliders
  oct_cx      (float, default 508.0)  — octagon centre x [px]
  oct_cy      (float, default 494.0)  — octagon centre y [px]
  oct_radius  (float, default 489.0)  — octagon circumradius [px]
"""

import math

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import SetParametersResult
from geometry_msgs.msg import Pose2D, Point
from sensor_msgs.msg import Image

from .camera import Camera

try:
    from .flir_camera import FlirCamera
    _FLIR_AVAILABLE = True
except ImportError as e:
    _FLIR_AVAILABLE = False
    _FLIR_IMPORT_ERROR = str(e)

_WIN = 'HybNetic Tracker'


def _build_octagon_mask(h: int, w: int, cx: float, cy: float, radius: float) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    angles = [math.pi / 8 + i * math.pi / 4 for i in range(8)]
    pts = np.array(
        [[int(cx + radius * math.cos(a)), int(cy + radius * math.sin(a))] for a in angles],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [pts], 255)
    return mask


class CameraTrackerNode(Node):

    def __init__(self):
        super().__init__('camera_tracker')

        # ── Parameters ────────────────────────────────────────────────────────
        self.declare_parameter('frame_rate',  30.0)
        self.declare_parameter('threshold',    90)
        self.declare_parameter('min_area',     30.0)
        self.declare_parameter('max_area',     2000.0)
        self.declare_parameter('show_window',  True)
        self.declare_parameter('oct_cx',       508.0)
        self.declare_parameter('oct_cy',       494.0)
        self.declare_parameter('oct_radius',   510.0)
        self.declare_parameter('camera_type', 'basler')
        # Physical coordinate calibration — image horizontal→Z, vertical→X.
        self.declare_parameter('px_per_mm', 1.0)
        self.declare_parameter('origin_u',  508.0)   # pixel at X=0,Z=0 (default: oct_cx)
        self.declare_parameter('origin_v',  494.0)   # pixel at X=0,Z=0 (default: oct_cy)
        self.declare_parameter('flip_x',    False)
        self.declare_parameter('flip_z',    False)
        self.declare_parameter('y_mm',      0.0)

        frame_rate        = self.get_parameter('frame_rate').value
        self._threshold   = self.get_parameter('threshold').value
        self._min_area    = self.get_parameter('min_area').value
        self._max_area    = self.get_parameter('max_area').value
        self._show_window = self.get_parameter('show_window').value
        self._oct_cx      = self.get_parameter('oct_cx').value
        self._oct_cy      = self.get_parameter('oct_cy').value
        self._oct_radius  = self.get_parameter('oct_radius').value

        self._px_per_mm = self.get_parameter('px_per_mm').value
        self._origin_u  = self.get_parameter('origin_u').value
        self._origin_v  = self.get_parameter('origin_v').value
        self._sign_x    = -1.0 if self.get_parameter('flip_x').value else 1.0
        self._sign_z    = -1.0 if self.get_parameter('flip_z').value else 1.0
        self._y_mm      = self.get_parameter('y_mm').value

        self._mask          = None
        self._last_oct_key  = None
        self._window_ready  = False
        self._binary_mode   = False

        # ── Camera ────────────────────────────────────────────────────────────
        camera_type = self.get_parameter('camera_type').value.lower()
        if camera_type == 'flir':
            if not _FLIR_AVAILABLE:
                raise RuntimeError(
                    f"camera_type='flir' requested but aravis is not installed. "
                    f"Error: {_FLIR_IMPORT_ERROR}\n"
                    f"Run: sudo apt install libaravis-0.8-0 gir1.2-aravis-0.8")
            self._camera = FlirCamera(frame_rate=frame_rate)
        elif camera_type == 'basler':
            self._camera = Camera(frame_rate=frame_rate)
        else:
            raise ValueError(f"Unknown camera_type '{camera_type}'. Use 'basler' or 'flir'.")
        self._camera.open()
        self.get_logger().info(f"Using camera_type='{camera_type}'")

        # ── Publishers ────────────────────────────────────────────────────────
        self._pose_pub     = self.create_publisher(Pose2D, '/hybnetic/tracker/pose',        1)
        self._position_pub = self.create_publisher(Point,  '/hybnetic/tracker/position_mm', 1)
        self._debug_pub    = self.create_publisher(Image,  '/hybnetic/tracker/debug_image', 1)
        self._raw_pub      = self.create_publisher(Image,  '/hybnetic/tracker/raw_image',   1)

        # ── Timer drives the whole pipeline ───────────────────────────────────
        self.create_timer(1.0 / frame_rate, self._tick)

        # Allow live parameter updates (e.g. from the control panel settings popup)
        self.add_on_set_parameters_callback(self._on_set_parameters)

        self.get_logger().info(f'Camera+tracker started at {frame_rate} fps.')

    # ── Live parameter updates ────────────────────────────────────────────────

    def _on_set_parameters(self, params) -> SetParametersResult:
        for p in params:
            if p.name == 'threshold':
                self._threshold = int(p.value)
            elif p.name == 'min_area':
                self._min_area = float(p.value)
            elif p.name == 'max_area':
                self._max_area = float(p.value)
            elif p.name in ('oct_cx', 'oct_cy', 'oct_radius'):
                setattr(self, f'_{p.name}', float(p.value))
                self._mask = None   # force mask rebuild on next tick
            elif p.name == 'px_per_mm':
                self._px_per_mm = float(p.value)
            elif p.name == 'origin_u':
                self._origin_u = float(p.value)
            elif p.name == 'origin_v':
                self._origin_v = float(p.value)
            elif p.name == 'flip_x':
                self._sign_x = -1.0 if bool(p.value) else 1.0
            elif p.name == 'flip_z':
                self._sign_z = -1.0 if bool(p.value) else 1.0
            elif p.name == 'y_mm':
                self._y_mm = float(p.value)
        return SetParametersResult(successful=True)

    # ── Window / trackbar helpers ─────────────────────────────────────────────

    def _setup_window(self, h: int, w: int):
        cv2.namedWindow(_WIN, cv2.WINDOW_NORMAL)
        cx = int(self._oct_cx)
        cy = int(self._oct_cy)
        r  = int(self._oct_radius)
        noop = lambda _: None
        cv2.createTrackbar('Threshold  (0–255)',    _WIN, self._threshold,            255,        noop)
        cv2.createTrackbar('Min area   (px²)',       _WIN, int(self._min_area),        10000,      noop)
        cv2.createTrackbar('Max area   (px²)', _WIN, int(self._max_area),  50000,      noop)
        cv2.createTrackbar('Oct centre X',           _WIN, cx,                         w,          noop)
        cv2.createTrackbar('Oct centre Y',           _WIN, cy,                         h,          noop)
        cv2.createTrackbar('Oct radius',             _WIN, r,                          min(h, w),  noop)
        self._window_ready = True

    def _read_trackbars(self):
        self._threshold = cv2.getTrackbarPos('Threshold  (0–255)',    _WIN)
        self._min_area  = float(cv2.getTrackbarPos('Min area   (px²)',        _WIN))
        self._max_area  = float(cv2.getTrackbarPos('Max area   (px²)', _WIN))
        new_cx = cv2.getTrackbarPos('Oct centre X', _WIN)
        new_cy = cv2.getTrackbarPos('Oct centre Y', _WIN)
        new_r  = cv2.getTrackbarPos('Oct radius',   _WIN)
        new_oct_key = (new_cx, new_cy, new_r)
        if new_oct_key != self._last_oct_key:
            self._oct_cx     = float(new_cx)
            self._oct_cy     = float(new_cy)
            self._oct_radius = float(new_r)
            self._mask       = None
            self._last_oct_key = new_oct_key

    def _get_mask(self, h: int, w: int) -> np.ndarray:
        if self._mask is not None:
            return self._mask
        cx = self._oct_cx if self._oct_cx > 0 else w / 2.0
        cy = self._oct_cy if self._oct_cy > 0 else h / 2.0
        r  = self._oct_radius if self._oct_radius > 0 else 0.40 * min(h, w)
        self._mask = _build_octagon_mask(h, w, cx, cy, r)
        self._last_oct_key = (int(cx), int(cy), int(r))
        self.get_logger().info(f'Mask rebuilt: centre=({cx:.0f},{cy:.0f}), radius={r:.0f} px')
        return self._mask

    # ── Main pipeline (runs at frame_rate Hz) ─────────────────────────────────

    def _tick(self):
        frame = self._camera.grab_frame()
        if frame is None:
            self.get_logger().warn('No frame from camera.', throttle_duration_sec=2.0)
            return

        h, w = frame.shape

        if self._show_window and not self._window_ready:
            self._setup_window(h, w)
        if self._window_ready:
            self._read_trackbars()

        mask   = self._get_mask(h, w)
        masked = cv2.bitwise_and(frame, frame, mask=mask)

        _, binary = cv2.threshold(masked, self._threshold, 255, cv2.THRESH_BINARY_INV)
        binary = cv2.bitwise_and(binary, binary, mask=mask)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            areas = sorted([cv2.contourArea(c) for c in contours], reverse=True)
            self.get_logger().debug(
                'Contour areas (top 5): ' + ', '.join(f'{a:.0f}' for a in areas[:5]))
        else:
            self.get_logger().warn(
                'No contours — capsule not visible or threshold needs adjusting.',
                throttle_duration_sec=2.0)

        valid = [c for c in contours
                 if self._min_area <= cv2.contourArea(c) <= self._max_area]

        debug = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

        raw_msg = Image()
        raw_msg.header.stamp = self.get_clock().now().to_msg()
        raw_msg.header.frame_id = 'camera'
        raw_msg.height, raw_msg.width = debug.shape[:2]
        raw_msg.encoding = 'bgr8'
        raw_msg.is_bigendian = False
        raw_msg.step = raw_msg.width * 3
        raw_msg.data = debug.tobytes()
        self._raw_pub.publish(raw_msg)

        oct_contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(debug, oct_contours, -1, (0, 255, 255), 2)

        if valid:
            largest = max(valid, key=cv2.contourArea)
            if len(largest) >= 5:
                rect = cv2.minAreaRect(largest)
                (cx, cy_), (w_rect, h_rect), angle_deg = rect

                if w_rect < h_rect:
                    long_angle_deg = angle_deg + 90.0
                else:
                    long_angle_deg = angle_deg
                long_angle_deg = ((long_angle_deg + 90.0) % 180.0) - 90.0
                theta_rad = math.radians(long_angle_deg)

                self._pose_pub.publish(Pose2D(x=float(cx), y=float(cy_), theta=theta_rad))

                x_mm = self._sign_x * (float(cy_) - self._origin_v) / self._px_per_mm
                z_mm = self._sign_z * (float(cx)  - self._origin_u) / self._px_per_mm
                self._position_pub.publish(Point(x=x_mm, y=self._y_mm, z=z_mm))

                box = cv2.boxPoints(rect).astype(np.int32)
                cv2.drawContours(debug, [box], 0, (0, 255, 0), 2)
                cv2.circle(debug, (int(cx), int(cy_)), 5, (0, 0, 255), -1)

                half_len = max(w_rect, h_rect) / 2.0
                dx = half_len * math.cos(theta_rad)
                dy = half_len * math.sin(theta_rad)
                cv2.arrowedLine(debug,
                                (int(cx), int(cy_)),
                                (int(cx + dx), int(cy_ + dy)),
                                (255, 80, 0), 2, tipLength=0.25)
                cv2.putText(debug,
                            f'({cx:.0f}, {cy_:.0f})  {long_angle_deg:.1f}\xb0',
                            (int(cx) + 8, int(cy_) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Publish debug image
        dbg_msg = Image()
        dbg_msg.header.stamp = self.get_clock().now().to_msg()
        dbg_msg.header.frame_id = 'camera'
        dbg_msg.height, dbg_msg.width = debug.shape[:2]
        dbg_msg.encoding = 'bgr8'
        dbg_msg.is_bigendian = False
        dbg_msg.step = dbg_msg.width * 3
        dbg_msg.data = debug.tobytes()
        self._debug_pub.publish(dbg_msg)

        if self._show_window:
            display = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR) if self._binary_mode else debug
            if self._binary_mode:
                cv2.putText(display, 'BINARY MODE — press B to return',
                            (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
            cv2.imshow(_WIN, display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                rclpy.shutdown()
            elif key == ord('b') or key == ord('B'):
                self._binary_mode = not self._binary_mode

    def destroy_node(self):
        self._camera.close()
        cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CameraTrackerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
