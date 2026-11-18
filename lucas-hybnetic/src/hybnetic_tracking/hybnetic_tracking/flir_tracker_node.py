#!/usr/bin/env python3
"""
flir_tracker_node.py — Colour-based capsule tracker using the FLIR Blackfly S.

Segments a red target via HSV or a black target via grayscale thresholding, then fits a rotated
bounding box to extract position (x, y) and orientation (theta).

Publishes:
  /hybnetic/tracker/tip_pose    (geometry_msgs/PoseStamped) — tip mode only, metres, frame T
  /hybnetic/tracker/pose        (geometry_msgs/Pose2D)  — x,y [px], theta [rad]
  /hybnetic/tracker/debug_image (sensor_msgs/Image)     — annotated colour frame
  /hybnetic/tracker/raw_image   (sensor_msgs/Image)     — raw colour frame

Parameters:
  target_color (str, default 'red')  — 'red', 'black', or 'tip' (black body + marker)
  threshold    (int, default 80)     — maximum grayscale intensity for black
  frame_rate   (float, default 30.0)  — capture rate [fps]
  show_window  (bool,  default True)  — show live debug window with trackbars
  min_area     (float, default 50.0)  — minimum contour area [px²]
  max_area     (float, default 5000.0)— maximum contour area [px²]
  h_low1       (int,   default 0)     — lower red hue range start (0–180)
  h_high1      (int,   default 10)    — lower red hue range end
  h_low2       (int,   default 165)   — upper red hue range start
  h_high2      (int,   default 180)   — upper red hue range end
  s_min        (int,   default 80)    — minimum saturation (0–255)
  v_min        (int,   default 50)    — minimum value/brightness (0–255)
  roi_x        (int,   default 0)     — ROI top-left x (0 = full frame)
  roi_y        (int,   default 0)     — ROI top-left y
  roi_w        (int,   default 0)     — ROI width  (0 = full frame)
  roi_h        (int,   default 0)     — ROI height (0 = full frame)
"""

import math
from array import array
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import SetParametersResult
from geometry_msgs.msg import Pose2D, Point, PoseStamped
from sensor_msgs.msg import Image
from std_msgs.msg import Float64
from .tip_overlay import draw_tip_axes
from .video_recorder import VideoRecorder

from .flir_camera import FlirCamera
from .tip_tracking import detect_tip, calibrated_tip_pose, TipPoseSmoother, TipAssociation

_WIN = 'HybNetic FLIR Tracker'
_CONTROLS = 'HybNetic FLIR Controls'


class FlirTrackerNode(Node):
    _marker_bars = {
        'marker_h_low': 'Marker H low', 'marker_h_high': 'Marker H high',
        'marker_s_min': 'Marker S min', 'marker_v_min': 'Marker V min',
    }

    def __init__(self):
        super().__init__('flir_tracker')

        # ── Parameters ───────────────────────────────────────────────────────
        self.declare_parameter('frame_rate',  30.0)
        self.declare_parameter('show_window', True)
        self.declare_parameter('min_area',    50.0)
        self.declare_parameter('max_area',    5000.0)
        self.declare_parameter('target_color', 'red')
        self.declare_parameter('threshold', 80)
        self._target_color = self.get_parameter('target_color').value
        self._threshold = self.get_parameter('threshold').value
        if self._target_color not in ('red', 'black', 'tip'):
            raise ValueError("target_color must be 'red', 'black', or 'tip'")
        if not 0 <= self._threshold <= 255:
            raise ValueError('threshold must be between 0 and 255')
        self._smoothing = {}
        for name, default in (('position_smoothing_tau', 0.08),
                              ('angle_smoothing_tau', 0.05), ('smoothing_reset_gap', 0.2)):
            self.declare_parameter(name, default)
            value = self.get_parameter(name).value
            if not math.isfinite(value) or value < 0 or (name == 'smoothing_reset_gap' and value == 0):
                raise ValueError(f'Invalid smoothing parameter: {name}')
            self._smoothing[name] = value
        self._tip_smoother = TipPoseSmoother(
            position_tau=self._smoothing['position_smoothing_tau'],
            angle_tau=self._smoothing['angle_smoothing_tau'],
            reset_gap=self._smoothing['smoothing_reset_gap'])
        self._association_settings = {}
        for name, default in (('marker_grace_s', 0.15),
                              ('association_max_jump_px', 40.0), ('association_reset_gap', 0.2)):
            self.declare_parameter(name, default)
            value = self.get_parameter(name).value
            if not math.isfinite(value) or value < 0 or (name != 'marker_grace_s' and value == 0):
                raise ValueError(f'Invalid association parameter: {name}')
            self._association_settings[name] = value
        self._tip_association = TipAssociation(
            marker_grace=self._association_settings['marker_grace_s'],
            max_jump=self._association_settings['association_max_jump_px'],
            reset_gap=self._association_settings['association_reset_gap'])
        # Marker defaults detect red tape; hue low > high selects a wrapped red range.
        self._tip_settings = {
            'marker_h_low': 170, 'marker_h_high': 10,
            'marker_s_min': 60, 'marker_v_min': 25,
            'marker_min_area': 5.0, 'marker_max_area': 2000.0,
            'body_open_size': 5, 'marker_gap': 30.0,
        }
        for name, default in self._tip_settings.items():
            self.declare_parameter(name, default)
            self._tip_settings[name] = self.get_parameter(name).value
        self.declare_parameter('marker_offset_mm', 0.0)
        self._marker_offset_mm = self.get_parameter('marker_offset_mm').value
        self._validate_tip_settings(self._tip_settings)
        # Red spans two HSV ranges because hue wraps at 180.
        self.declare_parameter('h_low1',  0)
        self.declare_parameter('h_high1', 10)
        self.declare_parameter('h_low2',  165)
        self.declare_parameter('h_high2', 180)
        self.declare_parameter('s_min',   80)
        self.declare_parameter('v_min',   50)
        # Optional rectangular ROI — all zero means use the full frame.
        self.declare_parameter('roi_x', 386)
        self.declare_parameter('roi_y', 502)
        self.declare_parameter('roi_w', 0 if self._target_color == 'tip' else 1038)
        self.declare_parameter('roi_h', 0 if self._target_color == 'tip' else 260)
        # Physical coordinate calibration (image horizontal→Z, vertical→X).
        self.declare_parameter('px_per_mm',  5.29)    # pixels per mm — calibrate with a known distance
        self.declare_parameter('origin_u',   504.0)  # pixel u at X=0, Z=0 (default: image centre)
        self.declare_parameter('origin_v',   620.0)  # pixel v at X=0, Z=0
        self.declare_parameter('flip_x',     False)  # set True if X increases opposite to image v
        self.declare_parameter('flip_z',     True)  # set True if Z increases opposite to image u
        self.declare_parameter('y_mm',       0.0)    # fixed Y height in mm (manual compensation)

        frame_rate = self.get_parameter('frame_rate').value
        self._show_window = self.get_parameter('show_window').value
        self._min_area    = self.get_parameter('min_area').value
        self._max_area    = self.get_parameter('max_area').value
        self._h_low1      = self.get_parameter('h_low1').value
        self._h_high1     = self.get_parameter('h_high1').value
        self._h_low2      = self.get_parameter('h_low2').value
        self._h_high2     = self.get_parameter('h_high2').value
        self._s_min       = self.get_parameter('s_min').value
        self._v_min       = self.get_parameter('v_min').value
        self._roi_x       = self.get_parameter('roi_x').value
        self._roi_y       = self.get_parameter('roi_y').value
        self._roi_w       = self.get_parameter('roi_w').value
        self._roi_h       = self.get_parameter('roi_h').value
        self._px_per_mm   = self.get_parameter('px_per_mm').value
        self._origin_u    = self.get_parameter('origin_u').value
        self._origin_v    = self.get_parameter('origin_v').value
        self._sign_x      = -1.0 if self.get_parameter('flip_x').value else 1.0
        self._sign_z      = -1.0 if self.get_parameter('flip_z').value else 1.0
        self._y_mm        = self.get_parameter('y_mm').value

        if not all(math.isfinite(v) for v in (self._origin_u, self._origin_v,
                                               self._y_mm, self._marker_offset_mm)):
            raise ValueError('Camera calibration values must be finite')
        if not math.isfinite(self._px_per_mm) or self._px_per_mm <= 0:
            raise ValueError('px_per_mm must be positive and finite')
        self._window_ready = False
        self._binary_mode  = False

        # ── Recording ────────────────────────────────────────────────────────
        self.declare_parameter('record_raw', False)
        self.declare_parameter('record_overlay', True)
        self._desired_angle = None
        self._desired_angle_received = None
        self.create_subscription(
            Float64, '/hybnetic/tip/desired_angle', self._on_desired_angle, 1)
        self._record_raw    = False
        self._frame_rate    = frame_rate
        self._recorder = None
        self.create_timer(0.5, self._check_recording)

        # ── Camera ───────────────────────────────────────────────────────────
        self._camera = FlirCamera(frame_rate=frame_rate, output_format='bgr')
        self._camera.open()

        # ── Publishers ───────────────────────────────────────────────────────
        self._tip_pose_pub = self.create_publisher(PoseStamped, '/hybnetic/tracker/tip_pose', 1)
        self._pose_pub       = self.create_publisher(Pose2D, '/hybnetic/tracker/pose',        1)
        self._position_pub   = self.create_publisher(Point,  '/hybnetic/tracker/position_mm', 1)
        self._debug_pub      = self.create_publisher(Image,  '/hybnetic/tracker/debug_image', 1)
        self._raw_pub        = self.create_publisher(Image,  '/hybnetic/tracker/raw_image',   1)

        self.create_timer(1.0 / frame_rate, self._tick)
        self.add_on_set_parameters_callback(self._on_set_parameters)

        self.get_logger().info(f'FLIR colour tracker started at {frame_rate} fps.')

    # ── Live parameter updates ────────────────────────────────────────────────

    @staticmethod
    def _validate_tip_settings(settings):
        for name in ('marker_h_low', 'marker_h_high'):
            if not 0 <= settings[name] <= 179:
                raise ValueError(f'{name} must be between 0 and 179')
        for name in ('marker_s_min', 'marker_v_min'):
            if not 0 <= settings[name] <= 255:
                raise ValueError(f'{name} must be between 0 and 255')
        size = settings['body_open_size']
        if size < 1 or size > 51 or size % 2 != 1:
            raise ValueError('body_open_size must be odd, between 1 and 51')
        if (not all(math.isfinite(settings[k]) for k in ('marker_min_area', 'marker_max_area'))
                or not 0 < settings['marker_min_area'] <= settings['marker_max_area']):
            raise ValueError('marker area limits must be positive and ordered')
        if not math.isfinite(settings['marker_gap']) or settings['marker_gap'] < 0:
            raise ValueError('marker_gap must be finite and nonnegative')

    def _on_set_parameters(self, params) -> SetParametersResult:
        association_settings = dict(self._association_settings)
        association_settings.update({p.name: p.value for p in params if p.name in association_settings})
        smoothing = dict(self._smoothing)
        smoothing.update({p.name: p.value for p in params if p.name in smoothing})
        settings = dict(self._tip_settings)
        settings.update({p.name: p.value for p in params if p.name in settings})
        try:
            self._validate_tip_settings(settings)
            for name, value in association_settings.items():
                if not math.isfinite(value) or value < 0 or (name != 'marker_grace_s' and value == 0):
                    raise ValueError(f'Invalid association parameter: {name}')
            for name, value in smoothing.items():
                if not math.isfinite(value) or value < 0 or (name == 'smoothing_reset_gap' and value == 0):
                    raise ValueError(f'Invalid smoothing parameter: {name}')
            for p in params:
                if p.name in ('px_per_mm', 'origin_u', 'origin_v', 'y_mm', 'marker_offset_mm'):
                    if not math.isfinite(p.value) or (p.name == 'px_per_mm' and p.value <= 0):
                        raise ValueError(f'Invalid calibration parameter: {p.name}')
        except ValueError as exc:
            return SetParametersResult(successful=False, reason=str(exc))
        for p in params:
            if p.name == 'target_color' and p.value != self._target_color:
                return SetParametersResult(successful=False, reason='Restart to change target_color.')
            if p.name == 'threshold' and not 0 <= p.value <= 255:
                return SetParametersResult(successful=False, reason='threshold must be between 0 and 255')
        if association_settings != self._association_settings:
            self._association_settings = association_settings
            self._tip_association = TipAssociation(
                marker_grace=association_settings['marker_grace_s'],
                max_jump=association_settings['association_max_jump_px'],
                reset_gap=association_settings['association_reset_gap'])
            self._tip_smoother.reset()
        if smoothing != self._smoothing:
            self._smoothing = smoothing
            self._tip_smoother = TipPoseSmoother(
                position_tau=smoothing['position_smoothing_tau'],
                angle_tau=smoothing['angle_smoothing_tau'],
                reset_gap=smoothing['smoothing_reset_gap'])
        if any(p.name in ('px_per_mm', 'origin_u', 'origin_v', 'y_mm',
                          'marker_offset_mm', 'flip_x', 'flip_z') for p in params):
            self._tip_smoother.reset()
            self._tip_association.reset()
        self._tip_settings = settings
        for p in params:
            if p.name == 'marker_offset_mm':
                self._marker_offset_mm = float(p.value)
            if self._window_ready and self._target_color == 'tip' and p.name in self._marker_bars:
                cv2.setTrackbarPos(self._marker_bars[p.name], _CONTROLS, int(p.value))
            if p.name == 'threshold':
                self._threshold = int(p.value)
                if self._window_ready and self._target_color in ('black', 'tip'):
                    cv2.setTrackbarPos('Threshold (0–255)', _CONTROLS, self._threshold)
            if p.name in ('h_low1', 'h_high1', 'h_low2', 'h_high2', 's_min', 'v_min'):
                setattr(self, f'_{p.name}', int(p.value))
            elif p.name in ('min_area', 'max_area'):
                setattr(self, f'_{p.name}', float(p.value))
            elif p.name in ('roi_x', 'roi_y', 'roi_w', 'roi_h'):
                setattr(self, f'_{p.name}', int(p.value))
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
            elif p.name == 'record_raw':
                new_val = bool(p.value)
                if new_val and not self._record_raw:
                    if not self._start_recording():
                        return SetParametersResult(successful=False, reason="Previous recording is still finalizing")
                elif not new_val and self._record_raw:
                    self._stop_recording()
                self._record_raw = new_val
        return SetParametersResult(successful=True)

    def _on_desired_angle(self, msg):
        if math.isfinite(msg.data):
            self._desired_angle = msg.data
            self._desired_angle_received = time.monotonic()
        else:
            self._desired_angle = None
            self._desired_angle_received = None

    def _start_recording(self):
        if self._recorder is not None:
            if not self._recorder.finished:
                self.get_logger().warn('Previous recording is still finalizing; try again shortly.')
                return False
            self._check_recording()
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        filename = Path.home() / 'hybnetic_recordings' / f'force_vid_{stamp}.mp4'
        self._recorder = VideoRecorder(filename, self._camera._width,
                                       self._camera._height, self._frame_rate)
        self.get_logger().info(f'Recording → {filename}')
        return True

    def _stop_recording(self):
        if self._recorder is not None:
            self._recorder.stop()
            self.get_logger().info('Finalizing video in background; tracking continues.')

    def _check_recording(self):
        recorder = self._recorder
        if recorder is None or not recorder.finished:
            return
        if recorder.error:
            self.get_logger().error(f'Recording failed: {recorder.error}')
        else:
            self.get_logger().info(
                f'Video saved: {recorder.filename} ({recorder.frames} frames, '
                f'{recorder.dropped} frames dropped by encoder queue)')
        self._recorder = None
        self._record_raw = False
        self.set_parameters([rclpy.parameter.Parameter('record_raw', value=False)])

    # ── Window helpers ────────────────────────────────────────────────────────

    def _setup_window(self, h: int, w: int):
        cv2.namedWindow(_WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(_WIN, 960, 600)
        cv2.namedWindow(_CONTROLS, cv2.WINDOW_NORMAL)
        noop = lambda _: None
        if self._target_color in ('black', 'tip'):
            cv2.createTrackbar('Threshold (0–255)', _CONTROLS, self._threshold, 255, noop)
        else:
            cv2.createTrackbar('H low 1  (0–30)',    _CONTROLS, self._h_low1,          30,    noop)
            cv2.createTrackbar('H high 1 (0–30)',    _CONTROLS, self._h_high1,         30,    noop)
            cv2.createTrackbar('H low 2  (150–180)', _CONTROLS, self._h_low2,          180,   noop)
            cv2.createTrackbar('H high 2 (150–180)', _CONTROLS, self._h_high2,         180,   noop)
            cv2.createTrackbar('S min    (0–255)',    _CONTROLS, self._s_min,           255,   noop)
            cv2.createTrackbar('V min    (0–255)',    _CONTROLS, self._v_min,           255,   noop)
        if self._target_color == 'tip':
            for name, label in self._marker_bars.items():
                cv2.createTrackbar(label, _CONTROLS, self._tip_settings[name],
                                   179 if name.startswith('marker_h') else 255, noop)
        cv2.createTrackbar('Min area (px²)',      _CONTROLS, int(self._min_area),   10000, noop)
        cv2.createTrackbar('Max area (px²)',      _CONTROLS, int(self._max_area),   50000, noop)
        cv2.createTrackbar('ROI X',               _CONTROLS, self._roi_x,           w,     noop)
        cv2.createTrackbar('ROI Y',               _CONTROLS, self._roi_y,           h,     noop)
        cv2.createTrackbar('ROI W (0=full)',       _CONTROLS, self._roi_w,           w,     noop)
        cv2.createTrackbar('ROI H (0=full)',       _CONTROLS, self._roi_h,           h,     noop)
        self._window_ready = True

    def _read_trackbars(self):
        if self._target_color == 'tip':
            for name, label in self._marker_bars.items():
                self._tip_settings[name] = cv2.getTrackbarPos(label, _CONTROLS)
        if self._target_color in ('black', 'tip'):
            self._threshold = cv2.getTrackbarPos('Threshold (0–255)', _CONTROLS)
        else:
            self._h_low1  = cv2.getTrackbarPos('H low 1  (0–30)',    _CONTROLS)
            self._h_high1 = cv2.getTrackbarPos('H high 1 (0–30)',    _CONTROLS)
            self._h_low2  = cv2.getTrackbarPos('H low 2  (150–180)', _CONTROLS)
            self._h_high2 = cv2.getTrackbarPos('H high 2 (150–180)', _CONTROLS)
            self._s_min   = cv2.getTrackbarPos('S min    (0–255)',    _CONTROLS)
            self._v_min   = cv2.getTrackbarPos('V min    (0–255)',    _CONTROLS)
        self._min_area = float(cv2.getTrackbarPos('Min area (px²)', _CONTROLS))
        self._max_area = float(cv2.getTrackbarPos('Max area (px²)', _CONTROLS))
        self._roi_x   = cv2.getTrackbarPos('ROI X',         _CONTROLS)
        self._roi_y   = cv2.getTrackbarPos('ROI Y',         _CONTROLS)
        self._roi_w   = cv2.getTrackbarPos('ROI W (0=full)', _CONTROLS)
        self._roi_h   = cv2.getTrackbarPos('ROI H (0=full)', _CONTROLS)

    # ── Red HSV segmentation ──────────────────────────────────────────────────

    def _red_mask(self, hsv: np.ndarray) -> np.ndarray:
        lo1 = np.array([self._h_low1,  self._s_min, self._v_min])
        hi1 = np.array([self._h_high1, 255,         255        ])
        lo2 = np.array([self._h_low2,  self._s_min, self._v_min])
        hi2 = np.array([self._h_high2, 255,         255        ])
        return cv2.bitwise_or(cv2.inRange(hsv, lo1, hi1),
                              cv2.inRange(hsv, lo2, hi2))

    # ── Main pipeline ─────────────────────────────────────────────────────────

    def _tick(self):
        frame = self._camera.grab_frame()   # BGR (H, W, 3)
        if frame is None:
            self.get_logger().warn('No frame from camera.', throttle_duration_sec=2.0)
            return

        stamp = self.get_clock().now().to_msg()
        h, w = frame.shape[:2]

        if self._show_window and not self._window_ready:
            self._setup_window(h, w)
        if self._window_ready:
            self._read_trackbars()

        # Keep the raw image topic unannotated.
        if self._raw_pub.get_subscription_count() > 0:
            self._raw_pub.publish(self._to_image_msg(frame, 'bgr8'))

        # ── Apply ROI if set ─────────────────────────────────────────────────
        if self._roi_w > 0 and self._roi_h > 0:
            x0 = min(w - 1, max(0, self._roi_x))
            y0 = min(h - 1, max(0, self._roi_y))
            x1 = min(w, x0 + self._roi_w)
            y1 = min(h, y0 + self._roi_h)
            roi = frame[y0:y1, x0:x1]
            offset = (x0, y0)
        else:
            roi = frame
            offset = (0, 0)

        if self._target_color == 'tip':
            mask, debug = self._track_tip(roi, frame, offset, stamp)
        else:
            if self._target_color == 'black':
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                _, mask = cv2.threshold(gray, self._threshold, 255, cv2.THRESH_BINARY_INV)
            else:
                hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                mask = self._red_mask(hsv)

            # Light morphology to close small gaps and remove speckle noise.
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # ── Build debug overlay ───────────────────────────────────────────────
            debug = frame.copy()
            if self._roi_w > 0 and self._roi_h > 0:
                cv2.rectangle(debug, (offset[0], offset[1]),
                              (offset[0] + self._roi_w, offset[1] + self._roi_h),
                              (0, 255, 255), 2)

            valid = [c for c in contours
                     if self._min_area <= cv2.contourArea(c) <= self._max_area]

            if not valid:
                self.get_logger().warn(f'No {self._target_color} target found.', throttle_duration_sec=2.0)
            else:
                largest = max(valid, key=cv2.contourArea)
                # Shift contour back to full-frame coordinates.
                largest_shifted = largest + np.array(offset, dtype=np.int32)

                if len(largest_shifted) >= 3:
                    rect = cv2.minAreaRect(largest_shifted)
                    (cx, cy), (rw, rh), angle_deg = rect

                    # Long-axis angle, normalised to (−90°, 90°].
                    if rw < rh:
                        long_angle_deg = angle_deg + 90.0
                    else:
                        long_angle_deg = angle_deg
                    long_angle_deg = ((long_angle_deg + 90.0) % 180.0) - 90.0
                    theta_rad = math.radians(long_angle_deg)

                    self._pose_pub.publish(Pose2D(x=float(cx), y=float(cy), theta=theta_rad))

                    x_mm = self._sign_x * (float(cy) - self._origin_v) / self._px_per_mm
                    z_mm = self._sign_z * (float(cx) - self._origin_u) / self._px_per_mm
                    self._position_pub.publish(Point(x=x_mm, y=self._y_mm, z=z_mm))

                    box = cv2.boxPoints(rect).astype(np.int32)
                    cv2.drawContours(debug, [box], 0, (0, 255, 0), 2)
                    cv2.circle(debug, (int(cx), int(cy)), 5, (0, 0, 255), -1)

                    half_len = max(rw, rh) / 2.0
                    dx = half_len * math.cos(theta_rad)
                    dy = half_len * math.sin(theta_rad)
                    cv2.arrowedLine(debug,
                                    (int(cx), int(cy)),
                                    (int(cx + dx), int(cy + dy)),
                                    (255, 80, 0), 2, tipLength=0.25)
                    cv2.putText(debug,
                                f'({cx:.0f}, {cy:.0f})  {long_angle_deg:.1f}\xb0',
                                (int(cx) + 8, int(cy) - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        if self._recorder is not None:
            recorded = debug if self.get_parameter('record_overlay').value else frame
            self._recorder.submit(recorded)

        if self._debug_pub.get_subscription_count() > 0:
            self._debug_pub.publish(self._to_image_msg(debug, 'bgr8'))

        if self._show_window:
            if self._binary_mode:
                # Expand mask back to full frame for display.
                display_mask = np.zeros((h, w), dtype=np.uint8)
                ox, oy = offset
                display_mask[oy:oy + roi.shape[0], ox:ox + roi.shape[1]] = mask
                display = cv2.cvtColor(display_mask, cv2.COLOR_GRAY2BGR)
                cv2.putText(display, 'MASK MODE — press B to return',
                            (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
            else:
                display = debug
            cv2.imshow(_WIN, display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                rclpy.shutdown()
            elif key == ord('b') or key == ord('B'):
                self._binary_mode = not self._binary_mode

    def _track_tip(self, roi, frame, offset, stamp):
        detection, body_mask, marker_mask = detect_tip(
            roi, threshold=self._threshold, min_area=self._min_area,
            max_area=self._max_area, association=self._tip_association,
            stamp=stamp.sec + stamp.nanosec * 1e-9, offset=offset, **self._tip_settings)
        debug = frame.copy()
        if detection is None:
            cv2.putText(debug, 'TIP LOST / AMBIGUOUS - check body + marker masks',
                        (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        else:
            marker = detection.marker + np.array(offset)
            image_angle = math.atan2(detection.direction[1], detection.direction[0])
            marker, image_angle = self._tip_smoother.update(
                marker, image_angle, stamp.sec + stamp.nanosec * 1e-9)
            direction = np.array([math.cos(image_angle), math.sin(image_angle)])
            position, angle = calibrated_tip_pose(
                marker, direction, px_per_mm=self._px_per_mm,
                origin_u=self._origin_u, origin_v=self._origin_v,
                sign_x=self._sign_x, sign_z=self._sign_z, y_mm=self._y_mm,
                marker_offset_mm=self._marker_offset_mm)
            msg = PoseStamped()
            msg.header.stamp = stamp
            msg.header.frame_id = 'T'
            msg.pose.position = Point(x=float(position[0]), y=float(position[1]), z=float(position[2]))
            msg.pose.orientation.y = math.sin(angle / 2.0)
            msg.pose.orientation.w = math.cos(angle / 2.0)
            self._tip_pose_pub.publish(msg)
            # Existing tracker topics remain available to the panel/force mode.
            self._position_pub.publish(Point(x=float(position[0] * 1000),
                                             y=float(position[1] * 1000), z=float(position[2] * 1000)))
            self._pose_pub.publish(Pose2D(x=float(marker[0]), y=float(marker[1]),
                                         theta=image_angle))
            # Both arrows originate at the calibrated magnet centre. Invert
            # image-horizontal -> Z and image-vertical -> X, including flips.
            origin = np.array([
                self._origin_u + self._sign_z * position[2] * 1000 * self._px_per_mm,
                self._origin_v + self._sign_x * position[0] * 1000 * self._px_per_mm])
            desired = (self._desired_angle
                       if self._desired_angle_received is not None
                       and time.monotonic() - self._desired_angle_received <= 1.0 else None)
            draw_tip_axes(debug, origin, angle, desired, self._sign_x, self._sign_z)
            if not detection.marker_observed:
                cv2.putText(debug, f'BODY ONLY (marker age {detection.marker_age*1000:.0f} ms)',
                            (8, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 180, 255), 2)
        # Distinguish the marker from the white body in binary view.
        mask = body_mask.copy()
        mask[marker_mask != 0] = 127
        return mask, debug

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _to_image_msg(self, img: np.ndarray, encoding: str) -> Image:
        msg = Image()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'camera'
        msg.height, msg.width = img.shape[:2]
        msg.encoding = encoding
        msg.is_bigendian = False
        msg.step = msg.width * (3 if encoding == 'bgr8' else 1)
        # Assign the native ROS byte-array type to avoid per-byte Python conversion.
        data = array('B')
        data.frombytes(img.tobytes())
        msg.data = data
        return msg

    def destroy_node(self):
        if self._record_raw:
            self._stop_recording()
        if self._recorder is not None:
            self._recorder.close()
        self._camera.close()
        cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = FlirTrackerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
