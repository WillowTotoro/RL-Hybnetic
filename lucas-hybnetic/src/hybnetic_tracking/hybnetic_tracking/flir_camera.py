#!/usr/bin/env python3
"""
flir_camera.py — FLIR Blackfly S USB3Vision camera interface.

Mirrors camera.py's interface exactly:
  open()         — connect and start streaming
  grab_frame()   — returns (H, W) uint8 grayscale numpy array, or None
  close()        — stop streaming and disconnect

Requires: sudo apt install libaravis-0.8-0 gir1.2-aravis-0.8
"""

import gi
gi.require_version('Aravis', '0.8')
from gi.repository import Aravis, GLib

import cv2
import numpy as np

_N_BUFFERS = 10


class FlirCamera:
    """
    Wraps a single FLIR USB3Vision camera via the aravis library.

    Usage:
        cam = FlirCamera(frame_rate=30.0)
        cam.open()
        frame = cam.grab_frame()   # numpy (H, W) uint8 grayscale
        cam.close()

    Context manager:
        with FlirCamera() as cam:
            frame = cam.grab_frame()
    """

    def __init__(self, frame_rate: float = 30.0, output_format: str = 'gray'):
        """
        output_format: 'gray' — returns (H, W) uint8 grayscale (for blob tracker)
                       'bgr'  — returns (H, W, 3) uint8 BGR colour (for colour tracker)
        """
        self._frame_rate = frame_rate
        self._output_format = output_format
        self._camera = None
        self._stream = None
        self._width = 0
        self._height = 0
        self._is_bayer = True   # False if camera falls back to Mono8

    def open(self):
        """Connect to the first available USB3Vision device and start streaming."""
        Aravis.update_device_list()
        n = Aravis.get_n_devices()
        if n == 0:
            raise RuntimeError(
                'No aravis-compatible camera found. '
                'Check USB connection and udev rule for vendor 1e10.')

        try:
            self._camera = Aravis.Camera.new(None)
        except GLib.Error as e:
            raise RuntimeError(f'Failed to open camera: {e}') from e

        cam = self._camera

        try:
            self._configure_pixel_format()
        except (GLib.Error, RuntimeError) as e:
            self._camera = None
            raise RuntimeError(
                f'Could not configure FLIR camera: {e}. '
                'Close other camera trackers/viewers. If a previous capture crashed, '
                'unplug and reconnect the camera, then start just one tracker.') from e

        try:
            cam.set_frame_rate(self._frame_rate)
        except GLib.Error as e:
            print(f'[FlirCamera] Could not set frame rate: {e}')

        _, _, self._width, self._height = cam.get_region()

        self._stream = cam.create_stream(None, None)
        payload = cam.get_payload()
        for _ in range(_N_BUFFERS):
            self._stream.push_buffer(Aravis.Buffer.new_allocate(payload))

        cam.start_acquisition()
        print(f'[FlirCamera] {cam.get_model_name()} '
              f'{self._width}x{self._height} @ {self._frame_rate} fps '
              f'({"Bayer" if self._is_bayer else "Mono8"})')

    def _configure_pixel_format(self):
        """Stop acquisition before configuring format; preserve access errors."""
        cam = self._camera
        cam.stop_acquisition()
        formats = cam.dup_available_pixel_formats_as_strings()
        if 'BayerRG8' in formats:
            selected = 'BayerRG8'
        elif 'Mono8' in formats:
            selected = 'Mono8'
        else:
            raise RuntimeError(f'Unsupported camera pixel formats: {formats}')
        if cam.get_pixel_format_as_string() != selected:
            cam.set_pixel_format_from_string(selected)
        self._is_bayer = selected == 'BayerRG8'

    def grab_frame(self) -> np.ndarray | None:
        """
        Return the latest frame as a (H, W) uint8 grayscale array, or None on failure.

        Timeout is 2× the frame period so a brief camera stall doesn't block
        the ROS2 executor for more than one missed frame.
        """
        if self._stream is None:
            return None

        timeout_us = int(2e6 / self._frame_rate)
        buf = self._stream.timeout_pop_buffer(timeout_us)

        if buf is None:
            print('[FlirCamera] Grab timed out.')
            return None

        # Drain completed frames without returning buffers during the drain:
        # otherwise a fast producer could keep extending the queue indefinitely.
        buffers = [buf]
        try:
            for _ in range(_N_BUFFERS - 1):
                pending = self._stream.try_pop_buffer()
                if pending is None:
                    break
                buffers.append(pending)

            latest = next((item for item in reversed(buffers)
                           if item.get_status() == Aravis.BufferStatus.SUCCESS), None)
            if latest is None:
                return None

            # Own the pixels before recycling any acquisition buffers.
            raw = np.frombuffer(bytes(latest.get_image_data()), dtype=np.uint8).copy()
            raw = raw.reshape(self._height, self._width)
        finally:
            for item in buffers:
                self._stream.push_buffer(item)

        if self._is_bayer:
            if self._output_format == 'bgr':
                return cv2.cvtColor(raw, cv2.COLOR_BayerBG2BGR)
            return cv2.cvtColor(raw, cv2.COLOR_BayerBG2GRAY)

        if self._output_format == 'bgr':
            return cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        return raw

    def close(self):
        """Stop acquisition and release the camera."""
        if self._camera is not None:
            try:
                self._camera.stop_acquisition()
            except GLib.Error:
                pass
            self._camera = None
            self._stream = None
            print('[FlirCamera] Disconnected.')

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *_):
        self.close()
