"""Camera queue regression checks without camera hardware."""
from collections import deque
import unittest

import numpy as np

from hybnetic_tracking.flir_camera import Aravis, FlirCamera


class Buffer:
    def __init__(self, value, valid=True, size=4):
        self.data = bytearray([value] * size)
        self.valid = valid

    def get_status(self):
        return Aravis.BufferStatus.SUCCESS if self.valid else None

    def get_image_data(self):
        return self.data


class Stream:
    def __init__(self, buffers):
        self.pending = deque(buffers)
        self.returned = []

    def timeout_pop_buffer(self, timeout):
        return self.try_pop_buffer()

    def try_pop_buffer(self):
        return self.pending.popleft() if self.pending else None

    def push_buffer(self, buf):
        self.returned.append(buf)
        buf.data[:] = bytes(len(buf.data))


class CameraQueueTest(unittest.TestCase):
    def camera(self, buffers):
        camera = FlirCamera()
        camera._is_bayer = False
        camera._width = camera._height = 2
        camera._stream = Stream(buffers)
        return camera

    def test_newest_frame_and_owned_pixels(self):
        buffers = [Buffer(1), Buffer(2), Buffer(3)]
        camera = self.camera(buffers)
        np.testing.assert_array_equal(camera.grab_frame(), np.full((2, 2), 3))
        self.assertEqual(camera._stream.returned, buffers)

    def test_newest_valid_frame(self):
        buffers = [Buffer(1), Buffer(2), Buffer(3, valid=False)]
        camera = self.camera(buffers)
        np.testing.assert_array_equal(camera.grab_frame(), np.full((2, 2), 2))
        self.assertEqual(camera._stream.returned, buffers)

    def test_all_failed_buffers_recycled(self):
        buffers = [Buffer(1, valid=False), Buffer(2, valid=False)]
        camera = self.camera(buffers)
        self.assertIsNone(camera.grab_frame())
        self.assertEqual(camera._stream.returned, buffers)

    def test_bad_shape_still_recycles_buffers(self):
        buffers = [Buffer(1), Buffer(2, size=3)]
        camera = self.camera(buffers)
        with self.assertRaises(ValueError):
            camera.grab_frame()
        self.assertEqual(camera._stream.returned, buffers)

    def test_empty_queue(self):
        self.assertIsNone(self.camera([]).grab_frame())


class CameraConfigurationTest(unittest.TestCase):
    def camera(self, formats, current):
        from unittest.mock import Mock
        camera = FlirCamera()
        camera._camera = Mock()
        camera._camera.dup_available_pixel_formats_as_strings.return_value = formats
        camera._camera.get_pixel_format_as_string.return_value = current
        return camera

    def test_stop_before_format_change(self):
        from unittest.mock import call
        camera = self.camera(['BayerRG8', 'Mono8'], 'Mono8')
        camera._configure_pixel_format()
        self.assertEqual(camera._camera.method_calls, [
            call.stop_acquisition(), call.dup_available_pixel_formats_as_strings(),
            call.get_pixel_format_as_string(), call.set_pixel_format_from_string('BayerRG8')])
        self.assertTrue(camera._is_bayer)

    def test_skip_redundant_format_write(self):
        camera = self.camera(['BayerRG8'], 'BayerRG8')
        camera._configure_pixel_format()
        camera._camera.set_pixel_format_from_string.assert_not_called()

    def test_mono_camera(self):
        camera = self.camera(['Mono8'], 'Mono8')
        camera._configure_pixel_format()
        self.assertFalse(camera._is_bayer)

    def test_access_error_does_not_trigger_mono_fallback(self):
        from hybnetic_tracking.flir_camera import GLib
        camera = self.camera(['BayerRG8', 'Mono8'], 'Mono8')
        camera._camera.set_pixel_format_from_string.side_effect = GLib.Error('access-denied')
        with self.assertRaises(GLib.Error):
            camera._configure_pixel_format()
        camera._camera.set_pixel_format_from_string.assert_called_once_with('BayerRG8')
