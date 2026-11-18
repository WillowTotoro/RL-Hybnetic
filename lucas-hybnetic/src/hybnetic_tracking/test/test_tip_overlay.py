"""Verify overlay calibration, especially camera axis flips."""
import math

import numpy as np
import pytest

from hybnetic_tracking.tip_overlay import draw_tip_axes, image_axis
from hybnetic_tracking.tip_tracking import calibrated_tip_pose


@pytest.mark.parametrize('sign_x,sign_z', [(1, 1), (1, -1), (-1, 1), (-1, -1)])
@pytest.mark.parametrize('angle', [0, math.pi / 2, math.pi, 3 * math.pi / 2, 0.37])
def test_overlay_axis_round_trips_camera_calibration(sign_x, sign_z, angle):
    direction = image_axis(angle, sign_x, sign_z)
    _, recovered = calibrated_tip_pose(
        np.array([10, 20]), direction, px_per_mm=5, origin_u=0, origin_v=0,
        sign_x=sign_x, sign_z=sign_z, y_mm=0)
    assert math.sin(recovered) == pytest.approx(math.sin(angle))
    assert math.cos(recovered) == pytest.approx(math.cos(angle))


def test_arrows_share_origin_and_point_to_projected_axes():
    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    draw_tip_axes(frame, np.array([200, 200]), 0, math.pi / 2, 1, -1)
    np.testing.assert_array_equal(frame[200, 150], [0, 200, 0])
    np.testing.assert_array_equal(frame[250, 200], [255, 180, 0])
    # No detection box is drawn.
    assert not frame[220, 220].any()


def test_missing_desired_angle_has_no_desired_arrow():
    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    draw_tip_axes(frame, np.array([200, 200]), 0, None, 1, -1)
    assert not frame[250, 200].any()


@pytest.mark.parametrize('overlay', [True, False])
def test_recorder_receives_selected_frame_without_changing_raw_topic(overlay):
    from io import BytesIO
    from types import SimpleNamespace
    from unittest.mock import Mock
    from hybnetic_tracking.flir_tracker_node import FlirTrackerNode
    raw = np.zeros((4, 4, 3), np.uint8)
    annotated = np.full_like(raw, 42)
    submitted = []
    tracker = SimpleNamespace(
        _camera=SimpleNamespace(grab_frame=lambda: raw),
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: None)),
        _show_window=False, _window_ready=False,
        _raw_pub=Mock(), _debug_pub=Mock(),
        _roi_w=0, _roi_h=0, _target_color='tip',
        _track_tip=lambda *args: (np.zeros((4, 4), np.uint8), annotated),
        _recorder=SimpleNamespace(submit=lambda frame: submitted.append(frame.copy())),
        get_parameter=lambda name: SimpleNamespace(value=overlay),
        _to_image_msg=lambda frame, encoding: frame.copy())
    tracker._raw_pub.get_subscription_count.return_value = 1
    tracker._debug_pub.get_subscription_count.return_value = 1
    FlirTrackerNode._tick(tracker)
    np.testing.assert_array_equal(submitted[0], annotated if overlay else raw)
    np.testing.assert_array_equal(tracker._raw_pub.publish.call_args.args[0], raw)
