"""Directed marker tracking and image-to-controller coordinate regression tests."""
import math

import cv2
import numpy as np
import pytest

from hybnetic_tracking.tip_tracking import detect_tip, calibrated_tip_pose, TipPoseSmoother, TipAssociation


def scene(angle=0, marker=True, colour=(0, 0, 200), centre=(160, 160)):
    frame = np.full((320, 320, 3), 230, np.uint8)
    axis = np.array([math.cos(angle), math.sin(angle)])
    centre = np.asarray(centre, dtype=float)
    # Thin tether should disappear when opening the black mask.
    cv2.line(frame, tuple((centre - axis*100).astype(int)),
             tuple(centre.astype(int)), (20, 20, 20), 2)
    box = cv2.boxPoints((tuple(centre), (50, 18), math.degrees(angle)))
    cv2.fillConvexPoly(frame, box.astype(np.int32), (20, 20, 20))
    tip = centre + axis * 30
    if marker:
        box = cv2.boxPoints((tuple(tip), (10, 18), math.degrees(angle)))
        cv2.fillConvexPoly(frame, box.astype(np.int32), colour)
    return frame, tip, axis


@pytest.mark.parametrize('angle', np.linspace(-math.pi, math.pi, 17))
def test_marker_resolves_direction_through_full_rotation(angle):
    frame, expected, axis = scene(angle)
    detection, _, _ = detect_tip(frame)
    assert detection is not None
    np.testing.assert_allclose(detection.marker, expected, atol=1.5)
    assert np.dot(detection.direction, axis) > 0.99


def test_missing_marker_does_not_fall_back_to_black_body():
    frame, _, _ = scene(marker=False)
    assert detect_tip(frame)[0] is None


def test_chamber_edge_does_not_override_paired_body():
    frame, expected, _ = scene()
    cv2.rectangle(frame, (10, 10), (310, 90), (10, 10, 10), 3)
    detection, _, _ = detect_tip(frame)
    assert detection is not None
    np.testing.assert_allclose(detection.marker, expected, atol=1)


def test_two_marked_objects_are_rejected_as_ambiguous():
    a, _, _ = scene(centre=(160, 90))
    b, _, _ = scene(centre=(160, 230))
    assert detect_tip(np.minimum(a, b))[0] is None


def test_marker_on_side_is_not_a_directed_end():
    frame, _, _ = scene(marker=False)
    cv2.circle(frame, (160, 190), 7, (0, 0, 200), -1)
    assert detect_tip(frame)[0] is None


def test_red_tape_uses_wrapped_hue_range():
    frame, expected, _ = scene(colour=(0, 0, 200))
    assert detect_tip(frame, marker_h_low=90, marker_h_high=140)[0] is None
    detection, _, _ = detect_tip(frame)
    assert detection is not None
    np.testing.assert_allclose(detection.marker, expected, atol=1)


@pytest.mark.parametrize('sign_x', [-1, 1])
@pytest.mark.parametrize('sign_z', [-1, 1])
def test_position_and_orientation_use_same_axis_flips(sign_x, sign_z):
    direction = np.array([0.6, 0.8])
    position, angle = calibrated_tip_pose(
        [120, 140], direction, px_per_mm=10, origin_u=100, origin_v=100,
        sign_x=sign_x, sign_z=sign_z, y_mm=3, marker_offset_mm=1)
    np.testing.assert_allclose(position, [sign_x*0.0048, 0.003, sign_z*0.0026])
    np.testing.assert_allclose([math.sin(angle), math.cos(angle)],
                              [sign_x*0.8, sign_z*0.6])


def test_tracker_publishes_synchronized_calibrated_pose_with_roi_offset():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from builtin_interfaces.msg import Time
    from hybnetic_tracking.flir_tracker_node import FlirTrackerNode
    frame, marker, axis = scene()
    tracker = SimpleNamespace(
        _threshold=80, _min_area=50, _max_area=5000, _tip_settings={},
        _tip_association=TipAssociation(),
        _tip_smoother=TipPoseSmoother(),
        _px_per_mm=10, _origin_u=100, _origin_v=100, _sign_x=1, _sign_z=-1,
        _y_mm=4, _marker_offset_mm=0, _tip_pose_pub=Mock(),
        _position_pub=Mock(), _pose_pub=Mock(),
        _desired_angle=None, _desired_angle_received=None)
    stamp = Time(sec=10, nanosec=20)
    roi = frame[100:220, 90:240]
    FlirTrackerNode._track_tip(tracker, roi, frame, (90, 100), stamp)
    msg = tracker._tip_pose_pub.publish.call_args.args[0]
    expected, angle = calibrated_tip_pose(
        marker, axis, px_per_mm=10, origin_u=100, origin_v=100,
        sign_x=1, sign_z=-1, y_mm=4)
    np.testing.assert_allclose([msg.pose.position.x, msg.pose.position.y,
                               msg.pose.position.z], expected, atol=0.0001)
    assert msg.header.stamp == stamp and msg.header.frame_id == 'T'
    assert abs(msg.pose.orientation.y) == pytest.approx(1.0)
    tracker._tip_pose_pub.reset_mock()
    frame[:] = 230
    FlirTrackerNode._track_tip(tracker, frame, frame, (0, 0), stamp)
    tracker._tip_pose_pub.publish.assert_not_called()


def test_published_tip_positions_are_smoothed_and_loss_does_not_publish_hold():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from builtin_interfaces.msg import Time
    from hybnetic_tracking.flir_tracker_node import FlirTrackerNode
    tracker = SimpleNamespace(
        _threshold=80, _min_area=50, _max_area=5000, _tip_settings={},
        _tip_association=TipAssociation(),
        _tip_smoother=TipPoseSmoother(position_tau=0.08),
        _px_per_mm=10, _origin_u=0, _origin_v=0, _sign_x=1, _sign_z=1,
        _y_mm=0, _marker_offset_mm=0, _tip_pose_pub=Mock(),
        _position_pub=Mock(), _pose_pub=Mock(),
        _desired_angle=None, _desired_angle_received=None)
    frame, first, _ = scene()
    FlirTrackerNode._track_tip(tracker, frame, frame, (0, 0), Time(sec=1))
    frame, second, _ = scene(centre=(170, 160))
    FlirTrackerNode._track_tip(tracker, frame, frame, (0, 0), Time(sec=1, nanosec=40_000_000))
    expected_u = first[0] + (1-math.exp(-0.04/0.08)) * (second[0]-first[0])
    pixel = tracker._pose_pub.publish.call_args.args[0]
    metric = tracker._tip_pose_pub.publish.call_args.args[0]
    millimetres = tracker._position_pub.publish.call_args.args[0]
    assert pixel.x == pytest.approx(expected_u, abs=0.1)
    assert metric.pose.position.z == pytest.approx(pixel.x / 10 / 1000)
    assert millimetres.z == pytest.approx(metric.pose.position.z * 1000)
    assert metric.header.stamp.nanosec == 40_000_000
    frame[:] = 230
    FlirTrackerNode._track_tip(tracker, frame, frame, (0, 0), Time(sec=1, nanosec=80_000_000))
    assert tracker._tip_pose_pub.publish.call_count == 2
    assert tracker._position_pub.publish.call_count == 2
    assert tracker._pose_pub.publish.call_count == 2


@pytest.mark.parametrize('side', [-1, 1])
def test_off_axis_red_marker_only_selects_sign_not_angle(side):
    directions = []
    for sideways in (-8, 0, 8):
        frame = np.full((200, 240, 3), 230, np.uint8)
        cv2.rectangle(frame, (90, 90), (150, 110), (15, 15, 15), -1)
        cv2.circle(frame, (120 + side*40, 100 + sideways), 5, (0, 0, 200), -1)
        detection, _, _ = detect_tip(frame)
        assert detection is not None
        directions.append(detection.direction)
        np.testing.assert_allclose(detection.direction, [side, 0], atol=1e-10)
    np.testing.assert_allclose(directions[0], directions[-1], atol=1e-10)


def test_blue_marker_can_still_be_selected_explicitly():
    frame, expected, axis = scene(colour=(160, 45, 20))
    assert detect_tip(frame)[0] is None
    detection, _, _ = detect_tip(frame, marker_h_low=90, marker_h_high=140)
    assert detection is not None
    np.testing.assert_allclose(detection.marker, expected, atol=1)
    assert np.dot(detection.direction, axis) > 0.99


def test_debug_arrow_follows_black_axis_even_when_marker_is_off_centre(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from builtin_interfaces.msg import Time
    from hybnetic_tracking.flir_tracker_node import FlirTrackerNode
    frame = np.full((200, 240, 3), 230, np.uint8)
    cv2.rectangle(frame, (90, 90), (150, 110), (15, 15, 15), -1)
    cv2.circle(frame, (160, 108), 5, (0, 0, 200), -1)
    tracker = SimpleNamespace(
        _threshold=80, _min_area=50, _max_area=5000, _tip_settings={},
        _tip_association=TipAssociation(),
        _tip_smoother=TipPoseSmoother(position_tau=0, angle_tau=0),
        _px_per_mm=10, _origin_u=0, _origin_v=0, _sign_x=1, _sign_z=1,
        _y_mm=0, _marker_offset_mm=0, _tip_pose_pub=Mock(),
        _position_pub=Mock(), _pose_pub=Mock(),
        _desired_angle=None, _desired_angle_received=None)
    arrow = Mock(wraps=cv2.arrowedLine)
    monkeypatch.setattr(cv2, 'arrowedLine', arrow)
    FlirTrackerNode._track_tip(tracker, frame, frame, (0, 0), Time(sec=1))
    start, end = arrow.call_args.args[1:3]
    assert start[1] == end[1] == 108
    assert end[0] > start[0]
    assert tracker._pose_pub.publish.call_args.args[0].theta == pytest.approx(0)
