"""Temporal association without treating absent camera data as fresh pose."""
import math

import cv2
import numpy as np
import pytest

from hybnetic_tracking.tip_tracking import TipAssociation, detect_tip
from test_tip_tracking import scene


def detect(tracker, time, **kwargs):
    frame, marker, axis = scene(**kwargs)
    return detect_tip(frame, association=tracker, stamp=time)[0], marker, axis


def test_needs_red_marker_to_initialize():
    detection, _, _ = detect(TipAssociation(), 1.0, marker=False)
    assert detection is None


def test_bridges_marker_loss_using_new_body_position_and_axis():
    tracker = TipAssociation()
    initial, _, _ = detect(tracker, 1.0)
    assert initial is not None and initial.marker_observed
    detection, expected, axis = detect(tracker, 1.05, marker=False,
                                       angle=math.radians(15), centre=(164, 163))
    assert detection is not None and not detection.marker_observed
    assert detection.marker_age == pytest.approx(0.05)
    np.testing.assert_allclose(detection.marker, expected, atol=2)
    assert detection.direction @ axis > 0.99


def test_marker_grace_expires_even_with_continuous_body_detections():
    tracker = TipAssociation(marker_grace=0.15)
    detect(tracker, 1.0)
    for stamp in (1.03, 1.06, 1.09, 1.12):
        assert detect(tracker, stamp, marker=False)[0] is not None
    assert detect(tracker, 1.16, marker=False)[0] is None
    recovered, _, _ = detect(tracker, 1.17)
    assert recovered.marker_observed and recovered.marker_age == 0


def test_no_body_produces_no_pose():
    tracker = TipAssociation()
    detect(tracker, 1.0)
    blank = np.full((320, 320, 3), 230, np.uint8)
    assert detect_tip(blank, association=tracker, stamp=1.03)[0] is None


def test_distant_detection_cannot_replace_active_target():
    tracker = TipAssociation()
    detect(tracker, 1.0)
    assert detect(tracker, 1.03, centre=(160, 240))[0] is None


def test_unrelated_marked_object_does_not_drop_the_existing_track():
    tracker = TipAssociation()
    a, _, _ = scene(centre=(160, 80))
    b, _, _ = scene(centre=(160, 230))
    assert detect_tip(a, association=tracker, stamp=1.0)[0] is not None
    detection = detect_tip(np.minimum(a, b), association=tracker, stamp=1.03)[0]
    assert detection is not None
    assert detection.centre[1] == pytest.approx(80, abs=1)


def test_does_not_guess_between_two_nearby_bodies():
    tracker = TipAssociation(max_jump=45)
    detect(tracker, 1.0)
    a, _, _ = scene(centre=(160, 130), marker=False)
    b, _, _ = scene(centre=(160, 190), marker=False)
    assert detect_tip(np.minimum(a, b), association=tracker, stamp=1.03)[0] is None


def test_marker_conflicting_with_previous_direction_is_rejected():
    tracker = TipAssociation()
    detect(tracker, 1.0)
    frame = np.full((320, 320, 3), 230, np.uint8)
    cv2.rectangle(frame, (135, 151), (185, 169), (20, 20, 20), -1)
    cv2.rectangle(frame, (125, 151), (134, 169), (0, 0, 200), -1)
    assert detect_tip(frame, association=tracker, stamp=1.03)[0] is None


def test_long_gap_requires_marker_again():
    tracker = TipAssociation()
    detect(tracker, 1.0)
    assert detect(tracker, 1.3, marker=False)[0] is None
    assert detect(tracker, 1.33)[0].marker_observed


def test_roi_shift_does_not_change_association_coordinates():
    tracker = TipAssociation(max_jump=5)
    frame, _, _ = scene()
    detect_tip(frame[80:240, 80:240], association=tracker, stamp=1.0, offset=(80, 80))
    detection = detect_tip(frame[100:240, 100:240], association=tracker,
                           stamp=1.03, offset=(100, 100))[0]
    assert detection is not None
    np.testing.assert_allclose(detection.marker + [100, 100], [190, 160], atol=1)


def test_marker_continuation_can_be_disabled():
    tracker = TipAssociation(marker_grace=0)
    detect(tracker, 1.0)
    assert detect(tracker, 1.03, marker=False)[0] is None


def test_continuation_publishes_only_while_body_is_measured_and_grace_valid():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from builtin_interfaces.msg import Time
    from hybnetic_tracking.flir_tracker_node import FlirTrackerNode
    from hybnetic_tracking.tip_tracking import TipPoseSmoother
    tracker = SimpleNamespace(
        _threshold=80, _min_area=50, _max_area=5000, _tip_settings={},
        _tip_association=TipAssociation(), _tip_smoother=TipPoseSmoother(),
        _px_per_mm=10, _origin_u=0, _origin_v=0, _sign_x=1, _sign_z=1,
        _y_mm=0, _marker_offset_mm=0, _tip_pose_pub=Mock(),
        _position_pub=Mock(), _pose_pub=Mock(),
        _desired_angle=None, _desired_angle_received=None)
    frame, _, _ = scene()
    FlirTrackerNode._track_tip(tracker, frame, frame, (0, 0), Time(sec=1))
    first_x = tracker._pose_pub.publish.call_args.args[0].x
    frame, _, _ = scene(centre=(164, 160), marker=False)
    FlirTrackerNode._track_tip(tracker, frame, frame, (0, 0), Time(sec=1, nanosec=50_000_000))
    assert tracker._tip_pose_pub.publish.call_count == 2
    assert tracker._pose_pub.publish.call_args.args[0].x > first_x
    assert tracker._tip_pose_pub.publish.call_args.args[0].header.stamp.nanosec == 50_000_000
    FlirTrackerNode._track_tip(tracker, frame, frame, (0, 0), Time(sec=1, nanosec=170_000_000))
    assert tracker._tip_pose_pub.publish.call_count == 2
    frame[:] = 230
    FlirTrackerNode._track_tip(tracker, frame, frame, (0, 0), Time(sec=1, nanosec=180_000_000))
    assert tracker._tip_pose_pub.publish.call_count == 2
