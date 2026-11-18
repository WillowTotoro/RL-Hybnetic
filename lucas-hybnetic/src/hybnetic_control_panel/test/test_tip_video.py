"""Recording controls wait for tracker responses and reflect external changes."""
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

from rcl_interfaces.msg import ParameterType
from hybnetic_control_panel.tip_control_tab import TipControlTab


def tab():
    result = TipControlTab.__new__(TipControlTab)
    result._video_set_client = Mock()
    result._video_get_client = Mock()
    result._video_pending = None
    result._video_poll_at = float('inf')
    result._video_known = True
    result._video_recording = False
    result.video_button = Mock()
    result.video_status = Mock()
    return result


def test_start_requests_overlay_and_waits_for_confirmation():
    t = tab()
    future = Future()
    t._video_set_client.call_async.return_value = future
    t._toggle_video()
    request = t._video_set_client.call_async.call_args.args[0]
    assert {p.name: p.value.bool_value for p in request.parameters} == {
        'record_raw': True, 'record_overlay': True}
    assert not t._video_recording
    future.set_result(SimpleNamespace(result=SimpleNamespace(successful=True)))
    t._refresh_video()
    assert t._video_recording
    t.video_button.configure.assert_called_with(state='normal', text='Stop video')


def test_rejection_does_not_claim_recording():
    t = tab()
    future = Future()
    t._video_set_client.call_async.return_value = future
    t._toggle_video()
    future.set_result(SimpleNamespace(result=SimpleNamespace(successful=False, reason='finalizing')))
    t._refresh_video()
    assert not t._video_recording
    assert not t._video_known
    assert 'finalizing' in t.video_status.set.call_args.args[0]


def test_poll_reflects_recording_stopped_elsewhere_or_encoder_failure():
    t = tab()
    t._video_recording = True
    future = Future()
    future.set_result(SimpleNamespace(values=[SimpleNamespace(
        type=ParameterType.PARAMETER_BOOL, bool_value=False)]))
    t._video_pending = (future, 'get', 0, None)
    t._refresh_video()
    assert not t._video_recording
    t.video_button.configure.assert_called_with(state='normal', text='Start video')


def test_stop_does_not_change_overlay_or_control_mode():
    t = tab()
    t._video_recording = True
    t._toggle_video()
    request = t._video_set_client.call_async.call_args.args[0]
    assert {p.name: p.value.bool_value for p in request.parameters} == {'record_raw': False}


def test_timeout_recovers_to_polling():
    t = tab()
    future = Future()
    t._video_pending = (future, 'set', -10, True)
    t._refresh_video()
    assert future.cancelled()
    assert not t._video_known
    assert t._video_pending is None
