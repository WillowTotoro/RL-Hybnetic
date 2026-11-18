"""Encoder failures and backpressure must not reach camera callbacks."""
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from hybnetic_tracking import video_recorder as video


def test_stalled_encoder_has_bounded_queue_and_nonblocking_stop(tmp_path, monkeypatch):
    release = threading.Event()
    entered = threading.Event()
    def write(data):
        entered.set()
        release.wait(3)
        raise BrokenPipeError('encoder failed')
    process = Mock(stdin=SimpleNamespace(write=write, close=lambda: None))
    process.poll.return_value = 1
    monkeypatch.setattr(video.subprocess, 'Popen', lambda *a, **k: process)
    recorder = video.VideoRecorder(tmp_path / 'test.mp4', 8, 8, 30)
    frame = np.zeros((8, 8, 3), np.uint8)
    recorder.submit(frame)
    assert entered.wait(1)
    for _ in range(20):
        recorder.submit(frame)
    assert recorder._queue.qsize() <= 3
    assert recorder.dropped > 0
    recorder.stop()
    assert not recorder.active
    assert not recorder.finished  # Stop did not wait on the blocked pipe.
    release.set()
    recorder.close()
    assert recorder.finished
    assert 'encoder failed' in recorder.error


def test_missing_ffmpeg_is_reported_without_raising_to_submit(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise FileNotFoundError('ffmpeg missing')
    monkeypatch.setattr(video.subprocess, 'Popen', fail)
    recorder = video.VideoRecorder(tmp_path / 'missing.mp4', 8, 8, 30)
    recorder.close()
    recorder.submit(np.zeros((8, 8, 3), np.uint8))
    assert 'ffmpeg missing' in recorder.error


def test_real_ffmpeg_records_odd_frame_dimensions(tmp_path):
    import shutil
    import pytest
    if not shutil.which('ffmpeg'):
        pytest.skip('ffmpeg is not installed')
    recorder = video.VideoRecorder(tmp_path / 'odd.mp4', 65, 49, 30)
    for _ in range(3):
        recorder.submit(np.full((49, 65, 3), 100, np.uint8))
        time.sleep(0.04)
    recorder.stop()
    recorder._thread.join(timeout=10)
    assert recorder.finished
    assert recorder.error is None
    assert recorder.frames > 0
    assert recorder.filename.stat().st_size > 0
