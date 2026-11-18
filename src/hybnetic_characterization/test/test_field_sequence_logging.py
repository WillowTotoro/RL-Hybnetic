"""Check measurement frames, missing feedback and cleanup independently of ROS discovery."""
import math
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from hybnetic_characterization.field_sequence_node import DEFAULTS, FieldSequenceNode


@pytest.fixture
def node():
    instance = FieldSequenceNode.__new__(FieldSequenceNode)
    instance.config = dict(DEFAULTS)
    instance.position_m = np.array([0.0, 0.0, 0.05])
    instance.rotation = np.eye(3)
    instance.offset = np.zeros(3)
    instance.sensor_scale = np.ones(3)
    instance.lock = threading.Lock()
    instance._data = {}
    instance._angles = [0.0, 0.0, math.pi, math.pi]
    instance._angle_times = [None] * 4
    instance._sensor_queue = []
    instance._sensor_index = 0
    instance._sent = instance._accepted = np.zeros(3)
    instance._run_start = None
    instance._stage = 'running'
    instance.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=0))
    return instance


def test_missing_current_is_nan_and_never_falls_back_to_command(node):
    now = time.monotonic()
    node._angle_times = [now] * 4
    node._data['inputs'] = (now, [0.0, 0.0, math.pi, math.pi, 2.0])
    row = dict(zip(node._columns(), node._row(now, np.zeros(3), None)))
    assert row['actual_model_valid'] == 0
    assert math.isnan(row['actual_current_A'])
    assert math.isnan(row['model_actual_Bx_mT'])
    assert row['commanded_current_A'] == 2.0
    assert row['actual_m3_deg'] == pytest.approx(180)
    assert np.isfinite(row['model_command_Bx_mT'])
    assert len(row) == len(node._columns())


def test_actual_model_requires_fresh_feedback_and_sensor_is_invalid_when_stale(node):
    now = time.monotonic()
    node._angle_times = [now] * 4
    node._data['current'] = (now, 0.0)
    node._data['sensor'] = (now - 2.0, (1, [1, 2, 3], [1, 2, 3]))
    row = dict(zip(node._columns(), node._row(now, np.zeros(3), None)))
    assert row['actual_model_valid'] == 1
    assert np.isfinite(row['model_actual_Bx_mT'])
    assert row['sensor_valid'] == 0
    assert math.isnan(row['sensor_workspace_Bx_mT'])
    assert row['sensor_sample_index'] == 1


def test_sensor_offset_rotation_and_raw_samples_are_retained(node):
    node.rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    node.offset = np.array([1, 0, 0])
    node._store_sensor([4, 2, 1])
    node._store_sensor([5, 3, 2])
    writer = Mock()
    node._drain_sensor(writer)
    rows = [call.args[0] for call in writer.writerow.call_args_list]
    assert len(rows) == 2
    assert rows[0][0] == 1
    assert rows[0][3:] == [4, 2, 1, -2, 3, 1]
    assert rows[1][0] == 2
    assert node._sensor_queue == []


def test_sensor_scale_is_applied_in_sensor_axes_after_offset(node):
    node.rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    node.offset = np.array([1, 0, 0])
    node.sensor_scale = np.array([2, 3, 4])
    node._store_sensor([4, 2, 1])
    _, (_, raw, transformed) = node._data['sensor']
    assert raw == [4, 2, 1]
    assert transformed == [-6, 6, 4]


@pytest.mark.parametrize('scale', [[1, 1], [1, 0, 1], [1, -1, 1],
                                   [1, float('nan'), 1], [1, float('inf'), 1]])
def test_invalid_sensor_scale_is_rejected(node, scale):
    node.config['sensor_scale'] = scale
    with pytest.raises(ValueError, match='sensor_scale'):
        node._validate_config()


def test_cleanup_attempts_coil_disable_even_if_controller_stop_fails(node):
    node._pending = None
    node._owned_control = node._owned_coil = True
    node._set_parameters = Mock(side_effect=RuntimeError('unavailable'))
    node._disable_client = Mock()
    node._wait_future = Mock(return_value=SimpleNamespace(success=True))
    with pytest.raises(RuntimeError, match='Controller stop failed'):
        node._cleanup()
    node._disable_client.call_async.assert_called_once()
    assert not node._owned_coil


def test_sensor_frame_validation_rejects_non_rotation(node):
    node.config['sensor_rotation'] = [1.0] * 9
    with pytest.raises(ValueError, match='orthonormal'):
        node._validate_config()


def test_sensor_signed_axis_mapping(node):
    node.config['sensor_rotation'] = [0., 0., -1., 1., 0., 0., 0., 1., 0.]
    node._validate_config()
    node.rotation = np.array(node.config['sensor_rotation']).reshape(3, 3)
    node._store_sensor([2, 3, 5])
    _, (_, raw, transformed) = node._data['sensor']
    assert raw == [2, 3, 5]
    assert transformed == [-5, 2, 3]


def test_continuous_sensor_loop_keeps_buffered_samples(node):
    node.stop_event = threading.Event()
    node._sensor = Mock()
    readings = iter([(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)])

    def read():
        try:
            return next(readings)
        except StopIteration:
            node.stop_event.set()
            return None

    node._sensor.read_one.side_effect = read
    node._sensor_loop()
    assert [sample[1][1] for sample in node._sensor_queue] == [[1, 2, 3], [4, 5, 6]]
    node._sensor.read_one_fresh.assert_not_called()
