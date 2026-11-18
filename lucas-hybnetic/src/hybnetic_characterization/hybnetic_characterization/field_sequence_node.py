"""Standalone field-response experiment using /control_mode's field mode.

ROS feedback spins independently of experiment scheduling and serial reads.
CSV values use mT, degrees, A and seconds. Sample times are host receipt times,
not hardware acquisition timestamps; source ages expose asynchronous feedback.
"""
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import signal
import threading
import time
import uuid

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Vector3
from hybnetic_interfaces.msg import ControlStatus, MagneticInputs
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import GetParameters, SetParametersAtomically
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, String
from std_srvs.srv import Trigger

from field_model.field_models import calculate_total_field
from .field_sequence import FieldSequence
from .motor_control import FEEDBACK_NAME_TO_IDX
from .sensor import Sensor


DEFAULTS = {
    'sequence': 'both',
    'level_1_mT': [5.0, 0.0, 0.0],
    'level_2_mT': [10.0, 0.0, 0.0],
    'position_mm': [0.0, 0.0, 50.0],
    'initial_hold_s': 2.0,
    'step_hold_s': 3.0,
    'ramp_duration_s': 3.0,
    'ramp_hold_s': 2.0,
    'final_hold_s': 2.0,
    'repeats': 1,
    'command_rate_hz': 20.0,
    'log_rate_hz': 50.0,
    'startup_timeout_s': 10.0,
    'service_timeout_s': 5.0,
    'feedback_timeout_s': 1.0,
    'sensor_timeout_s': 0.5,
    'sensor_source': 'serial',  # serial, topic or none
    'sensor_port': '/dev/ttyACM0',
    'sensor_topic': '/hybnetic/field_sensor',
    'sensor_topic_units': 'mT',
    'sensor_rotation': [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    'sensor_offset_mT': [0.0, 0.0, 0.0],
    'sensor_scale': [1.0, 1.0, 1.0],
    'manage_coil': True,
    'output_dir': 'measurements/field_sequences',
    'label': 'field_response',
}


def parameter(name, value):
    """Build a ROS parameter message for an atomic controller update."""
    if isinstance(value, str):
        pv = ParameterValue(type=ParameterType.PARAMETER_STRING, string_value=value)
    else:
        pv = ParameterValue(type=ParameterType.PARAMETER_DOUBLE_ARRAY,
                            double_array_value=[float(v) for v in value])
    return Parameter(name=name, value=pv)


class FieldSequenceNode(Node):
    """Own experiment scheduling and logging while the existing controller drives."""

    def __init__(self, **kwargs):
        """Declare the program, subscribers, sensor source and controller clients."""
        super().__init__('field_sequence', **kwargs)
        self.config = {}
        for name, default in DEFAULTS.items():
            self.declare_parameter(name, default)
            self.config[name] = self.get_parameter(name).value
        c = self.config
        self.program = FieldSequence(
            c['sequence'], c['level_1_mT'], c['level_2_mT'], c['initial_hold_s'],
            c['step_hold_s'], c['ramp_duration_s'], c['final_hold_s'], c['repeats'],
            ramp_hold_s=c['ramp_hold_s'])
        self._validate_config()
        self.position_m = np.asarray(c['position_mm'], dtype=float) / 1000.0
        self.rotation = np.asarray(c['sensor_rotation'], dtype=float).reshape(3, 3)
        self.offset = np.asarray(c['sensor_offset_mT'], dtype=float)
        self.sensor_scale = np.asarray(c['sensor_scale'], dtype=float)
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self._data = {}
        self._angles = [math.nan] * 4
        self._angle_times = [None] * 4
        self._sensor_queue = []
        self._sensor_index = 0
        self._sensor = None
        self._sensor_thread = None
        self._pending = None
        self._pending_field = None
        self._pending_time = None
        self._sent = np.full(3, math.nan)
        self._accepted = np.full(3, math.nan)
        self._run_start = None
        self._owned_control = False
        self._owned_coil = False
        self._stage = 'startup'
        self._hardware = None
        self._path = None

        self._position_pub = self.create_publisher(Point, '/hybnetic/field_position', 1)
        self._status_pub = self.create_publisher(String, '/hybnetic/field_sequence/status', 1)
        self._get_client = self.create_client(GetParameters, '/control_mode/get_parameters')
        self._set_client = self.create_client(
            SetParametersAtomically, '/control_mode/set_parameters_atomically')
        self._enable_client = self.create_client(Trigger, '/coil_canopen/enable')
        self._disable_client = self.create_client(Trigger, '/coil_canopen/disable')
        self.create_subscription(JointState, '/joint_states', self._on_joints, 10)
        self.create_subscription(MagneticInputs, '/hybnetic/magnetic_inputs', self._on_inputs, 10)
        self.create_subscription(Float64, '/hybnetic/actual_coil_current', self._on_current, 10)
        self.create_subscription(Vector3, '/hybnetic/desired_field_vector', self._on_field, 10)
        self.create_subscription(ControlStatus, '/hybnetic/control_status', self._on_control_status, 10)
        if c['sensor_source'] == 'topic':
            self.create_subscription(Vector3, c['sensor_topic'], self._on_sensor, 10)

    def _validate_config(self):
        c = self.config
        for name in ('position_mm', 'sensor_offset_mT', 'sensor_scale'):
            vector = np.asarray(c[name], dtype=float)
            if vector.shape != (3,) or not np.isfinite(vector).all():
                raise ValueError(f'{name} must contain three finite values')
        for name in ('command_rate_hz', 'log_rate_hz', 'startup_timeout_s',
                     'service_timeout_s', 'feedback_timeout_s', 'sensor_timeout_s'):
            if not np.isfinite(c[name]) or c[name] <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if c['sensor_source'] not in ('serial', 'topic', 'none'):
            raise ValueError('sensor_source must be serial, topic or none')
        if c['sensor_topic_units'] not in ('mT', 'T'):
            raise ValueError('sensor_topic_units must be mT or T')
        if np.any(np.asarray(c['sensor_scale'], dtype=float) <= 0):
            raise ValueError('sensor_scale entries must be positive')
        rotation = np.asarray(c['sensor_rotation'], dtype=float)
        if rotation.shape != (9,) or not np.isfinite(rotation).all():
            raise ValueError('sensor_rotation must contain nine finite values')
        rotation = rotation.reshape(3, 3)
        # Signed axis conventions may change handedness (determinant -1).
        # Scaling still belongs in sensor_scale, not this orthonormal mapping.
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6):
            raise ValueError('sensor_rotation must be an orthonormal axis mapping')

    def _remember(self, key, value):
        with self.lock:
            self._data[key] = (time.monotonic(), value)

    def _on_joints(self, msg):
        now = time.monotonic()
        with self.lock:
            for name, value in zip(msg.name, msg.position):
                if name in FEEDBACK_NAME_TO_IDX and math.isfinite(value):
                    index = FEEDBACK_NAME_TO_IDX[name]
                    self._angles[index] = float(value)
                    self._angle_times[index] = now

    def _on_inputs(self, msg):
        values = list(msg.magnet_angles) + [msg.coil_current]
        if len(values) == 5 and np.isfinite(values).all():
            self._remember('inputs', values)

    def _on_current(self, msg):
        if math.isfinite(msg.data):
            self._remember('current', float(msg.data))

    def _on_field(self, msg):
        values = [msg.x, msg.y, msg.z]
        if np.isfinite(values).all():
            self._remember('field', values)

    def _on_control_status(self, msg):
        self._remember('control_status', (msg.mode, msg.active))

    def _on_sensor(self, msg):
        scale = 1000.0 if self.config['sensor_topic_units'] == 'T' else 1.0
        self._store_sensor(np.array([msg.x, msg.y, msg.z]) * scale)

    def _store_sensor(self, raw):
        if not np.isfinite(raw).all():
            return
        now = time.monotonic()
        transformed = self.rotation @ (self.sensor_scale * (np.asarray(raw) - self.offset))
        with self.lock:
            self._sensor_index += 1
            sample = (self._sensor_index, list(raw), list(transformed))
            self._data['sensor'] = (now, sample)
            self._sensor_queue.append((now, sample))

    def _sensor_loop(self):
        while not self.stop_event.is_set():
            try:
                # Continuous recording must consume queued samples, not flush
                # them whenever the host briefly falls behind.
                reading = self._sensor.read_one()
                if reading is not None:
                    self._store_sensor(reading)
                else:
                    self.stop_event.wait(0.02)
            except Exception as exc:
                self.get_logger().error(f'Sensor read failed: {exc}')
                return

    def _status(self, text):
        self.get_logger().info(text)
        self._status_pub.publish(String(data=text))

    def _wait_service(self, client):
        deadline = time.monotonic() + self.config['startup_timeout_s']
        while not client.wait_for_service(timeout_sec=0.1):
            if self.stop_event.is_set():
                raise InterruptedError('experiment interrupted')
            if time.monotonic() >= deadline:
                raise RuntimeError(f'Service unavailable: {client.srv_name}')

    def _wait_future(self, future):
        # ROS spins in another thread. A submitted startup/cleanup request is
        # awaited even on interruption, so its eventual effect can be cleaned up.
        deadline = time.monotonic() + self.config['service_timeout_s']
        while not future.done():
            if time.monotonic() >= deadline:
                raise RuntimeError('controller/coil service response timed out')
            time.sleep(0.01)
        result = future.result()
        if result is None:
            raise RuntimeError('empty service response')
        return result

    def _set_parameters(self, params):
        result = self._wait_future(self._set_client.call_async(
            SetParametersAtomically.Request(parameters=params))).result
        if not result.successful:
            raise RuntimeError(f'Controller rejected update: {result.reason}')

    def _publish_position(self):
        self._position_pub.publish(Point(x=float(self.position_m[0]),
                                         y=float(self.position_m[1]), z=float(self.position_m[2])))

    def _preflight(self):
        self._wait_service(self._get_client)
        self._wait_service(self._set_client)
        values = self._wait_future(self._get_client.call_async(
            GetParameters.Request(names=['mode', 'hardware_mode']))).values
        if len(values) != 2 or values[0].type != ParameterType.PARAMETER_STRING:
            raise RuntimeError('control_mode does not expose the expected parameters')
        if values[0].string_value != 'off':
            raise RuntimeError('Start with /control_mode mode=off; another mode is active')
        self._hardware = bool(values[1].bool_value)
        motor_topic = '/el6_canopen/cmd' if self._hardware else '/arm_controller/commands'
        for topic, expected in (('/hybnetic/field_position', 1),
                                ('/hybnetic/magnetic_inputs', 1), (motor_topic, 1)):
            if self.count_publishers(topic) > expected:
                raise RuntimeError(f'Competing publishers on {topic}; launch with control_panel:=false '
                                   'and position_control:=false, and stop other characterization nodes')
        if self._hardware and self.config['manage_coil']:
            self._wait_service(self._enable_client)
            self._wait_service(self._disable_client)
            self._owned_coil = True
            response = self._wait_future(self._enable_client.call_async(Trigger.Request()))
            if not response.success:
                raise RuntimeError(f'Coil enable failed: {response.message}')
        if self.config['sensor_source'] == 'serial':
            self._sensor = Sensor(port=self.config['sensor_port'])
            self._sensor.open()
            self._sensor_thread = threading.Thread(target=self._sensor_loop, daemon=True)
            self._sensor_thread.start()
        deadline = time.monotonic() + self.config['startup_timeout_s']
        while True:
            if self.stop_event.is_set():
                raise InterruptedError('experiment interrupted')
            self._publish_position()
            now = time.monotonic()
            with self.lock:
                angles_ready = all(t is not None and now - t < self.config['feedback_timeout_s']
                                   for t in self._angle_times)
                current = self._data.get('current')
                sensor = self._data.get('sensor')
            current_ready = current and now - current[0] < self.config['feedback_timeout_s']
            sensor_ready = (self.config['sensor_source'] == 'none'
                            or sensor and now - sensor[0] < self.config['sensor_timeout_s'])
            if angles_ready and current_ready and sensor_ready:
                return
            if now >= deadline:
                raise RuntimeError('Fresh magnet angles, actual current or sensor readings missing; '
                                   'use sensor_source:=none for a sensor-free simulation')
            time.sleep(0.05)

    def _check_pending(self):
        if self._pending is None:
            return
        if self._pending.done():
            response = self._pending.result()
            if response is None or not response.result.successful:
                reason = response.result.reason if response else 'empty service response'
                raise RuntimeError(f'Field update failed: {reason}')
            self._accepted = self._pending_field.copy()
            self._pending = None
        elif time.monotonic() - self._pending_time > self.config['service_timeout_s']:
            raise RuntimeError('Field update acknowledgement timed out')

    def _send_field(self, field_mT):
        if self._pending is not None or np.array_equal(field_mT, self._sent):
            return
        self._pending_field = np.asarray(field_mT, dtype=float).copy()
        self._pending_time = time.monotonic()
        self._pending = self._set_client.call_async(SetParametersAtomically.Request(parameters=[
            parameter('field.desired_field', self._pending_field / 1000.0)]))
        self._sent = self._pending_field.copy()

    def _snapshot(self, now):
        with self.lock:
            data = dict(self._data)
            angles = list(self._angles)
            times = list(self._angle_times)
        ages = [max(0.0, now - t) if t is not None else math.inf for t in times]
        return data, angles, max(ages)

    def _check_feedback(self, now):
        data, _, angle_age = self._snapshot(now)
        current = data.get('current')
        status = data.get('control_status')
        if angle_age > self.config['feedback_timeout_s'] or (
                not current or now - current[0] > self.config['feedback_timeout_s']):
            raise RuntimeError('Actuator feedback became stale')
        if status and status[0] >= self._run_start and status[1][0] != 'field':
            self._owned_control = False
            raise RuntimeError('Another controller mode replaced field mode')
        if self._run_start is not None and now - self._run_start > self.config['feedback_timeout_s']:
            if not status or now - status[0] > self.config['feedback_timeout_s']:
                raise RuntimeError('Field controller status became stale')

    @staticmethod
    def _columns():
        columns = ['elapsed_s', 'monotonic_s', 'ros_time_s', 'utc_time', 'stage',
                   'sequence', 'cycle', 'segment', 'segment_elapsed_s']
        for prefix in ('sequence', 'sent', 'accepted', 'controller', 'model_command',
                       'model_actual', 'sensor_raw', 'sensor_workspace'):
            columns.extend(f'{prefix}_B{axis}_mT' for axis in 'xyz')
        for prefix in ('commanded', 'actual'):
            columns.extend(f'{prefix}_m{i}_deg' for i in range(1, 5))
            columns.append(f'{prefix}_current_A')
        columns.extend(['command_age_s', 'controller_field_age_s', 'angles_age_s',
                        'current_age_s', 'sensor_age_s', 'sensor_sample_index',
                        'actual_model_valid', 'sensor_valid'])
        return columns

    def _row(self, now, target, segment):
        data, angles, angle_age = self._snapshot(now)
        nan3 = [math.nan] * 3

        def sample(key, default):
            value = data.get(key)
            return (value[1], max(0.0, now - value[0])) if value else (default, math.inf)

        inputs, command_age = sample('inputs', [math.nan] * 5)
        current, current_age = sample('current', math.nan)
        controller_field, controller_age = sample('field', nan3)
        sensor, sensor_age = sample('sensor', (0, nan3, nan3))
        timeout = self.config['feedback_timeout_s']
        actual_valid = angle_age <= timeout and current_age <= timeout
        actual_model = (calculate_total_field(angles, current, self.position_m) * 1000.0
                        if actual_valid else nan3)
        command_model = (calculate_total_field(inputs[:4], inputs[4], self.position_m) * 1000.0
                         if command_age <= timeout else nan3)
        sensor_valid = sensor_age <= self.config['sensor_timeout_s']
        elapsed = now - self._run_start if self._run_start is not None else ''
        row = [elapsed, now, self.get_clock().now().nanoseconds * 1e-9,
               datetime.now(timezone.utc).isoformat(timespec='milliseconds'), self._stage,
               segment.sequence if segment else '', segment.cycle if segment else '',
               segment.label if segment else '', elapsed - segment.start_s if segment else '']
        for vector in (target, self._sent, self._accepted,
                       np.asarray(controller_field) * 1000.0, command_model, actual_model,
                       sensor[1] if sensor_valid else nan3, sensor[2] if sensor_valid else nan3):
            row.extend(vector)
        row.extend(math.degrees(v) for v in inputs[:4])
        row.append(inputs[4])
        row.extend(math.degrees(v) if angle_age <= timeout else math.nan for v in angles)
        row.append(current if current_age <= timeout else math.nan)
        row.extend([command_age, controller_age, angle_age, current_age, sensor_age,
                    sensor[0], int(actual_valid), int(sensor_valid)])
        return row

    def _drain_sensor(self, writer):
        with self.lock:
            pending, self._sensor_queue = self._sensor_queue, []
        for received, sample in pending:
            index, raw, transformed = sample
            elapsed = received - self._run_start if self._run_start is not None else ''
            writer.writerow([index, elapsed, received] + raw + transformed)

    def _cleanup(self):
        # Finish any in-flight target update before sending off; every controller
        # request uses the same atomic service and never commands actuators here.
        errors = []
        if self._pending is not None:
            try:
                self._wait_future(self._pending)
            except Exception as exc:
                self.get_logger().error(f'Pending command cleanup: {exc}')
        if self._owned_control:
            try:
                self._set_parameters([parameter('mode', 'off')])
                self._owned_control = False
            except Exception as exc:
                errors.append(f'Controller stop failed: {exc}')
        if self._owned_coil:
            try:
                response = self._wait_future(self._disable_client.call_async(Trigger.Request()))
                if not response.success:
                    raise RuntimeError(response.message)
                self._owned_coil = False
            except Exception as exc:
                errors.append(f'Coil disable failed: {exc}')
        if errors:
            raise RuntimeError('; '.join(errors))

    def run(self):
        """Run the configured program and return a process exit code."""
        c = self.config
        directory = Path(c['output_dir']).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        label = ''.join(char if char.isalnum() or char in '-_' else '_' for char in c['label'])
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        self._path = directory / f'{label}_{stamp}_{uuid.uuid4().hex[:6]}'
        metadata = {'parameters': c, 'planned_duration_s': self.program.duration_s,
                    'frame': 'workspace/T-frame (rego_link)',
                    'timestamps': 'host receipt time; serial sensor has no acquisition timestamp',
                    'sensor_transform': 'B_workspace_mT = R @ (scale * (B_raw_mT - offset_mT))'}
        error = ''
        code = 0
        self._status(f'Field experiment: {self.program.duration_s:.1f} s; output {self._path}.csv')
        with self._path.with_suffix('.csv').open('x', newline='') as log_file, \
                Path(str(self._path) + '.sensor.csv').open('x', newline='') as sensor_file:
            writer = csv.writer(log_file)
            writer.writerow(self._columns())
            sensor_writer = csv.writer(sensor_file)
            sensor_writer.writerow(['sample_index', 'elapsed_s', 'monotonic_s',
                                    'raw_Bx_mT', 'raw_By_mT', 'raw_Bz_mT',
                                    'workspace_Bx_mT', 'workspace_By_mT', 'workspace_Bz_mT'])
            try:
                self._preflight()
                if self.stop_event.is_set():
                    raise InterruptedError('experiment interrupted')
                self._publish_position()
                self._owned_control = True
                self._set_parameters([parameter('field.desired_field', [0.0] * 3),
                                      parameter('mode', 'field')])
                self._sent = np.zeros(3)
                self._accepted = np.zeros(3)
                self._run_start = time.monotonic()
                self._stage = 'running'
                next_command = next_log = next_flush = self._run_start
                last_segment = None
                while True:
                    now = time.monotonic()
                    elapsed = now - self._run_start
                    if self.stop_event.is_set():
                        raise InterruptedError('experiment interrupted')
                    self._check_pending()
                    self._check_feedback(now)
                    target, segment = self.program.sample(elapsed)
                    if segment != last_segment and segment is not None:
                        self._status(f'{segment.sequence} cycle {segment.cycle}: {segment.label}')
                        last_segment = segment
                    if now >= next_command:
                        self._publish_position()
                        self._send_field(target)
                        next_command = now + 1.0 / c['command_rate_hz']
                    if now >= next_log:
                        writer.writerow(self._row(now, target, segment))
                        self._drain_sensor(sensor_writer)
                        next_log = now + 1.0 / c['log_rate_hz']
                    if now >= next_flush:
                        log_file.flush()
                        sensor_file.flush()
                        next_flush = now + 1.0
                    if elapsed >= self.program.duration_s:
                        break
                    self.stop_event.wait(min(0.01, max(0.0, min(next_command, next_log) - now)))
            except InterruptedError as exc:
                code, error = 130, str(exc)
            except Exception as exc:
                code, error = 1, str(exc)
                self.get_logger().error(error)
            finally:
                self._stage = 'completed' if code == 0 else 'aborted'
                try:
                    self._cleanup()
                except Exception as exc:
                    code = 1
                    error += f'; cleanup failed: {exc}'
                    self.get_logger().error(str(exc))
                self.stop_event.set()
                if self._sensor_thread is not None:
                    self._sensor_thread.join(timeout=1.0)
                if self._sensor is not None:
                    self._sensor.close()
                self._drain_sensor(sensor_writer)
                metadata.update({'result': 'completed' if code == 0 else 'aborted',
                                 'error': error, 'hardware_mode': self._hardware})
                self._path.with_suffix('.json').write_text(json.dumps(metadata, indent=2) + '\n')
        self._status(f'{metadata["result"]}: {self._path}.csv')
        return code


def main(args=None):
    """Keep ROS alive during Ctrl+C cleanup and run callbacks in a background thread."""
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = None
    executor = SingleThreadedExecutor()
    spin_thread = None
    old_handlers = {}
    try:
        node = FieldSequenceNode()
        for signum in (signal.SIGINT, signal.SIGTERM):
            old_handlers[signum] = signal.signal(signum, lambda *_: node.stop_event.set())
        executor.add_node(node)
        spin_thread = threading.Thread(target=executor.spin, daemon=True)
        spin_thread.start()
        code = node.run()
    finally:
        executor.shutdown()
        if spin_thread is not None:
            spin_thread.join(timeout=1.0)
        if node is not None:
            node.destroy_node()
        for signum, handler in old_handlers.items():
            signal.signal(signum, handler)
        rclpy.shutdown()
    raise SystemExit(code)
