"""Record Arduino probe CSV and ROS actuator/orientation snapshots for replay."""

import argparse
import csv
import math
from pathlib import Path
import time


JOINTS = [f'magnet_{i}_joint' for i in range(1, 5)]
HEADER = ['schema_version', 'sample_index', 'serial_epoch', 'arduino_t_ms',
          'sensor_errors', 'sensor_error_changed', 'host_unix_ns', 'ros_receive_ns',
          'host_monotonic_ns', 'model_frame', 'sensor_frame',
          'bx_t', 'by_t', 'bz_t', 'ax_m_s2', 'ay_m_s2', 'az_m_s2']
for i in range(1, 5):
    HEADER += [f'magnet_{i}_rad', f'magnet_{i}_age_s', f'magnet_{i}_stamp_ns']
HEADER += ['coil_measured_a', 'coil_measured_age_s', 'coil_command_a',
           'coil_command_age_s', 'coil_used_a', 'coil_source',
           'qx', 'qy', 'qz', 'qw', 'orientation_source', 'orientation_frame',
           'orientation_stamp_ns', 'orientation_age_s',
           'initial_x_m', 'initial_y_m', 'initial_z_m',
           'inputs_ready', 'invalid_reasons']


def parse_sample(line):
    """Parse the supplied eight-column firmware format; reject damaged records."""
    fields = line.strip().split(',')
    if len(fields) != 8:
        raise ValueError('expected eight columns')
    timestamp, errors = int(fields[0]), int(fields[7])
    values = [float(v) for v in fields[1:7]]
    if not (0 <= timestamp <= 0xFFFFFFFF and 0 <= errors <= 0xFFFFFFFF):
        raise ValueError('Arduino counters must be uint32')
    if not all(math.isfinite(v) for v in values):
        raise ValueError('nonfinite sensor value')
    return timestamp, [v * 1e-3 for v in values[:3]], [v * 9.80665 for v in values[3:]], errors


def quaternion(values):
    values = [float(v) for v in values]
    norm = math.hypot(*values)
    if len(values) != 4 or not math.isfinite(norm) or norm < 1e-12:
        raise ValueError('orientation must be a finite nonzero xyzw quaternion')
    return [v / norm for v in values]


def finite(values):
    return all(math.isfinite(v) for v in values)


class Snapshot:
    """Latest inputs with monotonic receipt times; unknown values stay blank."""

    def __init__(self, args):
        self.args = args
        self.joints = {}
        self.measured = None
        self.command = None
        self.orientation = None
        if args.orientation_xyzw is not None:
            self.orientation = (quaternion(args.orientation_xyzw), None, '', args.model_frame)

    def row(self, now):
        args = self.args
        row, reasons = {}, []

        def fresh(received):
            return 0 <= (now - received) / 1e9 <= args.max_age

        for i, name in enumerate(JOINTS, 1):
            item = self.joints.get(name)
            if item is None:
                reasons.append(f'missing_{name}')
                continue
            value, received, stamp = item
            row.update({f'magnet_{i}_rad': value, f'magnet_{i}_age_s': (now - received) / 1e9,
                        f'magnet_{i}_stamp_ns': stamp})
            if not fresh(received):
                reasons.append(f'stale_{name}')
        for key, item in [('measured', self.measured), ('command', self.command)]:
            if item is not None:
                row[f'coil_{key}_a'] = item[0]
                row[f'coil_{key}_age_s'] = (now - item[1]) / 1e9
        if self.measured is not None and fresh(self.measured[1]):
            row.update(coil_used_a=self.measured[0], coil_source='measured')
        elif args.allow_command_current and self.command is not None and fresh(self.command[1]):
            row.update(coil_used_a=self.command[0], coil_source='command')
        else:
            reasons.append('missing_or_stale_current')
            row['coil_source'] = 'unavailable'
        if self.orientation is None:
            reasons.append('missing_orientation')
        else:
            q, received, stamp, frame = self.orientation
            row.update(zip(['qx', 'qy', 'qz', 'qw'], q))
            row.update(orientation_source='fixed' if received is None else 'topic',
                       orientation_frame=frame, orientation_stamp_ns=stamp,
                       orientation_age_s='' if received is None else (now - received) / 1e9)
            if frame != args.model_frame:
                reasons.append('orientation_frame_mismatch')
            if received is not None and not fresh(received):
                reasons.append('stale_orientation')
        row.update(zip(['initial_x_m', 'initial_y_m', 'initial_z_m'], args.initial_position))
        row.update(model_frame=args.model_frame, sensor_frame=args.sensor_frame,
                   inputs_ready=int(not reasons), invalid_reasons=';'.join(reasons))
        return row


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default='/dev/ttyACM0')
    parser.add_argument('--baud', type=int, default=115200)
    parser.add_argument('--output', type=Path, required=True, help='New CSV path (never overwritten)')
    parser.add_argument('--initial-position', type=float, nargs=3, required=True, metavar=('X', 'Y', 'Z'))
    orientation = parser.add_mutually_exclusive_group(required=True)
    orientation.add_argument('--orientation-xyzw', type=float, nargs=4,
                             help='Constant sensor-to-model quaternion; only for fixed orientation')
    orientation.add_argument('--orientation-topic', help='geometry_msgs/QuaternionStamped, sensor-to-model')
    parser.add_argument('--model-frame', default='rego_link')
    parser.add_argument('--sensor-frame', default='probe_sensor')
    parser.add_argument('--joint-topic', default='/joint_states')
    parser.add_argument('--measured-current-topic', default='/hybnetic/actual_coil_current')
    parser.add_argument('--command-topic', default='/hybnetic/magnetic_inputs')
    parser.add_argument('--max-age', type=float, default=0.5, help='Input receipt-age limit in seconds')
    parser.add_argument('--allow-command-current', action='store_true', help='Explicit simulation/current fallback')
    args = parser.parse_args(argv)
    if not finite(args.initial_position) or not math.isfinite(args.max_age) or args.max_age <= 0:
        parser.error('initial position must be finite and max-age positive and finite')
    if args.baud <= 0 or not args.model_frame or not args.sensor_frame:
        parser.error('baud must be positive and frame names nonempty')
    if args.orientation_xyzw is not None:
        try:
            args.orientation_xyzw = quaternion(args.orientation_xyzw)
        except ValueError as exc:
            parser.error(str(exc))
    return args


def main(argv=None):
    args = arguments(argv)
    # Lazy imports keep CSV validation and --help usable without a sourced ROS installation.
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64
    from geometry_msgs.msg import QuaternionStamped
    from hybnetic_interfaces.msg import MagneticInputs
    import serial

    snapshot = Snapshot(args)
    rclpy.init(args=[])
    node = rclpy.create_node('probe_csv_recorder')

    def stamp_ns(header):
        return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec

    def joints(msg):
        now = time.monotonic_ns()
        for name, value in zip(msg.name, msg.position):
            if name in JOINTS and math.isfinite(value):
                snapshot.joints[name] = (value, now, stamp_ns(msg.header))
            elif name in JOINTS:
                snapshot.joints.pop(name, None)

    def measured(msg):
        snapshot.measured = None
        if math.isfinite(msg.data):
            snapshot.measured = (msg.data, time.monotonic_ns())

    def commanded(msg):
        snapshot.command = None
        if math.isfinite(msg.coil_current):
            snapshot.command = (msg.coil_current, time.monotonic_ns())

    def orientation(msg):
        q = msg.quaternion
        try:
            value = quaternion([q.x, q.y, q.z, q.w])
        except ValueError:
            snapshot.orientation = None
            return
        snapshot.orientation = (value, time.monotonic_ns(), stamp_ns(msg.header), msg.header.frame_id)

    node.create_subscription(JointState, args.joint_topic, joints, qos_profile_sensor_data)
    node.create_subscription(Float64, args.measured_current_topic, measured, qos_profile_sensor_data)
    node.create_subscription(MagneticInputs, args.command_topic, commanded, qos_profile_sensor_data)
    if args.orientation_topic:
        node.create_subscription(QuaternionStamped, args.orientation_topic, orientation, qos_profile_sensor_data)

    connection = None
    buffer = bytearray()
    epoch, count, malformed = -1, 0, 0
    previous_ms, previous_errors = None, None
    next_open, last_byte, last_report = 0.0, 0.0, time.monotonic()
    try:
        # Exclusive creation protects earlier experiments, even if path already exists.
        with args.output.open('x', newline='', buffering=1) as output:
            writer = csv.DictWriter(output, fieldnames=HEADER)
            writer.writeheader()
            node.get_logger().info(f'Recording to {args.output}; Ctrl-C stops and closes the CSV.')
            while rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.002)
                now_s = time.monotonic()
                if connection is None:
                    if now_s < next_open:
                        continue
                    try:
                        connection = serial.Serial(args.port, args.baud, timeout=0)
                        connection.reset_input_buffer()
                        epoch += 1
                        buffer.clear()
                        previous_ms = previous_errors = None
                        last_byte = now_s
                        node.get_logger().info(f'Serial connected; epoch {epoch}')
                    except (serial.SerialException, OSError) as exc:
                        if connection is not None:
                            connection.close()
                            connection = None
                        node.get_logger().warning(f'Serial unavailable: {exc}; retrying in 2 seconds')
                        next_open = now_s + 2
                        continue
                try:
                    chunk = connection.read(min(connection.in_waiting, 65536))
                    if chunk:
                        last_byte = now_s
                        buffer.extend(chunk)
                    if now_s - last_byte > 5:
                        raise serial.SerialException('no serial bytes for 5 seconds')
                except (serial.SerialException, OSError) as exc:
                    node.get_logger().warning(f'Serial disconnected: {exc}')
                    connection.close()
                    connection = None
                    next_open = now_s + 2
                    continue
                while b'\n' in buffer:
                    raw, _, remaining = buffer.partition(b'\n')
                    buffer = bytearray(remaining)
                    if raw.strip().startswith(b't_ms,'):
                        # A firmware header also marks a reboot without USB disconnection.
                        if previous_ms is not None:
                            epoch += 1
                            previous_ms = previous_errors = None
                        continue
                    try:
                        device_ms, field, accel, errors = parse_sample(raw.decode('ascii'))
                    except (ValueError, UnicodeDecodeError):
                        malformed += 1
                        continue
                    if previous_ms is not None and device_ms < previous_ms:
                        # Reset or uint32 rollover: offline tools must start a new time segment.
                        epoch += 1
                        previous_errors = None
                    mono = time.monotonic_ns()
                    row = snapshot.row(mono)
                    row.update(schema_version=1, sample_index=count, serial_epoch=epoch,
                               arduino_t_ms=device_ms, sensor_errors=errors,
                               sensor_error_changed=int(previous_errors is not None and errors != previous_errors),
                               host_unix_ns=time.time_ns(), ros_receive_ns=node.get_clock().now().nanoseconds,
                               host_monotonic_ns=mono)
                    row.update(zip(['bx_t', 'by_t', 'bz_t'], field))
                    row.update(zip(['ax_m_s2', 'ay_m_s2', 'az_m_s2'], accel))
                    writer.writerow(row)
                    count += 1
                    previous_ms, previous_errors = device_ms, errors
                if len(buffer) > 4096:
                    buffer.clear()
                    malformed += 1
                if now_s - last_report >= 5:
                    node.get_logger().info(f'{count} samples written; {malformed} malformed lines skipped')
                    last_report = now_s
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if connection is not None:
            connection.close()
        summary = f'Recorder stopped: {count} samples, {malformed} malformed lines'
        if rclpy.ok():
            node.get_logger().info(summary)
        else:
            print(summary)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
