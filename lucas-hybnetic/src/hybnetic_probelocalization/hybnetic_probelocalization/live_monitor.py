"""Live probe/actuator monitor with explicitly approximate time alignment."""

import argparse
from collections import deque
from dataclasses import dataclass
import math
import time

from hybnetic_probelocalization.record_csv import JOINTS, parse_sample


@dataclass
class Match:
    value: float
    mode: str
    before_ms: float
    after_ms: float


class History:
    """Bounded feedback history indexed by host monotonic receipt time."""

    def __init__(self):
        self.samples = deque(maxlen=2000)
        self.received_count = 0
        self.last_received = None
        self.last_valid = False

    def add(self, stamp, value):
        self.received_count += 1
        self.last_received = stamp
        self.last_valid = math.isfinite(value)
        if math.isfinite(value):
            self.samples.append((stamp, value))
        else:
            self.samples.clear()

    def status(self, now):
        """Receipt health, independent of matching to an older probe sample."""
        if self.last_received is None:
            return 'never received'
        validity = '' if self.last_valid else ', last value nonfinite'
        return (f'received={self.received_count}, '
                f'age={(now - self.last_received) * 1000:.0f} ms{validity}')

    def at(self, stamp, tolerance):
        before = after = None
        for item in self.samples:
            if item[0] <= stamp:
                before = item
            if item[0] >= stamp:
                after = item
                break
        if before is not None and after is not None:
            left, right = stamp - before[0], after[0] - stamp
            if max(left, right) <= tolerance:
                fraction = left / (left + right) if left + right else 0
                value = before[1] + fraction * (after[1] - before[1])
                return Match(value, 'interp', left * 1000, right * 1000)
        nearest = min((x for x in (before, after) if x is not None),
                      key=lambda x: abs(x[0] - stamp), default=None)
        if nearest is not None and abs(nearest[0] - stamp) <= tolerance:
            delta = (nearest[0] - stamp) * 1000
            return Match(nearest[1], 'nearest', max(-delta, 0), max(delta, 0))
        return None


class ProbeClock:
    """Estimate device-to-host offset using minimum arrival offset per epoch.

    Unknown minimum transport/readout delay remains in the estimate. Explicit
    latency correction is subtracted by the caller. No clock-rate fit is made.
    """

    def __init__(self):
        self.epoch = -1
        self.reset()

    def reset(self):
        self.epoch += 1
        self.previous = None
        self.offset = None

    def map(self, millis, received):
        if self.previous is not None and millis < self.previous:
            self.reset()
        seconds = millis / 1000
        offset = received - seconds
        self.offset = offset if self.offset is None else min(self.offset, offset)
        self.previous = millis
        return seconds + self.offset


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default='/dev/ttyACM0')
    parser.add_argument('--baud', type=int, default=115200)
    parser.add_argument('--joint-topic', default='/joint_states')
    parser.add_argument('--current-topic', default='/hybnetic/actual_coil_current')
    parser.add_argument('--print-hz', type=float, default=5)
    parser.add_argument('--holdback-ms', type=float, default=100,
                        help='Wait after probe receipt for future feedback, default 100 ms')
    parser.add_argument('--max-gap-ms', type=float, default=100,
                        help='Maximum distance to each interpolation endpoint / nearest sample')
    parser.add_argument('--probe-latency-ms', type=float, default=0,
                        help='Known minimum probe delay relative to feedback receipt time; default unknown/0')
    args = parser.parse_args(argv)
    for name in ('print_hz', 'max_gap_ms'):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f'{name} must be positive and finite')
    for name in ('holdback_ms', 'probe_latency_ms'):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            parser.error(f'{name} must be nonnegative and finite')
    if args.baud <= 0:
        parser.error('baud must be positive')
    return args


def describe(match, scale=1):
    if match is None:
        return 'MISSING/STALE'
    return (f'{match.value * scale:+.3f} [{match.mode} '
            f'-{match.before_ms:.1f}/+{match.after_ms:.1f} ms]')


def main(argv=None):
    args = arguments(argv)
    import serial
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64


    rclpy.init(args=[])
    node = rclpy.create_node('probe_live_monitor')
    histories = {name: History() for name in JOINTS + ['current']}
    latest_joint_stamp = None

    def joints(msg):
        nonlocal latest_joint_stamp
        now = time.monotonic()
        latest_joint_stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        for name, value in zip(msg.name, msg.position):
            if name in JOINTS:
                histories[name].add(now, value)

    def current(msg):
        histories['current'].add(time.monotonic(), msg.data)

    node.create_subscription(JointState, args.joint_topic, joints, qos_profile_sensor_data)
    node.create_subscription(Float64, args.current_topic, current, qos_profile_sensor_data)
    connection = None
    clock = ProbeClock()
    pending = deque(maxlen=1000)
    buffer = bytearray()
    retry_at = last_byte = last_print = 0
    last_sample = None
    latest = None
    malformed = samples = dropped = 0
    previous_errors = None
    publisher_counts = (0, 0)
    last_discovery = -math.inf
    print('Approximate alignment: Arduino clock mapped to host; feedback uses receipt times.\n'
          'B and acceleration remain in sensor axes. Joint-state angles are continuous radians.\n'
          'No orientation, position estimation, or actuator commands. Ctrl-C stops.', flush=True)
    print(f'Feedback topics: joints={args.joint_topic}; current={args.current_topic}\n'
          f'Holdback={args.holdback_ms:g} ms; matching tolerance={args.max_gap_ms:g} ms',
          flush=True)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.002)
            now = time.monotonic()
            if connection is None and now >= retry_at:
                try:
                    connection = serial.Serial(args.port, args.baud, timeout=0, exclusive=True)
                    connection.reset_input_buffer()
                    clock.reset()
                    pending.clear()
                    buffer.clear()
                    latest = last_sample = previous_errors = None
                    last_byte = now
                    print(f'Serial connected: {args.port}; epoch={clock.epoch}', flush=True)
                except (serial.SerialException, OSError) as exc:
                    if connection is not None:
                        connection.close()
                    connection = None
                    retry_at = now + 2
                    print(f'Serial unavailable: {exc}; retry in 2 s', flush=True)
            if connection is not None:
                try:
                    chunk = connection.read(min(connection.in_waiting, 65536))
                    received = time.monotonic()
                    if chunk:
                        last_byte = received
                        buffer.extend(chunk)
                    if now - last_byte > 5:
                        raise serial.SerialException('no serial bytes for 5 s')
                except (serial.SerialException, OSError) as exc:
                    print(f'Serial disconnected: {exc}', flush=True)
                    connection.close()
                    connection = None
                    retry_at = now + 2
                    pending.clear()
                    latest = None
            while b'\n' in buffer:
                raw, _, tail = buffer.partition(b'\n')
                buffer = bytearray(tail)
                if raw.strip().startswith(b't_ms,'):
                    clock.reset()
                    pending.clear()
                    latest = last_sample = previous_errors = None
                    print(f'Probe clock epoch={clock.epoch}: firmware header received', flush=True)
                    continue
                try:
                    millis, field, accel, errors = parse_sample(raw.decode('ascii'))
                except (ValueError, UnicodeDecodeError):
                    malformed += 1
                    continue
                epoch = clock.epoch
                previous_millis = clock.previous
                target = clock.map(millis, received) - args.probe_latency_ms / 1000
                if epoch != clock.epoch:
                    pending.clear()
                    latest = previous_errors = None
                    print(f'Probe clock epoch={clock.epoch}: device time decreased '
                          f'{previous_millis} -> {millis} ms (reset or rollover)', flush=True)
                if len(pending) == pending.maxlen:
                    dropped += 1
                changed = previous_errors is not None and errors != previous_errors
                pending.append((received, target, millis, field, accel, errors, changed, clock.epoch))
                previous_errors = errors
                last_sample = received
                samples += 1
            if len(buffer) > 4096:
                buffer.clear()
                malformed += 1
            now = time.monotonic()
            while pending and now - pending[0][0] >= args.holdback_ms / 1000:
                sample = pending.popleft()
                matches = {name: history.at(sample[1], args.max_gap_ms / 1000)
                           for name, history in histories.items()}
                latest = sample, matches
            if now - last_print >= 1 / args.print_hz:
                last_print = now
                if now - last_discovery >= 1:
                    publisher_counts = (node.count_publishers(args.joint_topic),
                                        node.count_publishers(args.current_topic))
                    last_discovery = now
                feedback_status = (
                    f'  feedback receipt: joint publishers={publisher_counts[0]}, '
                    + ' | '.join(f'M{i}: {histories[name].status(now)}'
                                 for i, name in enumerate(JOINTS, 1))
                    + f'\n  current publishers={publisher_counts[1]}: '
                    + histories['current'].status(now))
                stale = last_sample is None or now - last_sample > 0.5
                if latest is None or stale or connection is None:
                    age = 'never' if last_sample is None else f'{(now-last_sample)*1000:.0f} ms'
                    print(f'WAITING/STALE probe | last valid sample age={age} '
                          f'| samples={samples} malformed={malformed} dropped={dropped}\n'
                          + feedback_status, flush=True)
                    continue
                sample, matches = latest
                received, target, millis, field, accel, errors, changed, epoch = sample
                ready = all(value is not None for value in matches.values())
                mode = 'MATCHED (approx)' if ready else 'INCOMPLETE'
                print(f'\n{mode} epoch={epoch} device={millis} ms '
                      f'| estimated sample age={(now-target)*1000:.1f} ms '
                      f'| excess serial delay={(received-target)*1000:.1f} ms\n'
                      f'  B [mT] = {[round(v*1000, 4) for v in field]} '
                      f'acc [m/s²] = {[round(v, 4) for v in accel]}\n'
                      + '  angles [rad]: ' + ' | '.join(
                          f'M{i}: {describe(matches[name])}' for i, name in enumerate(JOINTS, 1))
                      + f'\n  current [A]: {describe(matches["current"])}'
                      + f' | errors={errors}{" CHANGED" if changed else ""}'
                      + f' | malformed={malformed} dropped={dropped}'
                      + f'\n  latest joint ROS stamp={latest_joint_stamp} ns (diagnostic only)\n'
                      + feedback_status, flush=True)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if connection is not None:
            connection.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
