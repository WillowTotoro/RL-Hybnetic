"""The link from this computer (SRL) to the computer that runs the Hybnetic motor drivers, over ROS 2.

    source /opt/ros/jazzy/setup.bash
    python -m hybnetic_sim.doctor_screen --hybnetic      # "Connect to Hybnetic" now uses this link
    python -m hybnetic_sim.hybnetic_link                 # motors-off test of the network, see README.md

Nothing is added on the other computer: its motor program (el6_canopen_node) already takes angles
from any computer on the network. That program has no check for lost commands, so the safety here is:

* Only angles are ever sent, never a speed. An angle command ends by itself, a speed does not.
* Every command is at most `max_step` degrees ahead of the measured angle. If this computer or the
  cable fails, that is about how far the magnets still go. It also limits the speed: 10 deg ahead
  gives roughly 16 deg/s with the gains in the repository.
* Connecting only listens. take_control() is a separate step. It is refused while the controller on
  the other computer is on, or while anybody else has sent a motor command in the last 2 s.
* A command from anybody else, lost measurements, or magnets that do not follow end control. Nothing
  takes it back by itself.

The lab panel's HALT cannot be seen from here, and the next angle undoes it. Use stop() or the panel's
Emergency Stop. The angles are the drives' own: rad on the wire, positive counter-clockwise from above
according to hardware_bridge.py. Whether that matches the simulator's sign and zero is not yet checked.
"""
from __future__ import annotations

import argparse
import math
import threading
import time
import uuid

# hardware_bridge.py and joint_commands.py: the cables of drives 2 and 3 are swapped.
DRIVES = ('joint1', 'joint3', 'joint2', 'joint4')                       # of magnets 1 to 4
MAGNETS = ('magnet_1_joint', 'magnet_2_joint', 'magnet_3_joint', 'magnet_4_joint')
MOTOR_TOPIC = '/el6_canopen/cmd'
FREEZE = '/el6_canopen/freeze_now'

TICK_S = 0.02
SEND_S = 0.05                    # 20 commands a second
STALE_S = 0.5                    # measured angles older than this: the link is lost
TARGET_S = 0.3                   # the loop has to repeat its target within this time
QUIET_S = 2.0                    # nobody else may have moved a motor for this long
CONNECT_S = 10.0
ANSWER_S = 1.0                   # for the other computer to answer a request
STUCK_S, STUCK_DEG = 1.5, 0.5    # commanded away for this long without moving this far
MAX_STEP_LIMIT = 30.0            # from here on the plan asks for a stop program on the other computer

STOPPING = 'Stopping the magnets.'
HOLDING = 'The magnets are held still. They still pull on the robot.'


def turn(a, b):
    """Shortest way from b to a, deg."""
    return (a - b + 180.0) % 360.0 - 180.0


class HybneticLink:
    """What the doctor's screen needs of a link (see NoLink in doctor_screen.py), plus send().

    port(link) opens the network: publish(angles_deg), freeze(done), controller_mode(done),
    motors_ready() and close(). It calls tick(), on_angles() and on_command() from one thread of its own.
    done(None) means there was no answer."""

    def __init__(self, port=None, max_step=10.0, clock=time.monotonic):
        if not 0.0 < max_step < MAX_STEP_LIMIT:
            raise ValueError(f'max_step must be below {MAX_STEP_LIMIT:.0f} deg: larger steps need a stop program '
                             'on the Hybnetic computer')
        self.open_port, self.max_step, self.clock = port or RosPort, max_step, clock
        self.notify = lambda: None
        self.lock = threading.RLock()
        self.port, self.session = None, 0          # session: late answers of an old connection are ignored
        self.state, self.text, self.in_control = 'off', 'Nothing is sent to the magnets.', False
        self._clear()

    def _clear(self):
        self.measured = self.measured_at = self.target = self.target_at = None
        self.opened = self.clock()
        self.other_at = self.sent_at = -math.inf
        self.freezes, self.asking, self.closing = [], None, None
        self.follow = [None] * 4

    # ------------------------------------------------------------ called by the screen and the loop
    def connect(self):
        with self.lock:
            if self.state in ('connecting', 'on'):
                return
            self.session += 1
            self._clear()
            self.state, self.text = 'connecting', 'Looking for the Hybnetic computer.'
            session = self.session
        self.notify()
        threading.Thread(target=self._open, args=(session,), daemon=True).start()

    def _open(self, session):
        try:
            port, error = self.open_port(self), None
        except Exception as e:                     # no ROS 2 here, or it does not start
            port, error = None, e
        with self.lock:
            wanted = session == self.session and self.state == 'connecting'
            if wanted and port:
                self.port, port = port, None
            elif wanted:
                self.state = 'failed'
                self.text = ('ROS 2 is not available on this computer. Nothing was sent.' if isinstance(error, ImportError)
                             else f'The link could not start: {error}. Nothing was sent.')
        if port:
            port.close()
        if wanted and error:
            self.notify()

    def disconnect(self):
        with self.lock:
            if self.state == 'on':                 # hold the magnets first; tick() closes the port
                self._hold()
                self.closing = self.clock()
                self.text = 'Disconnecting.'
                port = None
            else:
                port = self._shut('off', 'Nothing is sent to the magnets.')
        self._close(port)
        self.notify()

    def take_control(self):
        with self.lock:
            if self.state != 'on' or self.in_control or self.asking or self.closing:
                return
            if not self.port.motors_ready():
                self.text = 'The motor program is not running on the Hybnetic computer.'
            else:
                self.asking = dict(at=self.clock(), sent=False)
                self.text = 'Checking that nobody else is moving the magnets.'
        self.notify()

    def release(self):
        self.stop()

    def stop(self):
        with self.lock:
            if self.state != 'on':
                return
            self._hold()
            self.text = STOPPING
        self.notify()

    def angles(self):
        with self.lock:
            return None if self.measured is None else (list(self.measured), self.clock() - self.measured_at)

    def send(self, angles_deg):
        """Where the four magnets should go. Only counts while in_control, and has to be repeated:
        without a new call within TARGET_S nothing more is sent and the magnets come to rest."""
        target = [float(a) for a in angles_deg]
        if len(target) != 4 or not all(map(math.isfinite, target)):
            self.stop()
            raise ValueError(f'not four angles: {angles_deg}')
        with self.lock:
            if self.in_control:
                self.target, self.target_at = target, self.clock()

    # ------------------------------------------------------------ called by the port's thread
    def on_angles(self, angles_deg):
        with self.lock:
            if self.state not in ('connecting', 'on') or not all(map(math.isfinite, angles_deg)):
                return
            self.measured, self.measured_at = list(angles_deg), self.clock()
            first = self.state == 'connecting' and self.port is not None
            if first:
                self.state, self.text = 'on', 'Connected. Only showing the angles.'
        if first:
            self.notify()

    def on_command(self, ours):
        """A motor command went over the network."""
        if ours:
            return
        with self.lock:
            self.other_at = self.clock()
            lost = self.in_control
            if lost:                               # theirs now: do not freeze what they just asked for
                self._let_go()
                self.text = 'Somebody else moved the magnets, so the robot let go.'
        if lost:
            self.notify()

    def tick(self):
        port = None
        with self.lock:
            before, now = (self.state, self.text, self.in_control), self.clock()
            if self.port is None:
                return
            if self.state == 'connecting':
                if now - self.opened > CONNECT_S:
                    port = self._shut('failed', 'No angles arrive from the Hybnetic computer. Is it on, connected and started?')
            elif self.state == 'on':
                if self.closing is None and now - self.measured_at > STALE_S:
                    steering = self.in_control or self.freezes
                    port = self._shut('failed', 'The link is lost.' + (
                        f' The magnets finish a last step of about {self.max_step:.0f} degrees and hold. '
                        'Use the emergency stop at the rig if they do not.' if steering else ''))
                else:
                    self._requests(now)
                    if self.in_control:
                        self._drive(now)
                    if self.closing is not None and (not self.freezes or now - self.closing > 2 * ANSWER_S):
                        sure = not self.freezes
                        port = self._shut('off' if sure else 'failed', 'Nothing is sent to the magnets.' if sure else
                                          'Disconnected, but the stop was not confirmed. Check the magnets at the rig.')
            changed = before != (self.state, self.text, self.in_control)
        self._close(port)
        if changed:
            self.notify()

    # ------------------------------------------------------------ inside, with the lock held
    def _let_go(self):
        self.in_control, self.target, self.asking = False, None, None

    def _hold(self):
        """No more angles, and ask the motor program to hold. Asked twice, because an angle sent just
        before may arrive after the first request and would undo it."""
        self._let_go()
        now = self.clock()
        self.freezes = [dict(due=now, sent=None), dict(due=now + 0.2, sent=None)]

    def _shut(self, state, text):
        port, self.port = self.port, None
        self.session += 1
        self._clear()
        self.state, self.text, self.in_control = state, text, False
        return port

    @staticmethod
    def _close(port):
        if port:                                   # not from its own thread, which it waits for
            threading.Thread(target=port.close, daemon=True).start()

    def _requests(self, now):
        for f in self.freezes:
            if f['sent'] is None and now >= f['due']:
                f['sent'] = now
                self.port.freeze(self._answer(self._frozen, f))
        if any(f['sent'] is not None and now - f['sent'] > ANSWER_S for f in self.freezes):
            self._not_frozen()
        a = self.asking
        if a and not a['sent']:
            a['sent'] = True
            self.port.controller_mode(self._answer(self._mode_known, a))
        if a and a.get('mode') and now - self.opened >= QUIET_S:
            self.asking = None
            if a['mode'] != 'off':
                self.text = f'The controller on the Hybnetic computer is on ({a["mode"]}). Switch it off first.'
            elif now - self.other_at < QUIET_S:
                self.text = 'Somebody else is moving the magnets. Try again when they have finished.'
            elif not self.freezes:
                self.in_control, self.target, self.follow = True, None, [None] * 4
                self.text = 'The robot is steering the magnets.'
            else:
                self.text = 'The magnets are still being stopped. Try again.'
        elif a and self.asking and now - a['at'] > QUIET_S + ANSWER_S:
            self.asking = None
            self.text = 'The Hybnetic computer does not say whether its own controller is off, so the robot may not steer.'

    def _answer(self, then, about):
        session = self.session

        def done(result):
            with self.lock:
                if session == self.session:
                    then(about, result)
        return done

    def _frozen(self, request, ok):
        if not any(f is request for f in self.freezes):
            return
        if not ok:
            return self._not_frozen()
        self.freezes = [f for f in self.freezes if f is not request]
        if not self.freezes and self.closing is None and self.text == STOPPING:     # keep any other reason
            self.text = HOLDING
            self.notify_soon()

    def _not_frozen(self):
        self.freezes = []
        self.text = 'STOP WAS NOT CONFIRMED. No more angles are sent. Use the emergency stop at the rig.'
        if self.closing is not None:
            self.closing, self.freezes = -math.inf, [dict(due=math.inf, sent=None)]
        self.notify_soon()

    def notify_soon(self):
        threading.Thread(target=self.notify, daemon=True).start()

    def _mode_known(self, asking, mode):
        if mode is None:
            asking['at'] = -math.inf
        asking['mode'] = mode

    def _drive(self, now):
        if self.target is None or now - self.target_at > TARGET_S:
            self.follow = [None] * 4
            return
        if now - self.sent_at < SEND_S - 0.5 * TICK_S:
            return
        ways = [turn(t, m) for t, m in zip(self.target, self.measured)]
        for i, (way, m) in enumerate(zip(ways, self.measured)):
            if abs(way) < 3.0:
                self.follow[i] = None
            elif self.follow[i] is None or abs(turn(m, self.follow[i][1])) > STUCK_DEG:
                self.follow[i] = now, m
            elif now - self.follow[i][0] > STUCK_S:
                self._hold()
                self.text = f'Magnet {i + 1} does not follow, so the robot let go. Are the drives switched off?'
                return
        part = min(1.0, self.max_step / max(max(map(abs, ways)), 1e-9))   # all four stay in step
        self.port.publish([m + part * w for m, w in zip(self.measured, ways)])
        self.sent_at = now


# ------------------------------------------------------------------ ROS 2
class RosPort:
    """The same messages the Hybnetic computer already uses, in a ROS context and thread of its own."""

    def __init__(self, link, name='srl_link'):
        import rclpy
        from rcl_interfaces.srv import GetParameters
        from rclpy.executors import SingleThreadedExecutor
        from sensor_msgs.msg import JointState
        from std_srvs.srv import Trigger
        self.JointState, self.Trigger, self.GetParameters = JointState, Trigger, GetParameters
        self.link, self.tag = link, f'{name}_{uuid.uuid4().hex[:8]}'     # tells our commands from others'
        self.context = rclpy.Context()
        rclpy.init(context=self.context, args=[])
        self.node = n = rclpy.create_node(name, context=self.context)
        self.commands = n.create_publisher(JointState, MOTOR_TOPIC, 1)
        n.create_subscription(JointState, MOTOR_TOPIC, lambda m: link.on_command(m.header.frame_id == self.tag), 10)
        n.create_subscription(JointState, '/joint_states', self._joints, 1)
        self.freezer = n.create_client(Trigger, FREEZE)
        self.mode = n.create_client(GetParameters, '/control_mode/get_parameters')
        n.create_timer(TICK_S, link.tick)
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(n)
        self.running = True
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()

    def _spin(self):
        while self.running:
            self.executor.spin_once(timeout_sec=0.1)

    def _joints(self, msg):
        at = dict(zip(msg.name, msg.position))
        if all(m in at for m in MAGNETS):
            self.link.on_angles([math.degrees(at[m]) for m in MAGNETS])

    def motors_ready(self):
        return self.freezer.service_is_ready()

    def publish(self, angles_deg):
        msg = self.JointState(name=list(DRIVES), position=[math.radians(a) for a in angles_deg])
        msg.header.stamp, msg.header.frame_id = self.node.get_clock().now().to_msg(), self.tag
        self.commands.publish(msg)

    def _call(self, client, request, read, done):
        if not client.service_is_ready():
            return done(None)

        def answered(future):
            try:
                done(read(future.result()))
            except Exception:                      # the other side failed or went away
                done(None)
        client.call_async(request).add_done_callback(answered)

    def freeze(self, done):
        self._call(self.freezer, self.Trigger.Request(), lambda r: r.success, done)

    def controller_mode(self, done):
        self._call(self.mode, self.GetParameters.Request(names=['mode']), lambda r: r.values[0].string_value or None, done)

    def close(self):
        self.running = False
        self.thread.join()
        self.executor.shutdown()
        self.node.destroy_node()
        self.context.try_shutdown()


# ------------------------------------------------------------------ the motors-off test
def report(sent, back):
    """sent, back: {number: time}. How many round trips came back, and how fast."""
    ms = sorted(1e3 * (back[k] - t) for k, t in sent.items() if k in back)
    if not ms:
        return dict(sent=len(sent), lost=len(sent), passed=False)
    p99 = ms[min(len(ms) - 1, int(0.99 * len(ms)))]
    lost = len(sent) - len(ms)
    return dict(sent=len(sent), lost=lost, median_ms=round(ms[len(ms) // 2], 1), p99_ms=round(p99, 1),
                worst_ms=round(ms[-1], 1), passed=lost == 0 and p99 <= 50.0 and ms[-1] <= 200.0)


def motors_off_test(seconds=600.0, hz=20.0):
    """Turns the magnets of the *simulated* Hybnetic on the other computer and times each round trip.

    Every command is a slightly different angle, so the measured angle says which one arrived."""
    import rclpy
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64MultiArray
    from std_srvs.srv import Trigger
    rclpy.init(args=[])
    node = rclpy.create_node('srl_link_test')
    freezer = node.create_client(Trigger, FREEZE)
    commands = node.create_publisher(Float64MultiArray, '/arm_controller/commands', 1)
    arm, sent, back, last = {}, {}, {}, [0.0]
    step = math.radians(0.5)

    def joints(msg):
        now, at = time.monotonic(), dict(zip(msg.name, msg.position))
        if MAGNETS[0] not in at:
            return
        last[0] = now
        arm.update({k: v for k, v in at.items() if k.startswith('joint_')})
        k = round(at[MAGNETS[0]] / step)
        if k in sent and abs(at[MAGNETS[0]] - k * step) < 0.01 * step:
            back.setdefault(k, now)
    node.create_subscription(JointState, '/joint_states', joints, 100)
    try:
        end = time.monotonic() + CONNECT_S
        while time.monotonic() < end and not (last[0] and commands.get_subscription_count()):
            rclpy.spin_once(node, timeout_sec=0.05)
        if freezer.service_is_ready() or 'el6_canopen' in node.get_node_names():
            return print('STOPPED: the real motor program is running. This test is only for hardware:=false.') or 2
        if not last[0] or not commands.get_subscription_count():
            return print('No simulated Hybnetic found. Check the cable, ROS_DOMAIN_ID and the firewall.') or 2
        print(f'Connected. Turning the simulated magnets for {seconds:.0f} s.', flush=True)
        # a second for the measured arm position, so that the test does not move the simulated arm
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.05)
        t0, k, quiet = time.monotonic(), 0, False
        while k < seconds * hz:
            now = time.monotonic()
            if now >= t0 + k / hz:
                k += 1
                magnets = [k * step, -k * step, k * step, -k * step]
                sent[k] = time.monotonic()
                commands.publish(Float64MultiArray(data=[arm.get(f'joint_{i}', 0.0) for i in range(1, 7)] + 2 * magnets))
            rclpy.spin_once(node, timeout_sec=max(0.0, min(0.01, t0 + k / hz - time.monotonic())))
            if (now - last[0] > STALE_S) != quiet:
                quiet = not quiet
                print(f'{now - t0:6.1f} s: ' + ('NO ANGLES ARRIVE, link lost' if quiet else 'angles arrive again'), flush=True)
        end = time.monotonic() + 0.5
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.02)
        r = report(sent, back)
        print(r, '\nPASSED' if r['passed'] else '\nNOT PASSED: every message must return, 99 % within 50 ms, none after 200 ms')
        return 0 if r['passed'] else 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main():
    ap = argparse.ArgumentParser(description='Motors-off test: is the network good enough to steer the magnets?')
    ap.add_argument('--seconds', type=float, default=600.0)
    raise SystemExit(motors_off_test(ap.parse_args().seconds))


if __name__ == '__main__':
    main()
