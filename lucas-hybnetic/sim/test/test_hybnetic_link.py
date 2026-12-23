"""The link to the Hybnetic computer: its rules with a toy network, and, where ROS 2 is installed,
the real network against the real motor program on pretend drives (pretend_hybnetic.py)."""
import importlib.util
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hybnetic_sim.hybnetic_link import CONNECT_S, HybneticLink, RosPort, report, turn  # noqa: E402

HERE = Path(__file__).resolve().parent


class Rig:
    """A toy network and motors that go straight to the angle they are told."""

    def __init__(self, **kw):
        self.t, self.at, self.sent, self.froze = 100.0, [0.0, 90.0, 179.0, -90.0], [], 0
        self.mode, self.ready, self.answers, self.moves, self.alive, self.closed = 'off', True, True, True, True, False
        self.link = HybneticLink(port=lambda link: self, clock=lambda: self.t, **kw)

    # what a port does
    def publish(self, angles):
        self.sent.append(angles)
        if self.moves:
            self.at = list(angles)
        self.link.on_command(True)

    def freeze(self, done):
        self.froze += 1
        if self.answers:
            done(True)

    def controller_mode(self, done): done(self.mode)
    def motors_ready(self): return self.ready
    def close(self): self.closed = True

    def run(self, seconds, target=None):
        for _ in range(round(seconds / 0.02)):
            self.t += 0.02
            if self.alive:
                self.link.on_angles(self.at)
            if target is not None:
                self.link.send(target)
            self.link.tick()

    def connect(self):
        self.link.connect()
        for _ in range(200):                               # opening runs in a thread
            if self.link.port:
                break
            time.sleep(0.005)
        self.run(2.1)
        assert self.link.state == 'on'
        return self

    def steer(self):
        self.link.take_control()
        self.run(0.1)
        assert self.link.in_control
        return self


def test_connecting_moves_nothing():
    r = Rig().connect()
    r.link.send([10, 10, 10, 10])
    r.run(1.0)
    assert not r.sent and not r.froze and not r.link.in_control
    assert r.link.angles()[0] == r.at


def test_steps_are_small_and_in_step():
    r = Rig().connect().steer()
    before = list(r.at)
    r.run(0.04, [40.0, 90.0, -161.0, -90.0])                # 40 deg, none, 20 deg across 180, none
    ways = [turn(a, b) for a, b in zip(r.sent[0], before)]
    assert ways == pytest.approx([10.0, 0.0, 5.0, 0.0])
    r.run(2.0, [40.0, 90.0, -161.0, -90.0])
    assert [turn(a, b) for a, b in zip(r.at, [40.0, 90.0, -161.0, -90.0])] == pytest.approx([0.0] * 4, abs=1e-6)


def test_no_new_target_sends_nothing():
    r = Rig().connect().steer()
    r.run(0.5, [40.0, 90.0, 179.0, -90.0])
    r.run(0.4)
    n = len(r.sent)
    r.run(1.0)
    assert len(r.sent) == n and r.link.in_control


def test_stop_holds_and_stays():
    r = Rig().connect().steer()
    r.run(0.1, [90.0] * 4)
    r.link.stop()
    n = len(r.sent)
    r.run(1.0, [90.0] * 4)                                  # the loop keeps asking
    assert len(r.sent) == n and r.froze == 2 and not r.link.in_control and 'held still' in r.link.text


def test_stop_without_an_answer_says_so():
    r = Rig().connect().steer()
    r.answers = False
    r.link.stop()
    r.run(1.5)
    assert 'NOT CONFIRMED' in r.link.text and not r.link.in_control


def test_lab_panel_wins():
    r = Rig().connect().steer()
    r.link.on_command(False)
    assert not r.link.in_control and r.froze == 0
    r.link.take_control()
    r.run(0.5)
    assert not r.link.in_control and 'Somebody else' in r.link.text
    r.run(2.0)
    r.steer()


@pytest.mark.parametrize('change, words', [(dict(mode='rotating'), 'rotating'), (dict(mode=None), 'does not say'),
                                           (dict(ready=False), 'not running')])
def test_control_is_refused(change, words):
    r = Rig().connect()
    vars(r).update(change)
    r.link.take_control()
    r.run(0.5)
    assert not r.link.in_control and words in r.link.text


def test_lost_link_ends_control_for_good():
    r = Rig().connect().steer()
    r.alive = False
    r.run(0.6, [90.0] * 4)
    assert r.link.state == 'failed' and not r.link.in_control and 'lost' in r.link.text and r.link.angles() is None
    n = len(r.sent)
    r.alive = True
    r.run(1.0, [90.0] * 4)
    assert len(r.sent) == n and r.link.state == 'failed'
    r.connect()
    assert not r.link.in_control


def test_switched_off_drives_end_control():
    r = Rig().connect().steer()
    r.moves = False
    r.run(2.0, [90.0] * 4)
    assert not r.link.in_control and 'does not follow' in r.link.text and r.froze


def test_disconnect_stops_first():
    r = Rig().connect().steer()
    r.link.disconnect()
    r.run(0.5)
    assert r.froze == 2 and r.link.state == 'off'


def test_nobody_there():
    r = Rig()
    r.alive = False
    r.link.connect()
    time.sleep(0.1)
    r.run(CONNECT_S + 0.1)
    assert r.link.state == 'failed' and not r.sent


def test_no_ros_here():
    def port(link):
        raise ImportError('rclpy')
    link = HybneticLink(port=port)
    link.connect()
    time.sleep(0.1)
    assert link.state == 'failed' and 'not available' in link.text


def test_bad_values():
    r = Rig().connect().steer()
    with pytest.raises(ValueError):
        r.link.send([float('nan')] * 4)
    assert not r.link.in_control
    with pytest.raises(ValueError):
        HybneticLink(max_step=45)


def test_report():
    sent = {k: 0.0 for k in range(100)}
    assert report(sent, {k: 0.01 for k in range(100)})['passed']
    assert not report(sent, {k: 0.01 for k in range(99)})['passed']
    assert not report(sent, {k: 0.3 if k == 5 else 0.01 for k in range(100)})['passed']


# ------------------------------------------------------------------ over ROS 2
ros = pytest.mark.skipif(not (importlib.util.find_spec('rclpy') and importlib.util.find_spec('can')),
                         reason='needs ROS 2 and python-can')


@pytest.fixture
def other_computer(monkeypatch):
    monkeypatch.setenv('ROS_DOMAIN_ID', str(100 + os.getpid() % 100))    # never a real robot's
    monkeypatch.setenv('ROS_AUTOMATIC_DISCOVERY_RANGE', 'LOCALHOST')
    running = []

    def start(*args):
        p = subprocess.Popen([sys.executable, str(HERE / 'pretend_hybnetic.py'), *args], stdout=subprocess.PIPE, text=True)
        running.append(p)
        for line in p.stdout:
            if line.startswith('READY'):
                return p
        raise AssertionError('the pretend Hybnetic did not start')
    yield start
    for p in running:
        p.send_signal(signal.SIGCONT)
        p.kill()
        p.wait()


def wait(what, seconds=12.0):
    end = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < end, 'took too long'
        time.sleep(0.02)


def follow(link, target, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        link.send(target)
        time.sleep(0.025)


def steering():
    link = HybneticLink()
    link.connect()
    wait(lambda: link.state != 'connecting')
    assert link.state == 'on', link.text
    wait(link.port.motors_ready)
    link.take_control()
    wait(lambda: link.in_control or link.asking is None)
    why = link.text
    if not link.in_control:
        link.disconnect()
        wait(lambda: link.state == 'off')
        time.sleep(0.3)                                     # its thread ends
    assert link.in_control, why
    return link


@ros
def test_real_motor_program(other_computer):
    import rclpy
    from sensor_msgs.msg import JointState
    from std_srvs.srv import Trigger
    other_computer()
    link = steering()
    start = link.angles()[0]

    # Each magnet goes to its own place: the names and the swapped cables are right.
    target = [s + d for s, d in zip(start, (15.0, -10.0, 5.0, -15.0))]
    follow(link, target, 5.0)
    assert [turn(a, t) for a, t in zip(link.angles()[0], target)] == pytest.approx([0.0] * 4, abs=1.0)

    # Silence: the magnets come to rest within about one step.
    follow(link, [target[0] + 90.0, *target[1:]], 2.0)
    at = link.angles()[0][0]
    time.sleep(3.0)
    rest = link.angles()[0][0]
    print('after silence', round(turn(rest, at), 1), 'deg')
    assert 0.0 < turn(rest, at) < 13.0

    # Stop.
    follow(link, [target[0] + 90.0, *target[1:]], 2.0)
    at = link.angles()[0][0]
    link.stop()
    follow(link, [target[0] + 90.0, *target[1:]], 2.0)      # ignored
    print('after stop', round(turn(link.angles()[0][0], at), 1), 'deg:', link.text)
    assert abs(turn(link.angles()[0][0], at)) < 6.0 and 'held still' in link.text

    # The lab: HALT is undone by the next angle, Emergency Stop is not.
    context = rclpy.Context()
    rclpy.init(context=context, args=[])
    lab = rclpy.create_node('control_panel', context=context)
    ex = rclpy.executors.SingleThreadedExecutor(context=context)
    ex.add_node(lab)

    def press(service):
        client = lab.create_client(Trigger, f'/el6_canopen/{service}')
        assert client.wait_for_service(5.0)
        done = client.call_async(Trigger.Request())
        ex.spin_until_future_complete(done, 5.0)
        assert done.result().success
    link.take_control()
    wait(lambda: link.in_control)
    goal = [link.angles()[0][0] + 90.0, *target[1:]]
    follow(link, goal, 1.0)
    press('halt')
    at = link.angles()[0][0]
    follow(link, goal, 1.5)
    assert turn(link.angles()[0][0], at) > 5.0 and link.in_control
    press('disable_all')
    time.sleep(1.0)
    at = link.angles()[0][0]
    follow(link, goal, 2.5)
    assert abs(turn(link.angles()[0][0], at)) < 0.5
    assert not link.in_control and 'does not follow' in link.text

    # A touch on the lab panel ends control.
    link.take_control()
    wait(lambda: link.in_control)
    lab.create_publisher(JointState, '/el6_canopen/cmd', 1)
    pub = lab.create_publisher(JointState, '/el6_canopen/cmd', 1)
    wait(lambda: pub.get_subscription_count() == 2)
    pub.publish(JointState(name=['joint1'], position=[0.0]))
    wait(lambda: not link.in_control, 2.0)
    assert 'Somebody else' in link.text
    ex.shutdown()
    lab.destroy_node()
    context.try_shutdown()

    link.disconnect()
    wait(lambda: link.state == 'off')


@ros
def test_real_network_lost_while_steering(other_computer):
    p = other_computer()
    link = steering()
    follow(link, [link.angles()[0][0] + 90.0, *link.angles()[0][1:]], 0.5)
    p.send_signal(signal.SIGSTOP)                           # like a pulled cable, seen from here
    t = time.monotonic()
    wait(lambda: link.state == 'failed', 2.0)
    print('noticed after', round(time.monotonic() - t, 2), 's')
    assert not link.in_control


@ros
def test_real_controller_is_on(other_computer):
    other_computer('--mode', 'rotating')
    with pytest.raises(AssertionError, match='rotating'):
        steering()


@ros
def test_motors_off_test(other_computer):
    run = [sys.executable, '-m', 'hybnetic_sim.hybnetic_link', '--seconds', '5']
    p = other_computer('--off')
    r = subprocess.run(run, cwd=HERE.parent, capture_output=True, text=True, timeout=40)
    print(r.stdout)
    assert "'sent': 100, 'lost': 0" in r.stdout, r.stdout + r.stderr
    p.kill()
    p.wait()
    other_computer()                                        # with the real motor program it must refuse
    r = subprocess.run(run, cwd=HERE.parent, capture_output=True, text=True, timeout=40)
    assert r.returncode == 2 and 'STOPPED' in r.stdout, r.stdout + r.stderr
