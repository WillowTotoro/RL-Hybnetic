"""Watchdog and takeover state machine (no ROS needed)."""
import math

import pytest

from hybnetic_policy_control.policies import ProportionalRollPolicy, TipSetpointPolicy
from hybnetic_policy_control.policy import Policy, RollAction, TipAction
from hybnetic_policy_control.supervisor import State, Stop, Supervisor, SupervisorConfig


class FakeClock:
    """perf_counter stand-in: each policy call appears to take ``cost`` s."""

    def __init__(self):
        self.cost = 0.0
        self._calls = 0

    def __call__(self):
        self._calls += 1
        # Called once before and once after act(): odd = start, even = end.
        return self.cost if self._calls % 2 == 0 else 0.0


class Scripted(Policy):
    task = 'rotating'

    def __init__(self, fn):
        self.fn = fn
        self.resets = 0
        self.calls = []

    def reset(self):
        self.resets += 1

    def act(self, obs):
        self.calls.append(obs)
        return self.fn(obs)


def make(policy=None, clock=None, **cfg):
    policy = policy or ProportionalRollPolicy()
    sup = Supervisor(policy, SupervisorConfig(task=policy.task, **cfg),
                     clock=clock or FakeClock())
    return sup


def arm(sup, now=0.0, target=(0.05, 0.0)):
    """Enable with fresh mode, pose and target."""
    mode = 'rotating' if sup.cfg.task == 'rotating' else 'tip_control'
    sup.on_status(mode, now)
    sup.on_pose((0.0, 0.0), 0.0, now)
    sup.on_target(target, now)
    sup.set_enabled(True)


def feed(sup, now):
    mode = 'rotating' if sup.cfg.task == 'rotating' else 'tip_control'
    sup.on_status(mode, now)
    sup.on_pose((0.0, 0.0), 0.0, now)


def test_disabled_until_enabled_and_sends_nothing():
    sup = make()
    d = sup.step(0.0)
    assert d.state == State.DISABLED and d.command is None


def test_active_runs_policy_and_publishes_field_position():
    sup = make()
    arm(sup)
    d = sup.step(0.0)
    assert d.state == State.ACTIVE
    assert isinstance(d.command, RollAction) and d.command.omega > 0
    assert d.field_position == (0.0, 0.0)


def test_waits_for_control_mode_before_first_command():
    sup = make()
    sup.on_pose((0.0, 0.0), 0.0, 0.0)
    sup.on_target((0.05, 0.0), 0.0)
    sup.set_enabled(True)
    d = sup.step(0.0)
    assert d.state == State.WAITING and d.command is None
    sup.on_status('off', 0.0)
    assert sup.step(0.0).state == State.WAITING
    sup.on_status('rotating', 0.1)
    assert sup.step(0.1).state == State.ACTIVE


def test_stale_pose_stops_once_then_resumes():
    sup = make(pose_timeout=0.5)
    arm(sup)
    assert sup.step(0.0).state == State.ACTIVE
    sup.on_status('rotating', 0.9)
    d = sup.step(0.9)
    assert d.state == State.WAITING and isinstance(d.command, Stop)
    assert sup.step(0.95).command is None     # stop is edge-triggered
    feed(sup, 1.0)
    assert sup.step(1.0).state == State.ACTIVE


def test_missing_target_waits_and_expiring_target_stops():
    sup = make(target_timeout=1.0)
    feed(sup, 0.0)
    sup.set_enabled(True)
    assert sup.step(0.0).reason == 'target missing or stale'
    sup.on_target((0.05, 0.0), 0.0)
    assert sup.step(0.0).state == State.ACTIVE
    feed(sup, 1.5)
    d = sup.step(1.5)
    assert d.state == State.WAITING and isinstance(d.command, Stop)


def test_mode_lost_while_active_latches_fault_until_reenabled():
    sup = make()
    arm(sup)
    sup.step(0.0)
    sup.on_status('off', 0.1)                     # e.g. HALT or tab change
    d = sup.step(0.1)
    assert d.state == State.FAULT and isinstance(d.command, Stop)
    feed(sup, 0.2)                                # mode comes back...
    assert sup.step(0.2).state == State.FAULT     # ...but the fault is latched
    sup.set_enabled(False)
    assert sup.step(0.3).state == State.DISABLED
    feed(sup, 0.4)
    sup.set_enabled(True)
    assert sup.step(0.4).state == State.ACTIVE


def test_disable_while_active_stops():
    sup = make()
    arm(sup)
    sup.step(0.0)
    sup.set_enabled(False)
    d = sup.step(0.1)
    assert d.state == State.DISABLED and isinstance(d.command, Stop)


@pytest.mark.parametrize('bad', [
    lambda o: RollAction(axis=(math.nan, 0, 1), omega=0.5),
    lambda o: RollAction(axis=(0, 0, 0), omega=0.5),
    lambda o: RollAction(axis=(0, 0, 1), omega=math.inf),
    lambda o: TipAction(desired_angle=0.1),          # wrong action type for task
    lambda o: 1 / 0,                                 # policy crashes
])
def test_invalid_actions_and_exceptions_fault_and_stop(bad):
    sup = make(Scripted(bad))
    arm(sup)
    d = sup.step(0.0)
    assert d.state == State.FAULT and isinstance(d.command, Stop)
    feed(sup, 0.1)
    assert sup.step(0.1).state == State.FAULT


def test_actions_are_clamped_and_axis_normalised():
    sup = make(Scripted(lambda o: RollAction(axis=(0, 0, 5), omega=99.0, B_mag=1.0)),
               omega_max=1.0, B_mag_max=0.01)
    arm(sup)
    cmd = sup.step(0.0).command
    assert cmd.axis == pytest.approx((0, 0, 1))
    assert cmd.omega == 1.0 and cmd.B_mag == 0.01
    sup2 = make(Scripted(lambda o: RollAction(axis=None, omega=-1.0)))
    arm(sup2)
    assert sup2.step(0.0).command.omega == 0.0


def test_none_action_means_stop():
    sup = make(Scripted(lambda o: None))
    arm(sup)
    d = sup.step(0.0)
    assert d.state == State.ACTIVE and isinstance(d.command, Stop)


def test_repeated_overruns_fault_but_single_overrun_is_tolerated():
    clock = FakeClock()
    sup = make(clock=clock, max_compute_time=0.05, max_overruns=3)
    arm(sup)
    clock.cost = 0.1
    for i in range(2):
        feed(sup, i * 0.1)
        assert sup.step(i * 0.1).state == State.ACTIVE
    clock.cost = 0.0
    feed(sup, 0.2)
    assert sup.step(0.2).state == State.ACTIVE     # counter resets
    clock.cost = 0.1
    states = []
    for i in range(3):
        feed(sup, 0.3 + i * 0.1)
        states.append(sup.step(0.3 + i * 0.1).state)
    assert states == [State.ACTIVE, State.ACTIVE, State.FAULT]


def test_panel_override_stops_and_hands_back_with_policy_reset():
    policy = Scripted(lambda o: RollAction(axis=(0, 0, 1), omega=0.3))
    sup = make(policy)
    arm(sup)
    sup.step(0.0)
    resets = policy.resets
    sup.set_override(True)
    d = sup.step(0.1)
    assert d.state == State.HUMAN and isinstance(d.command, Stop)
    feed(sup, 0.2)
    assert sup.step(0.2).command is None         # human owns the topics now
    sup.set_override(False)
    feed(sup, 0.3)
    d = sup.step(0.3)
    assert d.state == State.ACTIVE and policy.resets == resets + 1
    assert policy.calls[-1].dt == 0.0             # fresh episode after handback


def test_joystick_deflection_takes_over_and_teleops_rotating():
    sup = make()
    arm(sup)
    sup.step(0.0)
    # Push the stick fully right (ROS joy: right is -1 on axis 0).
    sup.on_joy([-1.0, 0.0], [], 0.05)
    feed(sup, 0.1)
    d = sup.step(0.1)
    assert d.state == State.HUMAN and isinstance(d.command, RollAction)
    # Rolling toward image-right = physical +Z, so axis = (ez, 0, -ex) = (1, 0, 0).
    assert d.command.axis == pytest.approx((1.0, 0.0, 0.0))
    assert d.command.omega == pytest.approx(sup.cfg.teleop_omega_max)
    # Release: stays HUMAN (latched) and stops once.
    sup.on_joy([0.0, 0.0], [], 0.15)
    feed(sup, 0.2)
    d = sup.step(0.2)
    assert d.state == State.HUMAN and isinstance(d.command, Stop)
    feed(sup, 0.3)
    assert sup.step(0.3).command is None
    # Stale joystick also stops teleop.
    sup.on_joy([0.0, 1.0], [], 0.35)
    feed(sup, 0.4)
    assert isinstance(sup.step(0.4).command, RollAction)
    feed(sup, 1.5)
    assert isinstance(sup.step(1.5).command, Stop)


def test_joystick_button_takeover_and_panel_handback():
    sup = make(joy_takeover_threshold=0.0, joy_takeover_button=3)
    arm(sup)
    sup.step(0.0)
    sup.on_joy([0.9, 0.0], [0, 0, 0, 0], 0.05)    # deflection ignored (threshold off)
    feed(sup, 0.1)
    assert sup.step(0.1).state == State.ACTIVE
    sup.on_joy([0.0, 0.0], [0, 0, 0, 1], 0.15)    # button press edge
    feed(sup, 0.2)
    assert sup.step(0.2).state == State.HUMAN
    sup.set_override(False)                       # panel "hand back"
    feed(sup, 0.3)
    assert sup.step(0.3).state == State.ACTIVE


def test_joystick_ignored_while_disabled():
    sup = make()
    sup.on_joy([1.0, 1.0], [], 0.0)
    arm(sup, now=0.1)
    assert sup.step(0.1).state == State.ACTIVE


def test_tip_task_requires_tip_mode_and_validates_actions():
    sup = make(TipSetpointPolicy())
    arm(sup, target=0.5)
    d = sup.step(0.0)
    assert d.state == State.ACTIVE and d.command == TipAction(desired_angle=0.5)
    both = Scripted(lambda o: TipAction(desired_angle=0.1, torque=1e-5))
    both.task = 'tip'
    sup2 = make(both)
    arm(sup2, target=0.5)
    assert sup2.step(0.0).state == State.FAULT


def test_tip_torque_is_clamped_and_angle_wrapped():
    pol = Scripted(lambda o: TipAction(torque=1.0))
    pol.task = 'tip'
    sup = make(pol, torque_max=2e-4)
    arm(sup, target=0.0)
    assert sup.step(0.0).command.torque == 2e-4
    pol2 = Scripted(lambda o: TipAction(desired_angle=3 * math.pi))
    pol2.task = 'tip'
    sup2 = make(pol2)
    arm(sup2, target=0.0)
    assert sup2.step(0.0).command.desired_angle == pytest.approx(-math.pi)


def test_external_fault_latches():
    sup = make()
    arm(sup)
    sup.step(0.0)
    sup.fault('control_mode rejected command')
    feed(sup, 0.1)
    d = sup.step(0.1)
    assert d.state == State.FAULT and isinstance(d.command, Stop)


def test_policy_task_must_match_config():
    with pytest.raises(ValueError):
        Supervisor(TipSetpointPolicy(), SupervisorConfig(task='rotating'))


@pytest.mark.parametrize('kwargs', [
    {'pose_timeout': 0.0}, {'target_timeout': -1.0}, {'max_overruns': 0},
    {'teleop_omega_max': 2.0, 'omega_max': 1.0}, {'task': 'force'},
])
def test_config_validation(kwargs):
    with pytest.raises(ValueError):
        SupervisorConfig(**kwargs)
