"""Policy interface, loader and built-in policies (no ROS needed)."""
import math

import pytest

from hybnetic_policy_control.policies import (
    DEFAULT_POLICIES, ProportionalRollPolicy, TipPIPolicy, TipSetpointPolicy)
from hybnetic_policy_control.policy import Observation, Policy, RollAction, load_policy


def roll_obs(pos, target, dt=0.1):
    return Observation(t=0.0, dt=dt, task='rotating', position=pos, heading=0.0,
                       target_position=target)


def tip_obs(angle, target, dt=0.1):
    return Observation(t=0.0, dt=dt, task='tip', position=(0.0, 0.0), heading=angle,
                       target_heading=target)


def reference_position_controller(pose, target, k=15.0, w_max=1.0, deadzone=0.006):
    """The law in hybnetic_position_control/position_controller_node.py."""
    ex, ez = target[0] - pose[0], target[1] - pose[1]
    d = math.hypot(ex, ez)
    if d < deadzone:
        return None, 0.0
    return (ez / d, 0.0, -ex / d), min(k * d, w_max)


@pytest.mark.parametrize('pose,target', [
    ((0.0, 0.0), (0.02, 0.0)),
    ((0.01, -0.03), (-0.04, 0.05)),
    ((0.0, 0.0), (0.003, 0.003)),      # inside deadzone
    ((0.0, 0.0), (0.0, 0.5)),          # saturates omega_max
])
def test_default_roll_policy_matches_position_controller(pose, target):
    action = ProportionalRollPolicy().act(roll_obs(pose, target))
    axis, omega = reference_position_controller(pose, target)
    assert action.omega == pytest.approx(omega)
    if axis is None:
        assert action.axis is None
    else:
        assert action.axis == pytest.approx(axis)


def test_roll_axis_is_perpendicular_to_motion_in_xz_plane():
    action = ProportionalRollPolicy().act(roll_obs((0.0, 0.0), (0.03, 0.04)))
    ax, ay, az = action.axis
    assert ay == 0.0
    assert ax * 0.03 + az * 0.04 == pytest.approx(0.0)
    assert math.hypot(ax, az) == pytest.approx(1.0)


def test_tip_setpoint_policy_delegates_to_builtin_pi():
    action = TipSetpointPolicy().act(tip_obs(0.1, 0.7))
    assert action.desired_angle == 0.7 and action.torque is None


def test_tip_pi_policy_integrates_and_resets():
    policy = TipPIPolicy(kp=1e-4, ki=5e-5, torque_max=1.0)
    first = policy.act(tip_obs(0.0, 0.5, dt=0.0)).torque
    assert first == pytest.approx(1e-4 * 0.5)
    second = policy.act(tip_obs(0.0, 0.5, dt=1.0)).torque
    assert second == pytest.approx(1e-4 * 0.5 + 5e-5 * 0.5)
    policy.reset()
    assert policy.act(tip_obs(0.0, 0.5, dt=0.0)).torque == pytest.approx(first)


def test_tip_pi_policy_wraps_error_and_stops_windup_when_saturated():
    policy = TipPIPolicy(kp=1e-4, ki=1e-4, torque_max=1e-5)
    # 179 deg -> -179 deg is a +2 deg error, not -358 deg.
    action = policy.act(tip_obs(math.radians(179), math.radians(-179), dt=0.0))
    assert action.torque > 0
    for _ in range(100):
        assert abs(policy.act(tip_obs(0.0, 1.0, dt=0.1)).torque) <= 1e-5
    assert policy._integral == pytest.approx(0.0)


def test_load_policy_from_spec_with_json_params():
    policy = load_policy(DEFAULT_POLICIES['rotating'], '{"k_omega": 3.0}')
    assert isinstance(policy, ProportionalRollPolicy) and policy.k_omega == 3.0
    assert isinstance(load_policy(DEFAULT_POLICIES['tip'], ''), TipSetpointPolicy)


class NotAPolicy:
    task = 'rotating'


class NoTask(Policy):
    def act(self, obs):
        return RollAction(axis=None, omega=0.0)


@pytest.mark.parametrize('spec,params', [
    ('hybnetic_policy_control.policies', None),                     # no class
    ('test_policies:NotAPolicy', None),                             # wrong base
    ('test_policies:NoTask', None),                                 # no task
    (DEFAULT_POLICIES['rotating'], '[1, 2]'),                       # not an object
])
def test_load_policy_rejects_bad_specs(spec, params):
    with pytest.raises(ValueError):
        load_policy(spec, params)
