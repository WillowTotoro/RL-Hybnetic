"""Built-in policies.

``ProportionalRollPolicy`` and ``TipSetpointPolicy`` are the defaults and
reproduce today's behaviour: the P law of ``hybnetic_position_control`` and
the orientation PI that already runs inside ``control_mode``'s tip mode.
``TipPIPolicy`` is an example of a policy that outputs torque directly, the
same shape an RL policy for the tip would have.
"""
from __future__ import annotations

import math

from hybnetic_policy_control.policy import Observation, Policy, RollAction, TipAction

DEFAULT_POLICIES = {
    'rotating': 'hybnetic_policy_control.policies:ProportionalRollPolicy',
    'tip': 'hybnetic_policy_control.policies:TipSetpointPolicy',
}


def wrap_angle(angle: float) -> float:
    """Return the shortest directed angle in [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class ProportionalRollPolicy(Policy):
    """Roll toward the target: ``omega = min(k_omega * distance, omega_max)``.

    Same law, gains and deadzone as ``position_controller_node``: the
    rotation axis is perpendicular to the error in the XZ plane, and inside
    the deadzone omega is 0 and the axis is left unchanged.
    """

    task = 'rotating'

    def __init__(self, k_omega: float = 15.0, omega_max: float = 1.0,
                 deadzone_m: float = 0.006):
        if k_omega < 0 or omega_max < 0 or deadzone_m < 0:
            raise ValueError('k_omega, omega_max and deadzone_m must be nonnegative')
        self.k_omega = float(k_omega)
        self.omega_max = float(omega_max)
        self.deadzone_m = float(deadzone_m)

    def act(self, obs: Observation) -> RollAction:
        ex = obs.target_position[0] - obs.position[0]
        ez = obs.target_position[1] - obs.position[1]
        distance = math.hypot(ex, ez)
        if distance < self.deadzone_m:
            return RollAction(axis=None, omega=0.0)
        # Motion direction (ex, ez) -> axis (ez, 0, -ex) / distance.
        axis = (ez / distance, 0.0, -ex / distance)
        return RollAction(axis=axis, omega=min(self.k_omega * distance, self.omega_max))


class TipSetpointPolicy(Policy):
    """Pass the target angle to ``control_mode``'s built-in orientation PI."""

    task = 'tip'

    def act(self, obs: Observation) -> TipAction:
        return TipAction(desired_angle=obs.target_heading)


class TipPIPolicy(Policy):
    """External PI on tip angle that outputs torque directly.

    Clamping anti-windup: the integrator only grows when the output is not
    saturated in the direction of the error. Unlike the built-in PI it cannot
    see field residuals, so prefer ``TipSetpointPolicy`` unless you are
    testing a torque-output policy pipeline.
    """

    task = 'tip'

    def __init__(self, kp: float = 1e-4, ki: float = 5e-5,
                 integral_limit: float = 2.0, torque_max: float = 2e-4):
        if min(kp, ki) < 0 or integral_limit <= 0 or torque_max <= 0:
            raise ValueError('gains must be nonnegative and limits positive')
        self.kp, self.ki = float(kp), float(ki)
        self.integral_limit = float(integral_limit)
        self.torque_max = float(torque_max)
        self._integral = 0.0

    def reset(self) -> None:
        self._integral = 0.0

    def act(self, obs: Observation) -> TipAction:
        error = wrap_angle(obs.target_heading - obs.heading)
        candidate = max(-self.integral_limit,
                        min(self.integral_limit, self._integral + error * obs.dt))
        raw = self.kp * error + self.ki * candidate
        saturated = abs(raw) > self.torque_max
        if not (saturated and raw * error > 0):
            self._integral = candidate
        raw = self.kp * error + self.ki * self._integral
        return TipAction(torque=max(-self.torque_max, min(self.torque_max, raw)))
