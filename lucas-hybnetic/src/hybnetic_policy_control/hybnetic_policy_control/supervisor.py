"""Watchdog and human-takeover arbitration, independent of ROS.

The :class:`Supervisor` decides on every tick who may command the robot and
what is sent. The node feeds it timestamped inputs and publishes the
:class:`Decision` it returns.

States (highest priority first):

``DISABLED``
    The enable topic is False (or was never received).
``FAULT``
    Latched. The policy raised, returned an invalid action, overran its time
    budget too often, or ``control_mode`` left the expected mode while the
    policy was driving (e.g. HALT, Emergency Stop, tab change). Cleared only
    by a fresh False -> True edge on the enable topic.
``HUMAN``
    The operator has control: the panel's takeover toggle is on, or the
    joystick was moved / its takeover button pressed (latched until the
    panel hands back or the controller is re-enabled). In the rotating task
    the joystick steers the capsule directly while in this state.
``WAITING``
    Enabled but an input is missing or stale (control_mode not in the
    expected mode yet, tracker pose, or target). The robot is stopped.
    A target is required: a policy never runs without one.
``ACTIVE``
    The policy is driving.

Every transition out of ``ACTIVE`` (or out of joystick teleop) emits one
:class:`Stop` so a stale command never persists in ``control_mode``, which
has no command timeout of its own.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional, Sequence, Tuple, Union

from hybnetic_policy_control.policy import (
    Observation, Policy, RollAction, TipAction)
from hybnetic_policy_control.policies import wrap_angle

#: control_mode ``mode`` value each task requires.
REQUIRED_MODE = {'rotating': 'rotating', 'tip': 'tip_control'}


class State(str, Enum):
    DISABLED = 'DISABLED'
    FAULT = 'FAULT'
    HUMAN = 'HUMAN'
    WAITING = 'WAITING'
    ACTIVE = 'ACTIVE'


@dataclass(frozen=True)
class Stop:
    """Stop the robot: omega 0 (rotating) or hold the current angle (tip)."""


Command = Union[RollAction, TipAction, Stop, None]


@dataclass
class SupervisorConfig:
    task: str = 'rotating'
    pose_timeout: float = 0.5        # s; tracker pose older than this stops the robot
    target_timeout: float = 0.0      # s; 0 = targets never expire
    status_timeout: float = 1.0      # s; freshness of control_mode's polled 'mode'
    joy_timeout: float = 0.5         # s; joystick freshness (teleop stops when stale)
    max_compute_time: float = 0.05   # s; policy.act() budget per tick
    max_overruns: int = 3            # consecutive overruns before FAULT
    omega_max: float = 1.0           # rad/s hard cap on policy omega
    B_mag_max: float = 0.02          # T hard cap on policy B_mag
    torque_max: float = 2e-4         # N m hard cap on policy torque
    joy_takeover_axes: Sequence[int] = (0, 1)
    joy_takeover_threshold: float = 0.5   # |axis| above this grabs control; <=0 disables
    joy_takeover_button: int = -1         # button index that grabs control; -1 disables
    teleop_enabled: bool = True           # rotating task: joystick steers in HUMAN
    teleop_axis_x: int = 0                # stick axis for image-x (right)
    teleop_axis_y: int = 1                # stick axis for image-up
    teleop_sign_x: float = -1.0           # ROS joy: left is +1, so -1 maps right -> +x
    teleop_sign_y: float = 1.0            # ROS joy: up is +1
    teleop_deadband: float = 0.1
    teleop_omega_max: float = 0.5         # rad/s at full stick

    def __post_init__(self):
        if self.task not in REQUIRED_MODE:
            raise ValueError(f'task must be one of {tuple(REQUIRED_MODE)}')
        for name in ('pose_timeout', 'status_timeout', 'joy_timeout', 'max_compute_time',
                     'omega_max', 'B_mag_max', 'torque_max', 'teleop_omega_max'):
            if not getattr(self, name) > 0:
                raise ValueError(f'{name} must be positive')
        if self.target_timeout < 0:
            raise ValueError('target_timeout must be >= 0 (0 disables)')
        if self.max_overruns < 1:
            raise ValueError('max_overruns must be >= 1')
        if not 0 <= self.teleop_deadband < 1:
            raise ValueError('teleop_deadband must be in [0, 1)')
        if self.teleop_omega_max > self.omega_max:
            raise ValueError('teleop_omega_max must not exceed omega_max')


@dataclass(frozen=True)
class Decision:
    state: State
    reason: str
    command: Command = None
    #: Position (x, z) [m] to publish as the field evaluation point, if any.
    field_position: Optional[Tuple[float, float]] = None


@dataclass
class _Stamped:
    value: object = None
    t: Optional[float] = None


@dataclass
class _Joy:
    axes: Tuple[float, ...] = ()
    buttons: Tuple[int, ...] = ()
    t: Optional[float] = None
    prev_buttons: Tuple[int, ...] = field(default_factory=tuple)


class Supervisor:
    """Arbitrates between the policy, the watchdog and the human."""

    def __init__(self, policy: Policy, config: SupervisorConfig,
                 clock: Callable[[], float] = time.perf_counter):
        if policy.task != config.task:
            raise ValueError(
                f'policy {policy.name} is for task {policy.task!r}, node task is {config.task!r}')
        self.policy = policy
        self.cfg = config
        self._perf = clock
        self.state = State.DISABLED
        self.reason = 'waiting for enable'
        self._enabled = False
        self._fault: Optional[str] = None
        self._panel_override = False
        self._joy_latched = False
        self._was_active = False      # ACTIVE at least once since the last enable edge
        self._needs_reset = True
        self._last_policy_t: Optional[float] = None
        self._overruns = 0
        self._teleop_moving = False
        self._pose = _Stamped()       # value: ((x, z), heading)
        self._target = _Stamped()     # value: (x, z) or heading
        self._status = _Stamped()     # value: control_mode mode string
        self._joy = _Joy()

    # ── inputs ────────────────────────────────────────────────────────────

    def set_enabled(self, enabled: bool) -> None:
        if enabled and not self._enabled:
            # Fresh enable edge: re-arm after faults and hand control back.
            self._fault = None
            self._joy_latched = False
            self._was_active = False
            self._needs_reset = True
            self._overruns = 0
        self._enabled = bool(enabled)

    def set_override(self, human: bool) -> None:
        """Panel takeover toggle. False also releases a joystick takeover."""
        self._panel_override = bool(human)
        if not human and self._joy_latched:
            self._joy_latched = False
            self._needs_reset = True

    def on_status(self, mode: str, now: float) -> None:
        self._status = _Stamped(mode, now)

    def on_pose(self, position: Tuple[float, float], heading: float, now: float) -> None:
        if all(math.isfinite(v) for v in (*position, heading)):
            self._pose = _Stamped((tuple(position), heading), now)

    def on_target(self, target, now: float) -> None:
        values = target if isinstance(target, tuple) else (target,)
        if all(math.isfinite(v) for v in values):
            self._target = _Stamped(target, now)

    def on_joy(self, axes: Sequence[float], buttons: Sequence[int], now: float) -> None:
        axes = tuple(float(a) if math.isfinite(a) else 0.0 for a in axes)
        buttons = tuple(int(b) for b in buttons)
        prev = self._joy.buttons
        self._joy = _Joy(axes, buttons, now, prev)
        cfg = self.cfg
        grabbed = False
        if cfg.joy_takeover_threshold > 0:
            grabbed = any(i < len(axes) and abs(axes[i]) > cfg.joy_takeover_threshold
                          for i in cfg.joy_takeover_axes)
        b = cfg.joy_takeover_button
        if 0 <= b < len(buttons) and buttons[b] and not (b < len(prev) and prev[b]):
            grabbed = True
        if grabbed and self._enabled:
            self._joy_latched = True

    def fault(self, reason: str) -> None:
        """Latch an external fault (e.g. control_mode rejected a command)."""
        if self._enabled and self._fault is None:
            self._fault = reason

    # ── helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _fresh(stamped: _Stamped, now: float, timeout: float) -> bool:
        return stamped.t is not None and 0.0 <= now - stamped.t <= timeout

    def _mode_ok(self, now: float) -> bool:
        return (self._fresh(self._status, now, self.cfg.status_timeout)
                and self._status.value == REQUIRED_MODE[self.cfg.task])

    def _pose_position(self, now: float) -> Optional[Tuple[float, float]]:
        if self._fresh(self._pose, now, self.cfg.pose_timeout):
            return self._pose.value[0]
        return None

    def _teleop(self, now: float) -> Optional[RollAction]:
        """Joystick stick -> rolling command, or None when centred/stale."""
        cfg = self.cfg
        if cfg.task != 'rotating' or not cfg.teleop_enabled:
            return None
        joy = self._joy
        if joy.t is None or not 0.0 <= now - joy.t <= cfg.joy_timeout:
            return None
        axes = joy.axes

        def axis(i):
            return axes[i] if 0 <= i < len(axes) else 0.0

        sx = cfg.teleop_sign_x * axis(cfg.teleop_axis_x)   # image right
        sy = cfg.teleop_sign_y * axis(cfg.teleop_axis_y)   # image up
        mag = min(1.0, math.hypot(sx, sy))
        if mag <= cfg.teleop_deadband:
            return None
        # Image right -> physical +Z, image up -> physical +X (image-Y down = -X).
        mx, mz = sy, sx
        n = math.hypot(mx, mz)
        omega = (mag - cfg.teleop_deadband) / (1.0 - cfg.teleop_deadband) * cfg.teleop_omega_max
        return RollAction(axis=(mz / n, 0.0, -mx / n), omega=omega)

    def _validate(self, action) -> Command:
        cfg = self.cfg
        if action is None:
            return Stop()
        if cfg.task == 'rotating':
            if not isinstance(action, RollAction):
                raise ValueError(f'expected RollAction, got {type(action).__name__}')
            if not math.isfinite(action.omega):
                raise ValueError('omega is not finite')
            axis = None
            if action.axis is not None:
                if len(action.axis) != 3 or not all(math.isfinite(a) for a in action.axis):
                    raise ValueError('axis must be 3 finite values')
                n = math.sqrt(sum(a * a for a in action.axis))
                if n < 1e-9:
                    raise ValueError('axis must be nonzero')
                axis = tuple(float(a) / n for a in action.axis)
            B_mag = action.B_mag
            if B_mag is not None:
                if not math.isfinite(B_mag):
                    raise ValueError('B_mag is not finite')
                B_mag = min(max(float(B_mag), 0.0), cfg.B_mag_max)
            omega = min(max(float(action.omega), 0.0), cfg.omega_max)
            return RollAction(axis=axis, omega=omega, B_mag=B_mag)
        if not isinstance(action, TipAction):
            raise ValueError(f'expected TipAction, got {type(action).__name__}')
        if (action.desired_angle is None) == (action.torque is None):
            raise ValueError('TipAction needs exactly one of desired_angle or torque')
        if action.desired_angle is not None:
            if not math.isfinite(action.desired_angle):
                raise ValueError('desired_angle is not finite')
            return TipAction(desired_angle=wrap_angle(float(action.desired_angle)))
        if not math.isfinite(action.torque):
            raise ValueError('torque is not finite')
        return TipAction(torque=min(max(float(action.torque), -cfg.torque_max), cfg.torque_max))

    def _transition(self, state: State, reason: str, command: Command = None,
                    field_position=None) -> Decision:
        driving = self.state == State.ACTIVE or self._teleop_moving
        if state != State.ACTIVE and driving and command is None:
            command = Stop()
        if state != State.HUMAN:
            self._teleop_moving = False
        if state != State.ACTIVE:
            self._needs_reset = True
        self.state, self.reason = state, reason
        return Decision(state, reason, command, field_position)

    # ── main tick ─────────────────────────────────────────────────────────

    def step(self, now: float) -> Decision:
        """Advance one control tick at ROS/monotonic time ``now`` [s]."""
        if not self._enabled:
            return self._transition(State.DISABLED, 'disabled')
        if self._fault is not None:
            return self._transition(State.FAULT, self._fault)
        if self._panel_override or self._joy_latched:
            return self._human(now)
        if not self._mode_ok(now):
            if self._was_active:
                mode = self._status.value if self._fresh(
                    self._status, now, self.cfg.status_timeout) else 'no status'
                self._fault = (f'control_mode left {REQUIRED_MODE[self.cfg.task]!r} '
                               f'({mode}); re-enable to resume')
                return self._transition(State.FAULT, self._fault)
            return self._transition(
                State.WAITING, f'waiting for control_mode={REQUIRED_MODE[self.cfg.task]}')
        if not self._fresh(self._pose, now, self.cfg.pose_timeout):
            return self._transition(State.WAITING, 'tracker pose missing or stale')
        if self._target.t is None or (
                self.cfg.target_timeout > 0
                and not self._fresh(self._target, now, self.cfg.target_timeout)):
            return self._transition(State.WAITING, 'target missing or stale')
        return self._run_policy(now)

    def _human(self, now: float) -> Decision:
        who = 'panel' if self._panel_override else 'joystick'
        teleop = self._teleop(now)
        position = self._pose_position(now)
        if teleop is not None and self._mode_ok(now):
            self._teleop_moving = True
            self.state, self.reason = State.HUMAN, f'{who} takeover (joystick driving)'
            return Decision(State.HUMAN, self.reason, teleop, position)
        command = Stop() if (self.state == State.ACTIVE or self._teleop_moving) else None
        self._teleop_moving = False
        self._needs_reset = True
        self.state, self.reason = State.HUMAN, f'{who} takeover'
        return Decision(State.HUMAN, self.reason, command)

    def _run_policy(self, now: float) -> Decision:
        if self._needs_reset:
            try:
                self.policy.reset()
            except Exception as exc:  # noqa: BLE001 — any policy error is a fault
                return self._fault_now(f'policy reset failed: {exc!r}')
            self._needs_reset = False
            self._last_policy_t = None
        (position, heading), pose_t = self._pose.value, self._pose.t
        target = self._target.value
        obs = Observation(
            t=now,
            dt=0.0 if self._last_policy_t is None else max(0.0, now - self._last_policy_t),
            task=self.cfg.task,
            position=position,
            heading=heading,
            target_position=target if self.cfg.task == 'rotating' else None,
            target_heading=target if self.cfg.task == 'tip' else None,
            pose_age=now - pose_t,
        )
        start = self._perf()
        try:
            action = self.policy.act(obs)
            command = self._validate(action)
        except Exception as exc:  # noqa: BLE001 — any policy error is a fault
            return self._fault_now(f'policy error: {exc!r}')
        elapsed = self._perf() - start
        self._last_policy_t = now
        if elapsed > self.cfg.max_compute_time:
            self._overruns += 1
            if self._overruns >= self.cfg.max_overruns:
                return self._fault_now(
                    f'policy overran {self.cfg.max_compute_time * 1e3:.0f} ms budget '
                    f'{self._overruns}x in a row ({elapsed * 1e3:.0f} ms)')
        else:
            self._overruns = 0
        self._was_active = True
        self.state, self.reason = State.ACTIVE, 'policy driving'
        return Decision(State.ACTIVE, self.reason, command, position)

    def _fault_now(self, reason: str) -> Decision:
        self._fault = reason
        # Always stop, even if the policy failed on its very first tick.
        return self._transition(State.FAULT, reason, Stop())
