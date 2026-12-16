"""ROS-independent policy interface for the HybNetic policy controller.

A policy maps one :class:`Observation` to one action. The controller node
owns everything else: ROS I/O, freshness checks, safety clamps, and human
takeover. That keeps a policy small and testable offline, and lets a P
controller, a trained RL network, or an LLM planner sit behind the same
interface.

Two tasks are supported, matching the two ``control_mode`` modes that take
closed-loop commands:

``rotating``
    The capsule rolls on the workspace plane. Positions are physical metres
    ``(x, z)`` in the XZ workspace plane (the same frame as
    ``hybnetic_position_control``). The action is a :class:`RollAction`:
    rotation axis + angular speed (+ optional field magnitude) for
    ``control_mode``'s rotating mode.

``tip``
    The tethered tip is steered in angle. ``heading`` is the tip angle in the
    X–Z plane (rad, from +Z toward +X, as in ``tip_control_math``). The
    action is a :class:`TipAction`: either a desired angle for
    ``control_mode``'s built-in orientation PI, or a direct torque.

Writing a policy::

    from hybnetic_policy_control.policy import Policy, RollAction

    class MyPolicy(Policy):
        task = 'rotating'

        def __init__(self, gain=1.0):
            self.gain = gain

        def act(self, obs):
            ...
            return RollAction(axis=(ax, 0.0, az), omega=w)

Then launch the node with ``policy:=my_pkg.my_module:MyPolicy`` and
``policy_params:='{"gain": 2.0}'``.
"""
from __future__ import annotations

import importlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Tuple, Union

TASKS = ('rotating', 'tip')


@dataclass(frozen=True)
class Observation:
    """Everything a policy sees on one control tick.

    Attributes:
        t: Controller time [s] (monotonic, arbitrary origin).
        dt: Time since the previous policy call [s]; 0.0 on the first call
            after a reset.
        task: ``'rotating'`` or ``'tip'``.
        position: Tracked position ``(x, z)`` [m] in the workspace plane.
        heading: Tracked heading [rad]. Rotating: the tracker's Pose2D theta.
            Tip: the tip angle used by ``control_mode``'s tip mode.
        target_position: Target ``(x, z)`` [m], or None (tip task).
        target_heading: Target heading [rad], or None (rotating task).
        pose_age: Age of the tracked pose [s] when the tick started.
    """

    t: float
    dt: float
    task: str
    position: Tuple[float, float]
    heading: float
    target_position: Optional[Tuple[float, float]] = None
    target_heading: Optional[float] = None
    pose_age: float = 0.0


@dataclass(frozen=True)
class RollAction:
    """Rotating-mode command.

    Attributes:
        axis: Rotation axis (any nonzero length; normalised by the node), or
            None to keep the previous axis (e.g. when stopping in a deadzone).
        omega: Angular speed [rad/s], clamped to ``[0, omega_max]``.
        B_mag: Field magnitude [T], or None to leave it unchanged.
    """

    axis: Optional[Tuple[float, float, float]]
    omega: float
    B_mag: Optional[float] = None


@dataclass(frozen=True)
class TipAction:
    """Tip-mode command: set exactly one of the two fields.

    Attributes:
        desired_angle: Target angle [rad] for ``control_mode``'s built-in
            orientation PI (``tip.input_mode=orientation``).
        torque: Torque about +Y [N m] applied directly
            (``tip.input_mode=torque``), clamped to ``torque_max``.
    """

    desired_angle: Optional[float] = None
    torque: Optional[float] = None


Action = Union[RollAction, TipAction]


class Policy(ABC):
    """Base class for swappable controllers.

    Subclasses set :attr:`task` and implement :meth:`act`. Constructor
    keyword arguments come from the node's ``policy_params`` JSON object.
    """

    #: ``'rotating'`` or ``'tip'``.
    task: str = ''

    def reset(self) -> None:
        """Clear internal state (integrators, RNN memory, plans).

        Called whenever the controller (re)starts driving: on enable, after
        a human hands control back, and after a watchdog stop.
        """

    @abstractmethod
    def act(self, obs: Observation) -> Optional[Action]:
        """Return the next command, or None to stop and hold."""

    @property
    def name(self) -> str:
        """Short name shown in the status topic."""
        return type(self).__name__


def load_policy(spec: str, params: Union[str, dict, None] = None) -> Policy:
    """Instantiate a policy from ``'package.module:ClassName'``.

    Args:
        spec: Import path and class name separated by a colon.
        params: Constructor kwargs, as a dict or a JSON object string.

    Raises:
        ValueError: The spec or params are malformed, or the class is not a
            :class:`Policy` with a supported task.
    """
    module_name, sep, class_name = spec.partition(':')
    if not sep or not module_name or not class_name:
        raise ValueError(f"policy must look like 'package.module:ClassName', got {spec!r}")
    if isinstance(params, str):
        params = json.loads(params) if params.strip() else {}
    params = params or {}
    if not isinstance(params, dict):
        raise ValueError('policy_params must be a JSON object')
    cls = getattr(importlib.import_module(module_name), class_name, None)
    if not (isinstance(cls, type) and issubclass(cls, Policy)):
        raise ValueError(f'{spec!r} is not a Policy subclass')
    policy = cls(**params)
    if policy.task not in TASKS:
        raise ValueError(f'{spec!r} has unsupported task {policy.task!r}')
    return policy
