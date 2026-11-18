"""One bounded local DLS correction per measurement, in metres and Tesla."""

from dataclasses import dataclass
from typing import Callable

import numpy as np


def _vector(value, size, name):
    result = np.array(value, dtype=float, copy=True)
    if result.shape != (size,) or not np.all(np.isfinite(result)):
        raise ValueError(f'{name} must be a finite ({size},) vector')
    return result


def sensor_to_model(field_sensor_t, quaternion_xyzw):
    """Rotate sensor axes into model axes using an active xyzw quaternion."""
    field = _vector(field_sensor_t, 3, 'field_sensor_t')
    q = _vector(quaternion_xyzw, 4, 'quaternion_xyzw')
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError('quaternion must have a nonzero, finite norm')
    q /= norm
    xyz, w = q[:3], q[3]
    return field + 2 * np.cross(xyz, np.cross(xyz, field) + w * field)


def hybnetic_predictor(magnet_angles_rad, coil_current_a):
    """Capture actuator state for all field evaluations in a single update."""
    from field_model.field_models import calculate_total_field

    angles = _vector(magnet_angles_rad, 4, 'magnet_angles_rad')
    current = float(coil_current_a)
    if not np.isfinite(current):
        raise ValueError('coil_current_a must be finite')
    return lambda position_m: calculate_total_field(angles, current, position_m)


@dataclass(frozen=True)
class EstimatorConfig:
    """Initial tuning values, not validated hardware operating limits.

    Damping and singular-value thresholds have units T/m. Bounds are an
    axis-aligned box in model coordinates, not a cylindrical workspace.
    """

    lower_m: tuple = (-0.25, -0.25, -0.25)
    upper_m: tuple = (0.25, 0.25, 0.25)
    difference_step_m: float = 1e-4
    damping_t_per_m: float = 1e-3
    max_step_m: float = 0.0025
    min_singular_t_per_m: float = 1e-5
    max_condition: float = 1e3
    max_residual_t: float = 0.005
    residual_tolerance_t: float = 1e-8

    def __post_init__(self):
        lower = _vector(self.lower_m, 3, 'lower_m')
        upper = _vector(self.upper_m, 3, 'upper_m')
        if np.any(lower >= upper):
            raise ValueError('lower_m must be strictly below upper_m')
        object.__setattr__(self, 'lower_m', tuple(lower))
        object.__setattr__(self, 'upper_m', tuple(upper))
        for name in ('difference_step_m', 'damping_t_per_m', 'max_step_m',
                     'min_singular_t_per_m', 'max_condition', 'max_residual_t',
                     'residual_tolerance_t'):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be positive and finite')
        if self.max_condition < 1:
            raise ValueError('max_condition must be at least 1')


@dataclass(frozen=True)
class Estimate:
    """Diagnostics at the starting point; residual_after_t at returned position."""

    position_m: np.ndarray
    accepted: bool
    status: str
    residual_before_t: float
    residual_after_t: float
    singular_values_t_per_m: np.ndarray
    condition_number: float
    step_m: np.ndarray


class PositionTracker:
    """Warm-start position tracker. Invalid inputs raise without changing state.

    A predictor maps position_m (3,) to field_t (3,) in the same frame and
    must keep actuator state fixed throughout each update. Call once per new
    measurement, never repeatedly on a stale sample to bypass the step limit.
    """

    def __init__(self, initial_position_m, config=None):
        self.config = config if config is not None else EstimatorConfig()
        self.reset(initial_position_m)

    @property
    def position_m(self):
        return self._position.copy()

    def reset(self, position_m):
        position = _vector(position_m, 3, 'position_m')
        if (np.any(position < self.config.lower_m)
                or np.any(position > self.config.upper_m)):
            raise ValueError('initial position must be inside workspace bounds')
        self._position = position

    def update(self, field_sensor_t, quaternion_xyzw,
               predictor: Callable[[np.ndarray], np.ndarray]):
        measured = sensor_to_model(field_sensor_t, quaternion_xyzw)
        cfg = self.config
        start = self._position.copy()

        def field(position):
            return _vector(predictor(position.copy()), 3, 'predicted field')

        residual = measured - field(start)
        before = float(np.linalg.norm(residual))
        singular = np.full(3, np.nan)
        condition = float('inf')

        def result(status, accepted=False, position=None, after=None):
            pos = start if position is None else position
            return Estimate(pos.copy(), accepted, status, before,
                            before if after is None else after,
                            singular.copy(), condition, pos - start)

        if before > cfg.max_residual_t:
            return result('large_residual')

        # Full spatial derivative: J[i, j] = dB_i / dx_j. Use clipped
        # differences at workspace boundaries to avoid querying outside them.
        jacobian = np.empty((3, 3))
        for axis in range(3):
            plus, minus = start.copy(), start.copy()
            plus[axis] = min(start[axis] + cfg.difference_step_m, cfg.upper_m[axis])
            minus[axis] = max(start[axis] - cfg.difference_step_m, cfg.lower_m[axis])
            jacobian[:, axis] = (field(plus) - field(minus)) / (plus[axis] - minus[axis])
        u, singular, vt = np.linalg.svd(jacobian, full_matrices=False)
        condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else float('inf')
        if singular[-1] < cfg.min_singular_t_per_m or condition > cfg.max_condition:
            return result('poor_conditioning')
        if before <= cfg.residual_tolerance_t:
            return result('converged', accepted=True)

        # SVD form of (J.T J + lambda^2 I)^-1 J.T residual.
        gains = singular / (singular**2 + cfg.damping_t_per_m**2)
        step = vt.T @ (gains * (u.T @ residual))
        length = np.linalg.norm(step)
        if length > cfg.max_step_m:
            step *= cfg.max_step_m / length

        # Bounded backtracking: never commit a worsening nonlinear update.
        for scale in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
            candidate = np.clip(start + scale * step, cfg.lower_m, cfg.upper_m)
            after = float(np.linalg.norm(measured - field(candidate)))
            if after < before:
                self._position = candidate.copy()
                return result('updated', True, candidate, after)
        return result('no_improvement')
