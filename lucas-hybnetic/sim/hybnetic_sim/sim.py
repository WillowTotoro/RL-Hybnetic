"""Tube-phantom tether simulation driven by the 4 REGO permanent magnets (coil off)."""
from __future__ import annotations

import math
import tomllib
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .field_grid import PhasorFieldGrid
from .fluid import cross
from .motors import HoldMotors, MotorPrefs
from .scene import MAGNET_POSITIONS, TIP_BODY, build_model

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'config.toml'


def load_config(path=None, overrides=None):
    with open(path or DEFAULT_CONFIG, 'rb') as f:
        cfg = tomllib.load(f)
    for section, values in (overrides or {}).items():
        cfg[section].update(values)
    return cfg


@dataclass
class TipState:
    """Ground-truth tip magnet state, T frame."""

    position: np.ndarray     # magnet centre, m
    axis: np.ndarray         # unit tether axis pointing toward the red tip
    angle: float             # tracker convention: from +Z toward +X, about +Y
    field: np.ndarray        # B at the magnet, T
    torque: np.ndarray       # m x B, N m
    force: np.ndarray        # (m . grad) B, N


class YTubeSim:
    """Physics plus magnetic coupling. Actuators: 4 magnet angles and tether insertion."""

    def __init__(self, cfg=None, grid=None):
        self.cfg = cfg or load_config()
        self.model, self.info = build_model(self.cfg)
        self.data = mujoco.MjData(self.model)
        fg = self.cfg['field_grid']
        self.grid = grid or PhasorFieldGrid.build(fg['x'], fg['y'], fg['z'], fg['spacing'])
        self.tip_id = self.model.body(TIP_BODY).id
        self.site_id = self.model.site('tip_magnet').id
        self.mag_qpos = [self.model.joint(f'magnet{i + 1}').qposadr[0] for i in range(4)]
        self.insert_qpos = self.model.joint('insert').qposadr[0]
        tip = self.cfg['tip']
        self.moment = tip['dipole_moment'] * tip['dipole_sign']
        self.max_mag_speed = math.radians(self.cfg['magnets']['max_speed_deg'])
        # Delay between a magnet command and the drives starting on it (inverse solver + bus).
        self.command_latency = float(self.cfg['magnets'].get('latency', 0.0))
        self._pending = deque()
        # 'flat': turn at up to max_speed_deg. 'real': the control loop of the Hybnetic computer (motors.py).
        self.motors = None
        if self.cfg['magnets'].get('motors', 'flat') == 'real':
            self.motors = HoldMotors(MotorPrefs(scale=float(self.cfg['magnets'].get('motor_scale', 1.0))))
        # REGO head position over the bench (X, Z), m. The arm can carry the head along a long
        # phantom; the field map moves with it.
        self.head = np.zeros(2)
        self.head_target = np.zeros(2)
        self.max_head_speed = float(self.cfg['magnets'].get('max_head_speed', 0.03))
        self._head_bodies = [self.model.body(f'magnet{i + 1}').id for i in range(4)]
        self._renderers = {}
        self.fluid = None
        fl = self.cfg.get('fluid', {})
        if fl.get('enabled', False):
            from .fluid import FluidDrag, FluidParams
            self.fluid = FluidDrag(self, FluidParams(**{k: v for k, v in fl.items() if k != 'enabled'}))
        self.reset()

    # ------------------------------------------------------------------ control
    def reset(self, magnet_angles=None, insertion=None):
        mujoco.mj_resetData(self.model, self.data)
        init = self.cfg['magnets']['initial_deg']
        self.magnet_angles = np.radians(init) if magnet_angles is None else np.array(magnet_angles, float)
        self.magnet_targets = self.magnet_angles.copy()
        self._pending.clear()
        if self.motors:
            self.motors.reset()
        self.head = self.head_target.copy()
        self._place_head()
        ins = self.cfg['feeder']['start_insertion'] if insertion is None else insertion
        self.insertion_target = ins
        self.insertion_rate = 0.0
        self.data.qpos[self.insert_qpos] = ins
        self.data.ctrl[0] = ins
        self._write_magnets()
        mujoco.mj_forward(self.model, self.data)
        self._apply_magnetic_wrench()

    def set_magnet_targets(self, angles):
        """Target angles (rad) for the 4 magnet servos; rate-limited like the real drives.

        With `command_latency` > 0 the drives only start on it that much later."""
        a = np.asarray(angles, dtype=float).copy()
        if self.command_latency > 0.0:
            self._pending.append((self.data.time + self.command_latency, a))
        else:
            self.magnet_targets = a

    def set_head_target(self, xz):
        """Where the arm should carry the head, (X, Z) in m; reached at `max_head_speed`."""
        self.head_target = np.asarray(xz, float).copy()

    def _place_head(self):
        for i, b in enumerate(self._head_bodies):
            self.model.body_pos[b] = MAGNET_POSITIONS[i] + [self.head[0], 0.0, self.head[1]]

    def to_head(self, p):
        """Bench point -> the head's own frame, in which the field map is stored."""
        return np.asarray(p, float) - [self.head[0], 0.0, self.head[1]]

    def set_insertion_rate(self, rate):
        """Feeder speed in m/s (positive pushes the tether in)."""
        vmax = self.cfg['feeder']['max_speed']
        self.insertion_rate = float(np.clip(rate, -vmax, vmax))

    # ------------------------------------------------------------------ stepping
    def step(self, duration=None):
        """Advance by `duration` seconds (default one physics step)."""
        dt = self.model.opt.timestep
        n = 1 if duration is None else max(1, int(round(duration / dt)))
        for _ in range(n):
            while self._pending and self._pending[0][0] <= self.data.time:
                self.magnet_targets = self._pending.popleft()[1]
            if self.motors:
                self.magnet_angles = self.motors.turn(self.magnet_targets, self.magnet_angles, dt)
            else:
                err = (self.magnet_targets - self.magnet_angles + math.pi) % (2 * math.pi) - math.pi
                self.magnet_angles += np.clip(err, -self.max_mag_speed * dt, self.max_mag_speed * dt)
            move = self.head_target - self.head
            dist = np.linalg.norm(move)
            if dist > 1e-9:
                self.head = self.head + move * min(1.0, self.max_head_speed * dt / dist)
                self._place_head()
            fd = self.cfg['feeder']
            self.insertion_target = float(np.clip(self.insertion_target + self.insertion_rate * dt,
                                                  0.0, fd['max_insertion']))
            self.data.ctrl[0] = self.insertion_target
            self._write_magnets()
            self._apply_magnetic_wrench()
            if self.fluid is not None:
                self.fluid.apply()
            mujoco.mj_step(self.model, self.data)

    @property
    def time(self):
        return self.data.time

    @property
    def insertion(self):
        return float(self.data.qpos[self.insert_qpos])

    def _write_magnets(self):
        for adr, a in zip(self.mag_qpos, self.magnet_angles):
            self.data.qpos[adr] = a

    def _tip_kinematics(self):
        p = self.data.site_xpos[self.site_id].copy()
        axis = self.data.xmat[self.tip_id].reshape(3, 3)[:, 0].copy()
        return p, axis

    def _apply_magnetic_wrench(self):
        p, axis = self._tip_kinematics()
        b, g = self.grid.field_and_gradient(self.magnet_angles, self.to_head(p))
        m = self.moment * axis
        torque = cross(m, b)
        force = g.T @ m                      # F_j = sum_i m_i dB_i/dx_j
        # xfrc_applied acts at the body CoM; move the force from the magnet centre there.
        com = self.data.xipos[self.tip_id]
        torque_com = torque + cross(p - com, force)
        self.data.xfrc_applied[self.tip_id, :3] = force
        self.data.xfrc_applied[self.tip_id, 3:] = torque_com
        self._last = (p, axis, b, torque, force)

    def tip_state(self):
        p, axis, b, torque, force = self._last
        angle = math.atan2(axis[0], axis[2])
        return TipState(p, axis, angle, b, torque, force)

    def field_at(self, angles, p):
        return self.grid.field_and_gradient(np.asarray(angles, float), self.to_head(p))[0]

    # ------------------------------------------------------------------ rendering
    def render(self, camera='tracker', width=None, height=None):
        cam = self.cfg['camera']
        w = width or cam['width']
        h = height or cam['height']
        key = (w, h)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, h, w)
        r = self._renderers[key]
        r.update_scene(self.data, camera=camera)
        return r.render()

    def camera_calibration(self):
        """Tracker-style calibration of the 'tracker' camera (pixel <-> T frame X/Z)."""
        cam = self.cfg['camera']
        centre = np.asarray(cam['centre'], float)
        return {
            'px_per_mm': cam['px_per_mm'],
            # Image centre looks at camera.centre; rows grow with +X, columns with -Z.
            'origin_u': cam['width'] / 2 + centre[2] * 1000 * cam['px_per_mm'],
            'origin_v': cam['height'] / 2 - centre[0] * 1000 * cam['px_per_mm'],
            'flip_x': False,
            'flip_z': True,
        }

    def close(self):
        for r in self._renderers.values():
            r.close()
        self._renderers.clear()
