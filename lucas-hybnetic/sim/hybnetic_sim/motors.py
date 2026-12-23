"""The four magnet motors as the Hybnetic computer drives them.

`HoldMotors` repeats the angle mode of hardware_control/can_runtime.py: a PID on the angle error at
100 Hz gives a speed, and the drive ramps to it. The numbers are those of el6_prefs.json (PID) and
el6_canopen_node.py (ramp). They were read from the code and never compared with the real motors.
Not modelled: delay and rounding of the measured angle, and load on the motors.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class MotorPrefs:
    kp: float = 0.005            # rev/s per degree
    ki: float = 0.001
    kd: float = 0.005
    w_max: float = 0.4           # rev/s
    slew: float = 0.5            # rev/s2, how fast the PID may change its speed command
    dead: float = 0.1            # deg
    ramp: float = 0.3            # rev/s2, acceleration of the drive itself
    hz: float = 100.0
    scale: float = 1.0           # all speeds and ramps times this, for motors unlike the settings


class HoldMotors:
    def __init__(self, prefs: MotorPrefs | None = None, n=4):
        self.prefs = prefs or MotorPrefs()
        self.n = n
        self.reset()

    def reset(self):
        self.ei, self.prev_e, self.command = np.zeros(self.n), np.zeros(self.n), np.zeros(self.n)
        self.speed = np.zeros(self.n)                      # rev/s, what the motors do now
        self.clock = 0.0

    def turn(self, targets, angles, dt):
        """New angles (rad) after dt, on the way to the targets by the shorter side."""
        p = self.prefs
        self.clock -= dt
        if self.clock <= 1e-9:
            self.clock += 1.0 / p.hz
            err = np.degrees((np.asarray(targets) - angles + math.pi) % (2 * math.pi) - math.pi)
            self._pid(err, 1.0 / p.hz)
        self.speed += np.clip(p.scale * self.command - self.speed, -p.scale * p.ramp * dt, p.scale * p.ramp * dt)
        return angles + 2 * math.pi * self.speed * dt

    def cruise(self, lead):
        """Speed (rad/s) while the target stays `lead` rad ahead, before the integral part builds up."""
        p = self.prefs
        return 2 * math.pi * p.scale * min(p.kp * math.degrees(lead), p.w_max)

    def _pid(self, e, dt):
        p = self.prefs
        rest = np.abs(e) <= p.dead
        self.ei += e * dt
        w = p.kp * e + p.ki * self.ei + p.kd * (e - self.prev_e) / dt
        self.ei -= np.where((np.abs(w) >= p.w_max) & (w * e > 0), e * dt, 0.0)
        w = np.clip(w, self.command - p.slew * dt, self.command + p.slew * dt)
        self.prev_e = np.where(rest, 0.0, e)
        self.ei[rest], w[rest] = 0.0, 0.0
        self.command = np.clip(w, -p.w_max, p.w_max)
