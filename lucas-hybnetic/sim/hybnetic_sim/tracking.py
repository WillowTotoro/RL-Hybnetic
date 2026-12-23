"""What a tracker outside the body (ultrasound) tells the robot about its tip, instead of the truth.

Published for an outside view of a capsule: 1.8 mm and 3.5 deg mean error in a pig stomach with
ultrasound (Univ. of Toronto Microrobotics, 2022), about 2 mm and 3 deg with magnetic sensing
(PMC6677276). The split into a slow and a quick part, the rate and the delay are guesses.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import replace

import numpy as np


def tracking_error(mm_deg):
    """(mm, deg) from the command line to (m, rad)."""
    return mm_deg and (mm_deg[0] / 1e3, math.radians(mm_deg[1]))


def rotation(v):
    """Rotation matrix for a turn of |v| rad about v."""
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return np.eye(3)
    x, y, z = v / a
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k


class Tracker:
    """Measures the tip `hz` times a second and hands it over `delay` s late, smoothed.

    position, direction: size of the error (root mean square of its length, m; of its angle, rad).
    Half of its variance wanders over `drift` seconds, like a wrong calibration or a shifted probe
    would; the other half is new in every measurement."""

    def __init__(self, sim, position=0.0018, direction=math.radians(3.5), hz=20.0, delay=0.05, drift=5.0,
                 smooth=0.1, seed=0):
        self.sim, self.size = sim, np.repeat([position, direction], 3) / math.sqrt(3)
        self.every, self.delay, self.drift, self.smooth = 1.0 / hz, delay, drift, smooth
        self.rng = np.random.default_rng([seed, 9])
        self.slow = self.size * math.sqrt(0.5) * self.rng.normal(size=6)
        self.next, self.last = -math.inf, None            # time of the next and the last measurement
        self.waiting = deque()                            # measured, not yet handed over
        self.position, self.wrong, self.turn = None, None, np.eye(3)     # what the robot knows now

    def _measure(self, t):
        st = self.sim.tip_state()
        gap = self.every if self.last is None else t - self.last
        keep = math.exp(-gap / self.drift)
        quick = math.sqrt(0.5) * self.size
        self.slow = keep * self.slow + math.sqrt(1 - keep * keep) * quick * self.rng.normal(size=6)
        error = self.slow + quick * self.rng.normal(size=6)
        self.waiting.append((t + self.delay, gap, st.position + error[:3], error[3:]))
        self.last, self.next = t, t + self.every - 1e-6

    def _update(self):
        t = self.sim.time
        if t >= self.next:
            self._measure(t)
        while self.waiting and (self.waiting[0][0] <= t or self.position is None):
            _, gap, p, turn = self.waiting.popleft()
            k = 1.0 if self.position is None else 1.0 - math.exp(-gap / self.smooth)
            self.position = p if self.position is None else self.position + k * (p - self.position)
            self.wrong = turn if k == 1.0 else self.wrong + k * (turn - self.wrong)
            self.turn = rotation(self.wrong)

    def tip(self):
        """The tip as the robot believes it is."""
        self._update()
        st = self.sim.tip_state()
        return replace(st, position=self.position.copy(), axis=self.turn @ st.axis)

    def camera(self, rot, pos):
        """The camera's axes and position as the robot believes they are."""
        self._update()
        return self.turn @ rot, self.position + self.turn @ (pos - self.sim.tip_state().position)
