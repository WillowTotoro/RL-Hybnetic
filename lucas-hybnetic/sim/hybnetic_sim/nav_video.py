"""Video of a camera-driven run: the colon from above with the path the robot remembers, a close-up,
and the tip camera with the opening it found and the way it is steering."""
from __future__ import annotations

import cv2
import numpy as np

from .inspect_video import InspectVideo, _text

MODES = {'follow': ('Following the opening', (40, 130, 70)), 'pull back': ('Lost it: pulling back', (200, 120, 20)),
         'look around': ('Looking around', (150, 80, 170)), 'ask': ('Asking a person', (180, 50, 50))}


class NavVideo(InspectVideo):
    """Call with the scene on every camera frame (10 per simulated second)."""

    def __call__(self, scene, caption=''):
        sim = scene.sim
        if not self.ready:
            self._setup(sim)
        self.n += 1
        if (self.n - 1) % self.every and not caption:
            return
        m = sim.model
        saved = m.geom_rgba.copy()
        m.geom_rgba[:] = self.look
        self.near.lookat[:] = sim.tip_state().position
        try:
            top, near = self._view(self.top, sim, self.cam), self._view(self.close, sim, self.near)
        finally:
            m.geom_rgba[:] = saved
        nav, steer = scene.nav, scene.by_camera
        for _, p in steer.trail:
            cv2.circle(top, self._pixel(p), 2, (200, 120, 20), -1, cv2.LINE_AA)
        p = sim.tip_state().position
        cv2.arrowedLine(top, self._pixel(p), self._pixel(p + 0.022 * steer.heading), (40, 150, 70), 2, cv2.LINE_AA,
                        tipLength=0.3)
        _text(top, f'{sim.time:5.1f} s   {1e3 * steer.s:.0f} mm travelled by its own count', (14, 28))
        cue = scene.cue()
        if cue:
            _text(top, f'Hand: {cue}', (14, 56), 0.6)
        k = self.SIDE / nav.image.shape[0]
        eye = cv2.resize(nav.image, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        o = nav.opening
        if o.confidence >= nav.cfg.see:
            cv2.circle(eye, (int(o.u * self.SIDE), int(o.v * self.SIDE)), 12, (90, 240, 120), 2, cv2.LINE_AA)
        _text(eye, f'tip camera   opening {o.confidence:.0%}', (10, 22), 0.5, (255, 255, 255))
        _text(near, 'close-up', (10, 22))
        body = np.hstack([top, np.vstack([near, eye])])
        name, colour = MODES[nav.mode]
        strip = np.full((56, body.shape[1], 3), 255, np.uint8)
        cv2.rectangle(strip, (0, 0), (300, 56), colour, -1)
        _text(strip, name, (12, 36), 0.65, (255, 255, 255))
        _text(strip, caption or 'The robot does not know the shape of the colon. Orange dots: the path it remembers.',
              (316, 36))
        self.last = np.vstack([body, strip])
        self.out.append_data(self.last)

    def finish(self, why):
        if self.ready:
            self(self.scene, f'Finished: {why}.')
            for _ in range(20):
                self.out.append_data(self.last)
        self.out.close()
