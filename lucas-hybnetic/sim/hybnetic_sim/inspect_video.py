"""Video of an inspection run: the colon from above with the findings on it, a close-up of the
tip, what the tip camera sees with the current detection, and the robot-doctor dialogue below."""
from __future__ import annotations

import cv2
import numpy as np

from .colon_lesions import NAMES, wall_point
from .colon_video import VideoWriter

INK = (30, 30, 30)
PHASES = {'explore': ('Exploring', (70, 110, 160)), 'glance': ('Stopping to look', (30, 130, 140)), 'approach': ('Moving closer', (200, 120, 20)),
          'second look': ('Second look', (150, 80, 170)), 'ask doctor': ('Asking the doctor', (180, 50, 50)),
          'done': ('Report', (40, 130, 70))}
STATUS = {'confirmed': (40, 150, 70), 'rejected': (130, 130, 130), 'dismissed': (180, 180, 180),
          'unanswered': (210, 140, 20)}


def _text(img, text, xy, size=0.55, colour=INK, thick=1):
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, size, colour, thick, cv2.LINE_AA)


def _wrap(text, width):
    lines, line = [], ''
    for word in text.split():
        if len(line) + len(word) + 1 > width:
            lines.append(line)
            line = word
        else:
            line = f'{line} {word}'.strip()
    return lines + [line]


class InspectVideo(VideoWriter):
    """Called by the Inspector on every camera frame (10 per simulated second)."""

    def __init__(self, path, scene, every=2):
        super().__init__(path, fps=10, every=every)          # every=2: plays at twice the real speed
        self.scene = scene
        self.last = None

    def _setup(self, sim):
        model = sim.model
        rgba = model.geom_rgba.copy()
        super()._setup(sim)
        self.look = model.geom_rgba.copy()                   # see-through walls, for the outside views only
        model.geom_rgba[:] = rgba

    def _pixel(self, p):
        """World point -> pixel in the top view (perspective camera looking straight down)."""
        r = p - np.asarray(self.cam.lookat)
        c = self.top.scene.camera[0]
        f = 0.5 * self.H * c.frustum_near / c.frustum_top / (self.cam.distance - r[1])
        # Looking down with +X up in the picture, +Z points right.
        return int(self.W / 2 + f * r[2]), int(self.H / 2 - f * r[0])

    def __call__(self, ins):
        sim = self.scene.sim
        if not self.ready:
            self._setup(sim)
        self.n += 1
        if (self.n - 1) % self.every and ins.phase != 'done':
            return
        m = sim.model
        saved = m.geom_rgba.copy()
        lesion = [g for slot in self.scene.lesions.slots for gs in slot.values() for g in gs]
        self.look[lesion] = saved[lesion]
        m.geom_rgba[:] = self.look
        self.near.lookat[:] = sim.tip_state().position
        try:
            top, near = self._view(self.top, sim, self.cam), self._view(self.close, sim, self.near)
        finally:
            m.geom_rgba[:] = saved
        for i, f in enumerate(ins.findings, 1):
            ph = self.scene.phantom
            c = ph.point_at('colon', f.place.s)[0] if f.place.ring else wall_point(ph, f.place.s, f.place.angle)[0]
            x, y = self._pixel(c)
            cv2.circle(top, (x, y), 15, STATUS[f.status], 2, cv2.LINE_AA)
            _text(top, str(i), (x - 5, y - 21), 0.6, STATUS[f.status], 2)
        _text(top, f'{sim.time:5.1f} s   {1e3 * self.scene.progress():.0f} of {1e3 * self.scene.total:.0f} mm', (14, 28))
        eye = cv2.resize(ins.image, (self.SIDE, self.SIDE), interpolation=cv2.INTER_CUBIC)
        for d in ins.dets:
            if d.kind in ins.kinds:
                x, y = int(d.u * self.SIDE), int(d.v * self.SIDE)
                cv2.circle(eye, (x, y), 24, (90, 240, 120), 2, cv2.LINE_AA)
                _text(eye, f'{d.kind} {d.score:.0%}', (min(max(x - 40, 4), self.SIDE - 130), max(y - 32, 44)), 0.5,
                      (90, 240, 120))
        _text(near, 'close-up', (10, 22))
        _text(eye, 'tip camera', (10, 22), 0.55, (255, 255, 255))
        cue = self.scene.cue()
        if cue and ins.phase != 'done':
            _text(top, f'Hand: {cue}', (14, 56), 0.65, (180, 50, 50) if not cue.startswith('let') else (40, 130, 70), 2)
        body = np.hstack([top, np.vstack([near, eye])])
        name, colour = PHASES[ins.phase]
        strip = np.full((84, body.shape[1], 3), 255, np.uint8)
        cv2.rectangle(strip, (0, 0), (190, 84), colour, -1)
        _text(strip, name, (12, 48), 0.6, (255, 255, 255), 1)
        for i, line in enumerate(_wrap(ins.caption, 92)[:2]):
            _text(strip, line, (206, 36 + 28 * i), 0.55)
        self.last = np.vstack([body, strip])
        self.out.append_data(self.last)

    def finish(self, ins):
        """Hold a last picture with the list of confirmed findings."""
        ok = [f'{NAMES[f.kind]} {f.place.describe()}' for f in ins.findings if f.status == 'confirmed']
        ins.caption = f'{ins.outcome.capitalize()}. Confirmed: ' + ('; '.join(ok) if ok else 'none') + '.'
        self(ins)
        for _ in range(40):
            self.out.append_data(self.last)
