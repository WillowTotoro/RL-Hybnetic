"""Video for colon_demo: the phantom from above, a close-up that follows the tip, and what the tip camera sees."""
from __future__ import annotations

import cv2
import imageio
import mujoco
import numpy as np

from .tip_camera import TipCamera, TipView


class VideoWriter:
    """Pass as `on_frame` to colon_demo.run; needs tip_camera.enabled in the config."""

    W, H, SIDE = 860, 540, 270

    def __init__(self, path, fps=10, every=2):
        self.out = imageio.get_writer(path, fps=fps, macro_block_size=2, quality=7)
        self.ready = False
        self.every, self.n = every, 0         # controller runs at 20 Hz; draw every other step

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.out.close()

    def _setup(self, sim):
        self.top = mujoco.Renderer(sim.model, self.H, self.W)
        self.close = mujoco.Renderer(sim.model, self.SIDE, self.SIDE)
        self.tip = TipCamera(sim, self.SIDE, self.SIDE,
                             TipView(wall_rgba=(0.85, 0.55, 0.50, 1.0), fog_start=0.03, fog_end=0.25,
                                     led_intensity=0.8, noise_std=0.0))
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[2] = 0                 # hide the head, which would block the view
        # The wall boxes overlap several deep, so each one is drawn almost clear.
        m = sim.model
        wall = (m.geom_type == mujoco.mjtGeom.mjGEOM_BOX) & (m.geom_contype == 1)
        fold = (m.geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE) & (m.geom_contype == 1)
        m.geom_rgba[wall, 3] = np.minimum(m.geom_rgba[wall, 3], 0.045)
        m.geom_rgba[fold, 3] = 0.45
        if sim.cfg['tip'].get('shell_radius', 0.0) > 0:
            m.geom('tip_shell').rgba = [0.10, 0.35, 0.80, 1.0]
        sim.model.geom('backdrop').rgba = [0.96, 0.96, 0.95, 1.0]
        z = sim.info['phantom'].route_line('colon')[0][:, 2]
        self.cam = mujoco.MjvCamera()
        x = sim.info['phantom'].route_line('colon')[0][:, 0]
        self.cam.lookat[:] = [0.5 * (x.min() + x.max()), 0.0, 0.5 * (z.min() + z.max())]
        # Far enough for the whole tube, which may be wider than it is long.
        self.cam.distance = 1.22 * 0.75 * max(z.max() - z.min() + 0.03, (x.max() - x.min() + 0.05) * self.W / self.H)
        self.near = mujoco.MjvCamera()
        self.near.distance = 0.085
        self.ready = True

    def _view(self, r, sim, cam):
        # Scene azimuth/elevation assume z up; this scene has y up, so aim the GL cameras by hand.
        r.update_scene(sim.data, camera=cam, scene_option=self.opt)
        look = np.array(cam.lookat)
        back, up = ((np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])) if cam is self.cam
                    else (np.array([-0.45, 0.80, -0.40]), np.array([0.0, 1.0, 0.0])))
        back = back / np.linalg.norm(back)
        up = up - (up @ back) * back
        for c in r.scene.camera:
            c.pos[:] = look + back * cam.distance
            c.forward[:] = -back
            c.up[:] = up / np.linalg.norm(up)
        return r.render().copy()

    def __call__(self, sim, steer, s, total):
        if not self.ready:
            self._setup(sim)
        self.n += 1
        if (self.n - 1) % self.every:
            return
        st = sim.tip_state()
        self.near.lookat[:] = st.position
        top = self._view(self.top, sim, self.cam)
        _, d = steer.phantom.point_at('colon', s)
        text = [f't = {sim.time:4.1f} s    {1e3 * s:3.0f} of {1e3 * total:.0f} mm',
                f'pull along the tube {1e3 * st.force @ d:5.1f} mN    field {1e3 * np.linalg.norm(st.field):4.1f} mT']
        for i, line in enumerate(text):
            cv2.putText(top, line, (14, 28 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 1, cv2.LINE_AA)
        near = self._view(self.close, sim, self.near)
        eye = self.tip.render()
        for img, label in ((near, 'close-up'), (eye, 'tip camera')):
            cv2.putText(img, label, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (30, 30, 30) if label == 'close-up' else (255, 255, 255), 1, cv2.LINE_AA)
        self.out.append_data(np.hstack([top, np.vstack([near, eye])]))
