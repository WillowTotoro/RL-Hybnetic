"""Render what a small forward-looking camera on the tip magnet would see.

The scene is drawn for the top-down tracker by default: translucent tube, headlight, table
behind. For the tip view the renderer temporarily switches to an endoluminal look:

* the global headlight and key light go off, and only the tip LED (a spotlight on the
  camera) lights the scene, so brightness falls off with distance like a real endoscope;
* tube wall tiles take a tissue colour (`wall_rgba`), with alpha < 1 for translucent silicone;
* the medium is modelled with MuJoCo fog: linear from `fog_start` to `fog_end` metres in
  `fog_rgb`. Clear saline = long range, blood-tinted or turbid fluid = short range.
  Real whole blood is opaque within ~1 mm; this assumes a saline flush or a clear phantom.

All of these are plain attributes, so a domain-randomisation step can change them per episode.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np


@dataclass
class TipView:
    wall_rgba: tuple = (0.80, 0.45, 0.42, 1.0)      # vessel-wall pink
    fog_rgb: tuple = (0.25, 0.05, 0.04)
    fog_start: float = 0.005                        # m
    fog_end: float = 0.06                           # m
    led_intensity: float = 1.0
    led_rgb: tuple = (1.0, 1.0, 1.0)                # LED colour (see led_colour(kelvin))
    ambient: float = 0.04                           # weak fill so far walls are not pure black
    noise_std: float = 3.0                          # sensor noise, grey levels (0-255)
    gamma: float = 1.0                              # > 1 lifts the dark far end, as a real camera does
    extra: dict = field(default_factory=dict)


def led_colour(kelvin):
    """Approximate RGB (max 1) of a white LED at colour temperature `kelvin` (Tanner Helland fit)."""
    t = kelvin / 100.0
    r = 1.0 if t <= 66 else min(1.0, 1.2929 * (t - 60) ** -0.1332)
    g = (0.3901 * np.log(t) - 0.6318) if t <= 66 else 1.1299 * (t - 60) ** -0.0755
    b = 1.0 if t >= 66 else (0.0 if t <= 19 else 0.5432 * np.log(t - 10) - 1.1963)
    return tuple(float(np.clip(c, 0.0, 1.0)) for c in (r, g, b))


class TipCamera:
    def __init__(self, sim, width=96, height=96, view: TipView | None = None, fast=False,
                 fog=False):
        self.sim = sim
        m = sim.model
        self.cam_id = m.camera('tip').id
        self.led = m.light('tip_led').id
        self.width, self.height = width, height
        self.fast = fast                 # coarser round shapes, no antialiasing: about 3x faster
        # MuJoCo copies the fog settings when a renderer is made and ignores later changes, so
        # without `fog=True` the medium in `view` has no effect and the picture is always clear.
        self.fog, self._fog_now = fog, None
        self.renderer = self._small_renderer()
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = True
        self.wall = np.array([m.geom_contype[i] == 1 and m.geom_conaffinity[i] == 0 and
                              m.geom_bodyid[i] == 0 for i in range(m.ngeom)])
        hide = []
        for name in ('backdrop', 'plate'):
            try:
                hide.append(m.geom(name).id)
            except KeyError:
                pass
        self.hide = np.array(hide, int)
        self.view = view or TipView()
        self._seg = None
        # Draw only geoms within this distance (m) and not behind the camera; None = all of them.
        # In the colon, with thousands of geoms and a short line of sight, this is several times faster.
        self.reach = None

    def _update(self, renderer):
        m, d = self.sim.model, self.sim.data
        if self.reach is None:
            renderer.update_scene(d, camera=self.cam_id)
            return
        rel = d.geom_xpos - d.cam_xpos[self.cam_id]
        ahead = -rel @ d.cam_xmat[self.cam_id].reshape(3, 3)[:, 2]
        size = m.geom_rbound
        group = m.geom_group.copy()
        m.geom_group[(np.linalg.norm(rel, axis=1) > self.reach + size) | (ahead < -size)] = 5   # not drawn
        try:
            renderer.update_scene(d, camera=self.cam_id)
        finally:
            m.geom_group[:] = group

    def _small_renderer(self):
        """Renderer whose buffer is only as big as the image: a full-size one is far slower."""
        g, q = self.sim.model.vis.global_, self.sim.model.vis.quality
        saved = g.offwidth, g.offheight, q.numslices, q.numstacks, q.offsamples
        g.offwidth, g.offheight = self.width, self.height
        if self.fast:
            q.numslices, q.numstacks, q.offsamples = 14, 8, 0
        try:
            return mujoco.Renderer(self.sim.model, self.height, self.width)
        finally:
            g.offwidth, g.offheight, q.numslices, q.numstacks, q.offsamples = saved

    def render(self, rng=None):
        m, d = self.sim.model, self.sim.data
        v = self.view
        ext = m.stat.extent
        saved = (m.geom_rgba.copy(), m.light_active.copy(), m.vis.headlight.active,
                 m.vis.map.fogstart, m.vis.map.fogend, m.vis.rgba.fog.copy(),
                 m.light_diffuse[self.led].copy(), m.vis.headlight.ambient.copy(),
                 m.vis.headlight.diffuse.copy())
        try:
            m.geom_rgba[self.wall] = v.wall_rgba
            if len(self.hide):
                m.geom_rgba[self.hide, 3] = 0.0
            m.light_active[:] = 0
            m.light_active[self.led] = 1
            m.light_diffuse[self.led] = v.led_intensity * np.asarray(v.led_rgb)
            # The headlight stays on only as a weak ambient fill.
            m.vis.headlight.active = 1
            m.vis.headlight.ambient[:] = v.ambient
            m.vis.headlight.diffuse[:] = 0.0
            m.vis.map.fogstart = v.fog_start / ext
            m.vis.map.fogend = v.fog_end / ext
            m.vis.rgba.fog[:] = (*v.fog_rgb, 1.0)
            medium = (v.fog_start, v.fog_end, *v.fog_rgb)
            if self.fog and medium != self._fog_now:        # a new renderer takes the new medium
                self.renderer.close()
                self.renderer = self._small_renderer()
                self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = True
                self._fog_now = medium
            self._update(self.renderer)
            img = self.renderer.render()
        finally:
            (m.geom_rgba[:], m.light_active[:], m.vis.headlight.active, m.vis.map.fogstart,
             m.vis.map.fogend, m.vis.rgba.fog[:], m.light_diffuse[self.led],
             m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:]) = saved
        if v.gamma != 1.0:
            img = (255.0 * (np.arange(256) / 255.0) ** (1.0 / v.gamma)).round().astype(np.uint8)[img]
        if v.noise_std > 0 and rng is not None:
            img = np.clip(img.astype(np.int16) + rng.normal(0, v.noise_std, img.shape).astype(np.int16),
                          0, 255).astype(np.uint8)
        return img

    def segmentation(self):
        """(H, W) geom id seen at each pixel from the tip camera, -1 for nothing. Ignores fog and light."""
        if self._seg is None:
            self._seg = self._small_renderer()
            self._seg.enable_segmentation_rendering()
        m = self.sim.model
        saved = m.geom_rgba[self.hide, 3].copy() if len(self.hide) else None
        if len(self.hide):
            m.geom_rgba[self.hide, 3] = 0.0
        try:
            self._update(self._seg)
            seg = self._seg.render()
        finally:
            if saved is not None:
                m.geom_rgba[self.hide, 3] = saved
        ids = seg[..., 0].astype(np.int32)
        ids[seg[..., 1] != int(mujoco.mjtObj.mjOBJ_GEOM)] = -1
        return ids

    def roll(self):
        """Camera roll, rad: angle from 'world up projected on the image plane' to the image's up axis."""
        d = self.sim.data
        r = d.cam_xmat[self.cam_id].reshape(3, 3)       # columns: image right, image up, -view
        view = -r[:, 2]
        g = np.asarray(self.sim.cfg['sim']['gravity'], float)
        up = -g / max(np.linalg.norm(g), 1e-9)
        up_p = up - (up @ view) * view
        if np.linalg.norm(up_p) < 1e-6:
            return 0.0
        up_p /= np.linalg.norm(up_p)
        return float(np.arctan2(up_p @ r[:, 0], up_p @ r[:, 1]))

    def close(self):
        self.renderer.close()
        if self._seg is not None:
            self._seg.close()
