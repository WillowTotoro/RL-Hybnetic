"""Viscous drag, piston effect, background flow and buoyancy for a tether in a fluid-filled tube.

The tube is far narrower than the tether is long, so free-stream drag formulas don't apply.
Every body is treated as a cylinder of radius a moving inside a bore of radius R:

* Axial shear (Couette flow in the annular gap, no net pressure gradient):
      c_shear = 2 pi mu L / ln(R / a)                                         [N s/m]
* Piston effect: if the fluid ahead cannot get out of the way (closed or stiff outlet),
  the displaced volume pi a^2 v has to flow back through the gap of width h = R - a.
  Narrow-gap Poiseuille flow through an annulus of mean radius R_m gives
      dP = 6 mu L Q / (pi R_m h^3),   F = dP pi a^2,   Q = pi a^2 v
      c_piston = 6 mu L pi a^4 / (R_m h^3)
  This is large for a magnet that nearly fills the bore (gap 0.5 mm), and is scaled by a
  `piston` fraction in [0, 1]: 0 = open outlets ahead (fluid column moves freely),
  1 = fully blocked ahead.
* Lateral and tumbling motion: `lateral_factor` x c_shear across the axis, and a tumbling
  damping c_lat L^2 / 12. Rough (slender-body ratio); contact with the wall dominates anyway.
* Form drag across the cable, 1/2 rho Cd D L v^2, with Cd = `drag_coefficient` (0 = off, as in the
  narrow phantoms, where the wall is always within a millimetre). In a wide water-filled bore it
  is what stops a thin cable from whipping when the tip jumps free.
* Background flow: the fluid moves along the body axis at u(t) = u_mean (1 + A sin 2 pi f t);
  drag acts on the velocity relative to it. Positive u flows the same way as insertion.
* Buoyancy on every body: rho_fluid V g upward.

The tether segments still outside the phantom entry get no drag.

Order of magnitude with the defaults (3 mm magnet, 5 mm bore, mu = 4 mPa s, 10 mm/s):
shear ~0.004 mN, full piston ~0.03 mN; with the 4 mm magnet (0.5 mm gap) full piston is
~0.2 mN. The magnetic pull is 1-10 mN, so drag mostly matters at high viscosity, with a
near-occlusive magnet, or against background flow. Wall friction still dominates.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import mujoco
import numpy as np

from .scene import TETHER_PREFIX, TIP_BODY

BLOOD_VISCOSITY = 4.0e-3     # Pa s: whole blood at 37 C, high shear (3.5-4.5); rises at low shear
BLOOD_DENSITY = 1060.0       # kg/m^3


@dataclass
class FluidParams:
    viscosity: float = BLOOD_VISCOSITY   # Pa s
    density: float = BLOOD_DENSITY       # kg/m^3
    piston: float = 0.5                  # 0 open ahead .. 1 fully blocked ahead
    flow_mean: float = 0.0               # m/s along the tube, + = same way as insertion
    pulsatility: float = 0.0             # relative amplitude of the pulsatile part
    pulse_hz: float = 1.2                # heart rate, Hz
    lateral_factor: float = 2.0
    drag_coefficient: float = 0.0        # across the cable; about 1.2 for a cylinder in open water


@dataclass
class FluidRandomisation:
    """Domain randomisation around normal blood. Viscosity is log-uniform in
    [nominal / spread, nominal * spread]: with the defaults 1.3-12 mPa s, which spans water,
    glycerol blood-mimicking fluids, whole blood at high shear and blood at low shear."""

    viscosity_nominal: float = BLOOD_VISCOSITY
    viscosity_spread: float = 3.0
    density_range: tuple = (1000.0, 1100.0)
    piston_range: tuple = (0.0, 1.0)
    flow_range: tuple = (-0.01, 0.02)     # m/s, phantom pump; real arteries are 0.1-0.5 m/s
    pulsatility_range: tuple = (0.0, 0.5)
    pulse_hz_range: tuple = (0.8, 1.6)

    def sample(self, rng) -> FluidParams:
        lo = math.log(self.viscosity_nominal / self.viscosity_spread)
        hi = math.log(self.viscosity_nominal * self.viscosity_spread)
        return FluidParams(
            viscosity=float(math.exp(rng.uniform(lo, hi))),
            density=float(rng.uniform(*self.density_range)),
            piston=float(rng.uniform(*self.piston_range)),
            flow_mean=float(rng.uniform(*self.flow_range)),
            pulsatility=float(rng.uniform(*self.pulsatility_range)),
            pulse_hz=float(rng.uniform(*self.pulse_hz_range)))


def annulus_coefficients(mu, a, length, r_bore, piston):
    """(axial, lateral-per-factor) drag coefficients of a cylinder in a bore, N s/m."""
    a = min(a, 0.98 * r_bore)
    shear = 2 * math.pi * mu * length / math.log(r_bore / a)
    h = r_bore - a
    r_m = 0.5 * (r_bore + a)
    pist = 6 * mu * length * math.pi * a ** 4 / (r_m * h ** 3)
    return shear + piston * pist, shear


def cross(a, b):
    """np.cross for (..., 3) arrays without its axis handling, which cost a fifth of the run time."""
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    out = np.empty(np.broadcast_shapes(a.shape, b.shape))
    out[..., 0], out[..., 1], out[..., 2] = a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0
    return out


class FluidDrag:
    """Adds fluid forces to `data.xfrc_applied` every physics step (after the magnetic wrench)."""

    def __init__(self, sim, params: FluidParams | None = None):
        self.sim = sim
        m = sim.model
        cfg = sim.cfg
        self.r_bore = cfg['phantom']['inner_radius']
        tether, tip = cfg['tether'], cfg['tip']
        self.n = tether['segments']
        self.seg_len = tether['length'] / self.n
        self.r_teth = tether['radius']
        self.ids = np.array([m.body(f'{TETHER_PREFIX}B{i}').id for i in range(self.n - 1)]
                            + [m.body(TIP_BODY).id])
        self.root = m.body_rootid[self.ids]
        self.tip_id = sim.tip_id
        self.site_id = sim.site_id
        self.mag_r, self.mag_l = tip['magnet_radius'], tip['magnet_length']
        self.v_mag = math.pi * self.mag_r ** 2 * self.mag_l
        if tip.get('shell_radius', 0.0) > 0:          # drag and buoyancy of the capsule around it
            self.mag_r, self.mag_l = tip['shell_radius'], tip['shell_length']
            self.v_mag = math.pi * self.mag_r ** 2 * (self.mag_l - 2 / 3 * self.mag_r)
        self.v_seg = math.pi * self.r_teth ** 2 * self.seg_len
        self.g = np.asarray(cfg['sim']['gravity'], float)
        self.entry, self.entry_axis = sim.info['phantom'].entry()
        self.set_params(params or FluidParams())

    def set_params(self, p: FluidParams):
        self.p = p
        mu = p.viscosity
        # Thin tether: piston is negligible (a / R ~ 0.1); the magnet carries the piston term.
        self.c_seg_ax, self.c_seg_sh = annulus_coefficients(mu, self.r_teth, self.seg_len, self.r_bore, 0.0)
        self.c_mag_ax, self.c_mag_sh = annulus_coefficients(mu, self.mag_r, self.mag_l, self.r_bore, p.piston)

    def flow_speed(self, t):
        p = self.p
        return p.flow_mean * (1.0 + p.pulsatility * math.sin(2 * math.pi * p.pulse_hz * t))

    def apply(self):
        d = self.sim.data
        p = self.p
        ids = self.ids
        u = self.flow_speed(d.time)
        com = d.xipos[ids]
        w = d.cvel[ids, :3]
        v0 = d.cvel[ids, 3:]
        vel = v0 + cross(w, com - d.subtree_com[self.root])
        axis = d.xmat[ids].reshape(-1, 3, 3)[:, :, 0]
        inside = (com - self.entry) @ self.entry_axis > 0.0

        # Tether segments (the tip body's own capsule included).
        v_rel = vel - u * axis
        v_ax = np.einsum('ij,ij->i', v_rel, axis)
        v_lat = v_rel - v_ax[:, None] * axis
        f = -(self.c_seg_ax * v_ax[:, None] * axis + p.lateral_factor * self.c_seg_sh * v_lat)
        if p.drag_coefficient > 0.0:
            k = 0.5 * p.density * p.drag_coefficient * 2 * self.r_teth * self.seg_len
            c = k * np.linalg.norm(v_lat, axis=1)
            # Explicit force: never take out more than half of a segment's velocity in one step.
            m = self.sim.model
            c = np.minimum(c, 0.5 * m.body_mass[ids] / m.opt.timestep)
            f -= c[:, None] * v_lat
        f += -p.density * self.v_seg * self.g       # buoyancy
        f[~inside] = 0.0                             # still outside the phantom: in air
        xf = d.xfrc_applied
        xf[ids[:-1], :3] = f[:-1]
        xf[ids[:-1], 3:] = 0.0

        # Magnet: drag at the magnet centre, moved to the tip body's CoM.
        ps = d.site_xpos[self.site_id]
        k = len(ids) - 1
        vm = vel[k] + cross(w[k], ps - com[k]) - u * axis[k]
        a = axis[k]
        vma = vm @ a
        fm = -(self.c_mag_ax * vma * a + p.lateral_factor * self.c_mag_sh * (vm - vma * a))
        fm += -p.density * self.v_mag * self.g
        if not inside[k]:
            fm[:] = 0.0
        wl = w[k] - (w[k] @ a) * a
        tq = -p.lateral_factor * self.c_mag_sh * self.mag_l ** 2 / 12.0 * wl
        f_tip = f[k] + fm
        xf[self.tip_id, :3] += f_tip
        xf[self.tip_id, 3:] += tq + cross(ps - com[k], fm)
        self.last = {'magnet_drag': fm, 'tether_drag': f[:-1][inside[:-1]].sum(0), 'flow': u}

    def describe(self):
        d = asdict(self.p)
        d.update(c_magnet_axial=self.c_mag_ax, c_segment_axial=self.c_seg_ax)
        return d
