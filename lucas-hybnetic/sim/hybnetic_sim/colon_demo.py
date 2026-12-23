"""Drive a tethered capsule tip through the colon phantom and report whether it gets through.

    MUJOCO_GL=egl python -m hybnetic_sim.colon_demo --out colon.mp4
    python -m hybnetic_sim.colon_demo --shell 10 20 --magnet 6 10 --cable 1.0 --head fixed
    python -m hybnetic_sim.colon_demo --pieces 2 --head follow

Sizes are in mm (diameter, length). The magnet's moment is Br V / mu0 with Br = 1.45 T (N52).
`--head fixed` keeps the four magnets where they are, centred on the first piece; `--head follow`
lets the arm carry the head along with the tip. The controller sees the true tip position.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

from .controller import allocate
from .demo import apply_overrides
from .sim import YTubeSim, load_config

BR_N52 = 1.45                      # T, nominal
MU0 = 4e-7 * math.pi
UP = np.array([0.0, 1.0, 0.0])


def tip_config(shell=(10.0, 20.0), magnet=(6.0, 10.0), cable=1.0, friction=0.2, pieces=1,
               half1_up=False, cable_modulus=2e8, cable_density=2500.0, moment_scale=1.0,
               shell_density=1200.0, camera_mass=0.0003, wet=True):
    """Config for one tip design. `shell=None` runs the magnet bare."""
    cfg = apply_overrides(load_config(), 'colon')
    r, h = magnet[0] / 2000.0, magnet[1] / 1000.0
    cfg['tip'].update(magnet_radius=r, magnet_length=h, shell_density=shell_density,
                      camera_mass=camera_mass,
                      dipole_moment=moment_scale * BR_N52 / MU0 * math.pi * r * r * h,
                      shell_radius=shell[0] / 2000.0 if shell else 0.0,
                      shell_length=shell[1] / 1000.0 if shell else 0.0)
    length = 0.30 * pieces + 0.06
    cfg['tether'].update(radius=cable / 2000.0, friction=friction, youngs_modulus=cable_modulus,
                         density=cable_density, length=length, segments=int(round(length / 0.01)))
    cfg['feeder']['max_insertion'] = length
    cfg['phantom'].update(friction=friction, pieces=pieces, half1_up=half1_up)
    cfg['fluid']['enabled'] = wet
    return cfg


class ColonSteering:
    """Follow the tube: nose along it and pitched up to ride over the folds, pull along it.

    When the tip stops advancing it does what an operator would: ease back a few millimetres, then
    go again with the nose aimed differently (RETRIES, cycled until it frees)."""

    RETRIES = ((-10.0, 0.0), (30.0, 0.0), (0.0, 20.0), (0.0, -20.0), (20.0, 15.0), (20.0, -15.0))
    BACK_S, TRY_S = 0.5, 1.2

    def __init__(self, sim, head='fixed', field=0.012, gradient=0.15, max_pull=0.05, speed=0.010,
                 pitch_deg=15.0, lookahead=0.010):
        self.sim, self.head = sim, head
        self.phantom = sim.info['phantom']
        # A strong magnet does not need the whole gradient; more pull only makes it lurch.
        self.field, self.speed = field, speed
        self.gradient = min(gradient, max_pull / sim.moment)
        self.pitch, self.lookahead = math.radians(pitch_deg), lookahead
        self.history = []
        self.retrying = False
        self.level = 0.0
        self.stuck_at, self.stuck_s = None, 0.0

    def _pose(self):
        p = self.sim.known_tip().position
        s, _ = self.phantom.project('colon', np.array([p[0], 0.0, p[2]]))
        _, d = self.phantom.point_at('colon', s + self.lookahead)
        return p, s, d

    def head_for(self, p, d):
        """Head position that puts the tip where the four magnets pull hardest along +Z tubes."""
        side = float(np.clip(math.atan2(d[0], d[2]) / math.radians(15.0), -1.0, 1.0))
        return np.array([p[0] - 0.040 * side, p[2] + 0.060])

    def reset(self):
        p, _, d = self._pose()
        if self.head == 'follow':
            self.sim.set_head_target(self.head_for(p, d))
        self.sim.reset()
        a = allocate(self.sim.grid, self.sim.to_head(p), d, self.sim.magnet_angles, self.sim.moment,
                     field=self.field, pull=0.02 * self.sim.moment, restarts=24)
        self.sim.reset(magnet_angles=a)
        self.history, self.level, self.stuck_at = [], 0.0, None

    def act(self):
        sim, t = self.sim, self.sim.time
        p, s, d = self._pose()
        self.history.append((t, s))
        self.history = [h for h in self.history if h[0] >= t - 1.0]
        v = (s - self.history[0][1]) / max(t - self.history[0][0], 0.04)
        if self.head == 'follow':
            sim.set_head_target(self.head_for(p, d))
        pitch, yaw, backing = self.pitch, 0.0, False
        if self.stuck_at is None and t > 1.0 and v < 0.002:
            self.stuck_at, self.stuck_s = t, s
        if self.stuck_at is not None:
            k, phase = divmod(t - self.stuck_at, self.BACK_S + self.TRY_S)
            backing = phase < self.BACK_S
            pitch, yaw = np.radians(self.RETRIES[int(k) % len(self.RETRIES)])
            if s > self.stuck_s + 0.006:
                self.stuck_at = None
        self.retrying = self.stuck_at is not None
        # PI speed control on the pull: build up while stuck, brake as soon as the tip jumps free.
        old = next(h for h in self.history if h[0] >= t - 0.12)
        fast = (s - old[1]) / max(t - old[0], 0.04)
        err = float(np.clip((self.speed - fast) / self.speed, -4.0, 1.0))
        self.level = float(np.clip(self.level + 0.05 * err * self.gradient / 0.5, 0.0, self.gradient))
        pull = float(np.clip(self.level + 0.2 * err * self.gradient, -0.5 * self.gradient, self.gradient))
        if self.retrying:
            pull = -0.4 * self.gradient if backing else self.gradient
        side = np.cross(UP, d)
        h = math.cos(yaw) * d + math.sin(yaw) * side
        h = math.cos(pitch) * h + math.sin(pitch) * UP
        a = allocate(sim.grid, sim.to_head(p), h, sim.magnet_angles, sim.moment, field=self.field,
                     pull=pull * sim.moment + 1e-9, force_dir=d, restarts=3)
        sim.set_magnet_targets(a)
        return s


def cable_escape(sim):
    """How far (m) any cable joint or the tip inside the phantom has sunk past the bore wall."""
    ph = sim.info['phantom']
    line, arc = ph.route_line('colon')
    n = sim.cfg['tether']['segments']
    ids = [sim.model.body(f'TB{i}').id for i in range(n - 1)] + [sim.tip_id]
    worst = 0.0
    for p in sim.data.xpos[ids]:
        s, off = ph.project('colon', p)
        if 0.002 < s < arc[-1] - 0.002:
            worst = max(worst, off - ph.r_in)
    return worst


def run(cfg, head='fixed', seconds=60.0, control_hz=20.0, on_frame=None, grid=None, **gains):
    """One pass from the entry to the far end. Returns a dict of results (lengths mm, forces mN)."""
    sim = YTubeSim(cfg, grid=grid)
    steer = ColonSteering(sim, head=head, **gains)
    steer.reset()
    total = steer.phantom.route_line('colon')[1][-1]
    # Arrived once the middle of the tip is 20 mm from the end (the slanted cut opens one side of
    # the wall 13 mm before it), or its nose is out for a longer tip.
    tip = cfg['tip']
    goal = total - max(0.020, 0.5 * (tip['shell_length'] or tip['magnet_length']) + 0.002)
    m, g = sim.model, 9.81
    log, retried, best, best_t = [], 0, 0.0, 0.0
    t0 = time.time()
    s, escaped = 0.0, 0.0
    while sim.time < seconds:
        s = steer.act()
        if on_frame is not None:
            on_frame(sim, steer, s, total)
        sim.step(1.0 / control_hz)
        if any(w.number for w in sim.data.warning):
            raise RuntimeError('physics became unstable; lower sim.timestep')
        st = sim.tip_state()
        _, d = steer.phantom.point_at('colon', s)
        escaped = max(escaped, cable_escape(sim))
        log.append((sim.time, s, st.force @ d, st.position[1]))
        retried += steer.retrying
        if s > best + 0.002:
            best, best_t = s, sim.time
        if s >= goal or sim.time - best_t > 12.0:
            break
    log = np.array(log)
    vol = 0.0
    if tip['shell_length']:
        r, h = tip['shell_radius'], tip['shell_length']
        vol = math.pi * r * r * (h - 2 * r / 3)
    else:
        vol = math.pi * tip['magnet_radius'] ** 2 * tip['magnet_length']
    seg = cfg['tether']['length'] / cfg['tether']['segments']
    mass = m.body_mass[sim.tip_id] - math.pi * cfg['tether']['radius'] ** 2 * seg * cfg['tether']['density']
    rho = cfg['fluid']['density'] if cfg['fluid']['enabled'] else 0.0
    out = dict(passed=bool(s >= goal), reached_mm=round(1e3 * float(log[:, 1].max()), 1),
               tube_mm=round(1e3 * total, 1), time_s=round(float(sim.time), 1),
               retry_frac=round(retried / len(log), 2),
               moment=round(sim.moment, 3), tip_mass_g=round(1e3 * mass, 2),
               weight_in_fluid_mN=round(1e3 * g * (mass - rho * vol), 1),
               pull_median_mN=round(1e3 * float(np.median(log[:, 2])), 1),
               cable_escape_mm=round(1e3 * escaped, 2),
               wall_s=round(time.time() - t0, 1))
    sim.close()
    return out, log


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--shell', type=float, nargs=2, default=(10.0, 20.0), metavar=('D', 'L'))
    ap.add_argument('--bare', action='store_true', help='magnet only, no shell')
    ap.add_argument('--magnet', type=float, nargs=2, default=(6.0, 10.0), metavar=('D', 'L'))
    ap.add_argument('--cable', type=float, default=1.0, help='cable diameter, mm')
    ap.add_argument('--cable-modulus', type=float, default=2e8, help='effective bending modulus, Pa')
    ap.add_argument('--friction', type=float, default=0.2)
    ap.add_argument('--pieces', type=int, default=1)
    ap.add_argument('--half1-up', action='store_true')
    ap.add_argument('--head', choices=('fixed', 'follow'), default='follow')
    ap.add_argument('--seconds', type=float, default=60.0)
    ap.add_argument('--out', help='write a video here')
    a = ap.parse_args()
    cfg = tip_config(None if a.bare else a.shell, a.magnet, a.cable, a.friction, a.pieces,
                     a.half1_up, a.cable_modulus)
    if a.out:
        from .colon_video import VideoWriter
        cfg['tip_camera']['enabled'] = True
        with VideoWriter(a.out) as rec:
            res, _ = run(cfg, a.head, a.seconds, on_frame=rec)
    else:
        res, _ = run(cfg, a.head, a.seconds)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
