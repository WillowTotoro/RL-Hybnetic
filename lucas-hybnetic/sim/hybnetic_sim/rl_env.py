"""Gymnasium environment: PPO learns a residual on top of the route-steering controller.

The base controller (`RouteSteering`) already turns a target outlet into a heading and
a pull force, and `allocate()` turns those into the 4 magnet angles. The policy does not
replace that chain. Every control step it outputs three small corrections:

    action[0]  heading offset, scaled to +-`max_heading_offset` (rad)
    action[1]  pull scale,    mapped to [pull_scale_min, pull_scale_max] x base pull
    action[2]  field scale,   mapped to [field_scale_min, field_scale_max] x base field

Ablation, `EnvConfig.mode = "force"` ("force-RL"): no base controller. The policy outputs

    action[0:2]  wanted in-plane force on the magnet (x, z), scaled to `force_max` N (unit disk)
    action[2]    field direction relative to that force direction, +-`max_field_offset` rad

and `force_alloc.allocate_force()` (Levenberg-Marquardt on the forward field model)
turns it into the 4 magnet angles. Observation and reward are the same in both modes.

In residual mode, an action of zero gives back the base controller exactly, so training starts from the
hand-written behaviour and only has to learn where to deviate from it (mainly at the
junctions, and slowing the magnet down where it would hit the walls).

Observation (all from the *tracked* tip position, i.e. ground truth plus tracker-like
noise; the bare magnet has no reliable axis so no tip angle is used):

    tip x, z (relative to the entry, /0.1 m)        2
    tip velocity x, z (/ v_safe)                    2
    arc length along the target route (/ route)     1
    signed lateral offset from the route (/ bore)   1
    distance to the next junction on the route      1
    base heading (sin, cos)                         2
    route tangent 6 mm ahead (sin, cos)             2
    side-wall contact force, tanh(F / f_ref)        1
    magnet angles (sin, cos)                        8
    previous action                                 3
    target outlet one-hot                           n_routes

Reward, per control step (weights in `RewardWeights`):

    + w_progress * (metres of new progress along the target route) / 0.01
    - w_speed    * max(0, |v| - v_safe) / v_safe          too fast
    - w_contact  * log(1 + side-wall force / f_ref)       pressing on / wedged against the wall
    - w_time                                              keep moving
    + r_success   once the tip is 5 mm into the target outlet (episode ends)
    - r_wrong     once the tip is 10 mm into a tube not on the route (episode ends)
    - r_stall     if route progress stalls (episode ends)

"Side-wall" contact is the part of the contact force in the plate plane (X-Z). The plate
lies flat, so the magnet always rests on the tube floor under gravity; only the in-plane
part means the magnet is being pushed against or dragged along the side of the bore.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import gymnasium as gym
import mujoco
import numpy as np

from .controller import RouteSteering, allocate
from .force_alloc import allocate_force
from .sim import YTubeSim, load_config


@dataclass
class RewardWeights:
    w_progress: float = 1.0      # per cm of new progress along the target route
    w_speed: float = 1.0         # per v_safe of speed above v_safe
    w_contact: float = 0.05      # per step, times log(1 + F / f_ref): keeps growing for a wedged magnet
    w_time: float = 0.01
    r_success: float = 10.0
    r_wrong: float = 10.0
    r_stall: float = 10.0        # same as a wrong branch, so parking at a junction is not a safe option
    v_safe: float = 0.010        # m/s; tip speeds above this are penalised
    f_ref: float = 0.01          # N; free sliding gives ~0.003 N, a magnet wedged across the bore 0.1-4 N


@dataclass
class EnvConfig:
    mode: str = 'residual'       # 'residual' (PPO corrects RouteSteering) or 'force' (force-RL ablation)
    force_max: float = 0.008     # N, force mode: the field model gives ~6 mN at most near the trunk
    max_field_offset: float = math.radians(90)
    control_hz: float = 10.0
    max_seconds: float = 45.0
    timestep: float = 1e-3       # physics step (config.toml uses 5e-4; 1e-3 behaves the same, 1.5x faster)
    max_heading_offset: float = math.radians(60)
    pull_scale_min: float = 0.0
    pull_scale_max: float = 2.5
    field_scale_min: float = 0.5
    field_scale_max: float = 1.5
    tracker_noise: float = 0.0003  # m, std of the tracked position (blob tracker ~0.5 mm)
    success_depth: float = 0.005   # m into the outlet tube, same as steering.outlet_depth
    wrong_depth: float = 0.010
    stall_seconds: float = 10.0  # end early if route progress has not grown 2 mm in this long
    targets: tuple = ('left', 'middle', 'right')
    # Domain randomisation, uniform +- fraction around the config value.
    randomise_friction: float = 0.3
    randomise_moment: float = 0.15
    # Fluid in the tube (fluid.py): viscosity log-uniform around normal blood, piston effect,
    # background flow. Off by default so earlier runs stay comparable.
    randomise_fluid: bool = False
    fluid_viscosity_range: tuple | None = None    # mPa s, log-uniform; None = fluid.py default 1.3-12
    fluid_density_range: tuple | None = None      # kg/m^3; None = 1000-1100
    # Magnet drives: speed cap and command lag (inverse-solver rate + bus), redrawn per episode.
    randomise_drives: bool = False
    magnet_speed_deg_range: tuple = (60.0, 220.0)
    latency_range: tuple = (0.0, 0.12)             # s
    reward: RewardWeights = field(default_factory=RewardWeights)


class HybneticBranchEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 10}

    def __init__(self, env_cfg: EnvConfig | None = None, sim_cfg=None, render_mode=None,
                 residual=True):
        super().__init__()
        self.ec = env_cfg or EnvConfig()
        self.rw = self.ec.reward
        cfg = sim_cfg or load_config()
        cfg['sim']['timestep'] = self.ec.timestep
        self.sim = YTubeSim(cfg)
        self.steer = RouteSteering(self.sim)
        self.phantom = self.sim.info['phantom']
        self.render_mode = render_mode
        self.residual = residual   # False: zero action always (pure base controller), for baselines
        self.targets = list(self.ec.targets)
        self.entry, _ = self.phantom.entry()
        self._base_friction = self.sim.model.geom_friction.copy()
        self._base_moment = self.sim.moment

        m = self.sim.model
        self.tip_geom = m.geom('tip_magnet').id
        self.wall_geoms = np.array([(m.geom_contype[i] == 1 and m.geom_conaffinity[i] == 0)
                                    for i in range(m.ngeom)])
        n_obs = 2 + 2 + 1 + 1 + 1 + 2 + 2 + 1 + 8 + 3 + len(self.targets)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n_obs,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
        self.target = None

    # ------------------------------------------------------------------ helpers
    def _tracked(self):
        p = self.sim.tip_state().position
        n = self.np_random.normal(0.0, self.ec.tracker_noise, 2)
        return np.array([p[0] + n[0], p[2] + n[1]])

    def _side_contact(self):
        """In-plane (X-Z) contact force between the tip magnet and the tube wall, N."""
        d, m = self.sim.data, self.sim.model
        f6 = np.zeros(6)
        total = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 == self.tip_geom and self.wall_geoms[c.geom2] or \
               c.geom2 == self.tip_geom and self.wall_geoms[c.geom1]:
                mujoco.mj_contactForce(m, d, i, f6)
                frame = c.frame.reshape(3, 3)
                fw = frame.T @ f6[:3]
                total += math.hypot(fw[0], fw[2])
        return total

    def _junction_distance(self, s):
        ahead = [sj - s for sj in self.steer._junctions() if sj - s > -0.005]
        return min(ahead) if ahead else 0.1

    def _scaled(self, a):
        a = np.clip(np.asarray(a, float), -1.0, 1.0)
        ec = self.ec
        dh = a[0] * ec.max_heading_offset
        # a = 0 must give scale 1 (the base controller), so map each half separately.
        ps = 1.0 + a[1] * ((ec.pull_scale_max - 1.0) if a[1] > 0 else (1.0 - ec.pull_scale_min))
        fs = 1.0 + a[2] * ((ec.field_scale_max - 1.0) if a[2] > 0 else (1.0 - ec.field_scale_min))
        return dh, ps, fs

    def _force_action(self, action, x, z):
        """Force-RL: action -> wanted force + field direction -> LM magnet angles."""
        a = np.clip(np.asarray(action, float), -1.0, 1.0)
        f = a[:2].copy()
        n = np.linalg.norm(f)
        if n > 1.0:
            f /= n
        force = f * self.ec.force_max                     # (Fx, Fz), N
        if n > 0.05:
            ang = math.atan2(f[0], f[1])
        else:                                             # no force asked: keep the field where it is
            b = self.sim.tip_state().field
            ang = math.atan2(b[0], b[2])
        ang += a[2] * self.ec.max_field_offset
        d = np.array([math.sin(ang), 0.0, math.cos(ang)])
        angles, achieved = allocate_force(self.sim.grid, np.array([x, 0.0, z]), d, force,
                                          self.sim.magnet_angles, self.sim.moment,
                                          field=self.steer.gains.field)
        self.last_force = (force, achieved, d)
        return angles

    def _obs(self):
        xz = self.xz
        s = self.steer.s
        _, length = self.phantom.route_line(self.target)
        p3 = np.array([xz[0], 0.0, xz[1]])
        pt, tang = self.phantom.point_at(self.target, s)
        off = p3 - pt
        lateral = tang[2] * off[0] - tang[0] * off[2]        # + when the tip is left of the route
        _, ahead = self.phantom.point_at(self.target, s + 0.006)
        # Force mode gets the route tangent here instead of the hand-written controller's heading,
        # so nothing from the base controller reaches the policy.
        h = self.base_heading if self.ec.mode != 'force' else self.phantom.point_at(self.target, s)[1]
        one_hot = np.zeros(len(self.targets))
        one_hot[self.targets.index(self.target)] = 1.0
        o = np.concatenate([
            (xz - self.entry[[0, 2]]) / 0.1,
            self.vel / self.rw.v_safe,
            [s / length[-1]],
            [lateral / self.phantom.r_in],
            [self._junction_distance(s) / 0.05],
            [h[0], h[2]],
            [ahead[0], ahead[2]],
            [math.tanh(self.contact / self.rw.f_ref)],
            np.sin(self.sim.magnet_angles), np.cos(self.sim.magnet_angles),
            self.prev_action,
            one_hot,
        ])
        return o.astype(np.float32)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        rng = self.np_random
        m = self.sim.model
        f = 1.0 + rng.uniform(-1, 1) * self.ec.randomise_friction
        m.geom_friction[:] = self._base_friction
        m.geom_friction[:, 0] *= f
        self.sim.moment = self._base_moment * (1.0 + rng.uniform(-1, 1) * self.ec.randomise_moment)
        if self.ec.randomise_fluid:
            from .fluid import FluidDrag, FluidRandomisation
            if self.sim.fluid is None:
                self.sim.fluid = FluidDrag(self.sim)
            fr = FluidRandomisation()
            if self.ec.fluid_viscosity_range is not None:
                lo, hi = self.ec.fluid_viscosity_range
                fr.viscosity_nominal, fr.viscosity_spread = 1e-3 * math.sqrt(lo * hi), math.sqrt(hi / lo)
            if self.ec.fluid_density_range is not None:
                fr.density_range = tuple(self.ec.fluid_density_range)
            self.sim.fluid.set_params(fr.sample(rng))
        if self.ec.randomise_drives:
            self.sim.max_mag_speed = math.radians(rng.uniform(*self.ec.magnet_speed_deg_range))
            self.sim.command_latency = float(rng.uniform(*self.ec.latency_range))
        self.target = options.get('target') or self.targets[rng.integers(len(self.targets))]
        self.steer.reset_sim()
        self.steer.route = self.target
        self.xz = self._tracked()
        self.vel = np.zeros(2)
        self.prev_action = np.zeros(3)
        self.contact = 0.0
        self.steer.progress(self.xz)
        self.best_s = self.steer.s
        self.last_gain_t = 0.0
        self.last_gain_s = self.steer.s
        self.base_heading = self.steer.plan(self.xz)[0]
        self._p_prev = self.sim.tip_state().position.copy()
        self.ep = {'contact_sum': 0.0, 'max_speed': 0.0, 'speed_sum': 0.0, 'steps': 0,
                   'over_speed_steps': 0}
        return self._obs(), {'target': self.target}

    def step(self, action):
        if not self.residual:
            action = np.zeros(3)
        x, z = self.xz
        g = self.steer.gains
        if self.ec.mode == 'force' and self.residual:   # residual=False: base controller, both modes
            angles = self._force_action(action, x, z)
        else:
            dh, ps, fs = self._scaled(action)
            h, turning, pull = self.steer.plan((x, z))
            want = math.atan2(h[0], h[2]) + dh
            heading = np.array([math.sin(want), 0.0, math.cos(want)])
            angles = allocate(self.sim.grid, np.array([x, 0.0, z]), heading, self.sim.magnet_angles,
                              self.sim.moment, field=g.field * fs, pull=pull * ps)
        self.sim.set_magnet_targets(angles)

        dt = 1.0 / self.ec.control_hz
        n = max(1, int(round(dt / self.sim.model.opt.timestep)))
        contact = 0.0
        bad0 = self.sim.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
        for _ in range(n):
            self.sim.step()
            contact += self._side_contact()
        # MuJoCo resets the state by itself when it goes unstable; end the episode instead of
        # carrying on from a teleported magnet.
        unstable = self.sim.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > bad0
        self.contact = contact / n

        new_xz = self._tracked()
        raw_v = (new_xz - self.xz) / dt
        self.vel = 0.5 * self.vel + 0.5 * raw_v            # light smoothing like TipPoseSmoother
        self.xz = new_xz
        s_old = self.best_s
        self.steer.progress(self.xz)
        s = self.steer.s
        progress = max(0.0, s - s_old)
        self.best_s = max(self.best_s, s)
        if self.best_s - self.last_gain_s > 0.002:        # 2 mm of new progress resets the stall clock
            self.last_gain_t, self.last_gain_s = self.sim.time, self.best_s
        self.base_heading = self.steer.plan(self.xz)[0]

        # Speed from ground truth: the penalty is about the real magnet, not tracker jitter.
        p_true = self.sim.tip_state().position
        speed = float(np.linalg.norm(p_true - self._p_prev) / dt)
        self._p_prev = p_true.copy()

        rw = self.rw
        r_progress = rw.w_progress * progress / 0.01
        r_speed = -rw.w_speed * max(0.0, speed - rw.v_safe) / rw.v_safe
        r_contact = -rw.w_contact * math.log1p(self.contact / rw.f_ref)
        reward = r_progress + r_speed + r_contact - rw.w_time

        terminated, outcome = False, None
        if self.phantom.in_tube(p_true, self.phantom.routes[self.target][-1], self.ec.success_depth):
            reward += rw.r_success
            terminated, outcome = True, 'success'
        else:
            tube = self.phantom.nearest_tube(p_true)
            if tube not in self.phantom.routes[self.target] and \
                    self.phantom.in_tube(p_true, tube, self.ec.wrong_depth):
                reward -= rw.r_wrong
                terminated, outcome = True, f'wrong:{tube}'
        truncated = False
        if unstable:
            terminated, truncated, outcome = False, True, 'sim_unstable'
        elif not terminated:
            if self.sim.time >= self.ec.max_seconds:
                truncated, outcome = True, 'timeout'
            elif self.sim.time - self.last_gain_t > self.ec.stall_seconds:
                truncated, outcome = True, 'stall'
                reward -= rw.r_stall

        self.prev_action = np.clip(np.asarray(action, float), -1, 1)
        ep = self.ep
        ep['steps'] += 1
        ep['contact_sum'] += self.contact
        ep['speed_sum'] += speed
        ep['max_speed'] = max(ep['max_speed'], speed)
        ep['over_speed_steps'] += speed > rw.v_safe
        info = {'target': self.target, 'r_progress': r_progress, 'r_speed': r_speed,
                'r_contact': r_contact, 'speed': speed, 'contact': self.contact}
        if terminated or truncated:
            info['episode_stats'] = {
                'target': self.target, 'outcome': outcome, 'success': outcome == 'success',
                'sim_time': self.sim.time, 'progress_m': self.best_s,
                'mean_contact_N': ep['contact_sum'] / ep['steps'],
                'mean_speed': ep['speed_sum'] / ep['steps'], 'max_speed': ep['max_speed'],
                'over_speed_frac': ep['over_speed_steps'] / ep['steps'],
                'final_tube': self.phantom.nearest_tube(p_true)}
        return self._obs(), float(reward), terminated, truncated, info

    def render(self):
        return self.sim.render()

    def close(self):
        self.sim.close()


def config_dict(ec: EnvConfig):
    d = asdict(ec)
    d['targets'] = list(d['targets'])
    return d
