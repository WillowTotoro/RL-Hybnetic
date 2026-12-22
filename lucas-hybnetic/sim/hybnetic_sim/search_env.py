"""Tip-camera search: find the red bead hidden in one branch of the phantom.

Every episode puts one coloured bead in each outlet tube. Exactly one is the target colour
(red by default); the others are distractors, some of them deliberately close to red
(orange, magenta) and some outlets may be left empty. The agent sees only what the forward
camera on the tip magnet sees, plus where it is in the (known) tube map and which outlets it
has already visited. It has to steer to the red bead and declare "found" next to it.

This is the planner level of the lesion-search loop: the agent picks sub-goals, and the
existing low-level controller executes them in full physics. Actions (Discrete(4)):

    0  LEFT / ADVANCE   at a junction: enter the left-hand branch and go to the next
                        decision point. In an outlet tube: move `approach_mm` deeper.
    1  RIGHT / ADVANCE  same with the right-hand branch.
    2  BACK             winch the tether back to the decision point before the previous junction.
    3  STOP             declare the target found here (ends the episode).

A decision point sits `decision_back_mm` before a junction, where the camera looks into
both branch mouths. Entering an outlet stops `first_look_mm` into it.

Each skill runs the physics at `control_hz` until it reaches its goal, stalls (`skill_timeout`)
or the sim goes unstable. Low level is the hand-written RouteSteering controller, or a
trained PPO residual policy (`low_level_run=...`, e.g. PPO run 5).

Domain randomisation per episode:
    fluid       viscosity log-uniform around normal blood, density, piston effect, flow + pulse
    contact     wall friction +-30 %, tip dipole moment +-15 %   (as in rl_env)
    drives      magnet speed cap, command latency
    vision      wall colour/translucency, LED brightness, fog range and colour (turbidity),
                bead size, depth, wall angle, colour jitter, distractor set, sensor noise

Success: STOP with the red bead in the current tube, between `found_min_mm` behind and
`found_max_mm` ahead of the magnet. Reward: +10 success, -5 wrong STOP, -1 per stalled skill,
-0.3 per invalid action, -0.02 per simulated second, -3 on the time/decision limit.
"""
from __future__ import annotations

import colorsys
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from .controller import allocate
from .demo import apply_overrides
from .fluid import FluidDrag, FluidRandomisation
from .rl_env import EnvConfig, HybneticBranchEnv, RewardWeights
from .sim import load_config
from .scene import LESION_RING, LESION_ROUGH
from .tip_camera import TipCamera, TipView, led_colour

LEFT, RIGHT, BACK, STOP = range(4)
ACTION_NAMES = ('left/advance', 'right/advance', 'back', 'stop')

COLOURS = {   # base RGB, before jitter
    'red': (0.85, 0.04, 0.04), 'green': (0.10, 0.65, 0.15), 'blue': (0.10, 0.25, 0.90),
    'yellow': (0.90, 0.80, 0.10), 'white': (0.92, 0.92, 0.88), 'purple': (0.45, 0.15, 0.70),
    'orange': (0.95, 0.42, 0.05), 'magenta': (0.85, 0.10, 0.55), 'black': (0.06, 0.06, 0.06),
}
HARD_NEGATIVES = ('orange', 'magenta')
# task='lesion': findings defined by shape or texture, the same colour as the wall, plus flat
# red decoys that fool a colour filter. A target is one of LESION_TARGETS.
LESION_TARGETS = ('bump', 'rough', 'narrowing')
LESION_KINDS = LESION_TARGETS + ('decoy',)


@dataclass
class VisualRandomisation:
    wall_hue_range: tuple = (0.97, 1.06)       # HSV hue (wraps), pink-red tissue to yellowish silicone
    wall_sat_range: tuple = (0.25, 0.55)
    wall_val_range: tuple = (0.55, 0.85)
    wall_alpha_range: tuple = (0.85, 1.0)
    led_range: tuple = (0.5, 1.0)
    # Clear fluid (saline / clear glycerol mix): visibility is set by the LED's reach, not turbidity.
    # For a turbid or blood-tinted medium use e.g. (0.02, 0.09) and reddish fog colours.
    fog_end_range: tuple = (0.08, 0.20)        # m, visibility in the medium
    fog_rgb_choices: tuple = ((0.05, 0.05, 0.06), (0.10, 0.09, 0.08))
    hue_jitter: float = 0.02                   # +- on HSV hue (0-1); 0.02 = 7 deg, keeps red apart from orange/magenta
    value_jitter: float = 0.2                  # x(1 +- this) on brightness
    noise_std_range: tuple = (1.0, 6.0)
    led_kelvin_range: tuple = (2700.0, 6500.0)  # warm to cool white LED
    murky_prob: float = 0.0                    # chance of a murky medium (short visibility, tinted)
    murky_fog_end_range: tuple = (0.015, 0.04)
    murky_fog_rgb_choices: tuple = ((0.25, 0.05, 0.04), (0.22, 0.16, 0.10))


@dataclass
class SearchConfig:
    task: str = 'colour'                       # 'colour': find the red bead; 'lesion': find a shape/texture lesion
    target_colour: str = 'red'
    target_kind: str | None = None             # task='lesion': None = random from LESION_TARGETS each episode
    decoy_prob: float = 0.5                    # task='lesion': chance a non-target outlet gets a red decoy
    lesion_empty_prob: float = 0.2             # task='lesion': chance a non-target outlet is left empty
    bump_radius_mm: tuple = (1.0, 1.6)
    rough_patch_mm: tuple = (3.0, 5.0)         # side of the rough patch
    narrowing_frac: tuple = (0.3, 0.5)         # fraction of the bore radius the band takes up
    decoy_radius_mm: tuple = (0.8, 1.4)
    distractors: tuple = ('green', 'blue', 'yellow', 'white', 'purple', 'black')
    hard_negative_prob: float = 0.35           # chance each distractor is orange/magenta
    empty_prob: float = 0.15                   # chance a distractor outlet has no bead
    target_depth_mm: tuple = (8.0, 18.0)       # bead position along the outlet tube; the far-right
                                               # outlet has too little pull to reach much deeper
    bead_radius_mm: tuple = (0.8, 1.3)
    image_size: int = 64
    control_hz: float = 10.0
    decision_back_mm: float = 5.0
    first_look_mm: float = 6.0
    approach_mm: float = 5.0
    outlet_margin_mm: float = 6.0              # never drive closer than this to an outlet end
    found_min_mm: float = -3.0
    found_max_mm: float = 14.0
    skill_timeout: float = 25.0                # s simulated
    retract_speed: float = 0.004               # m/s winch speed when backing out
    retract_pull: float = 0.5                  # backward magnetic pull while backing out, x steering pull
    # BACK by hand: the operator pulls the tether out and the tip restarts from the decision
    # point before the previous junction (no back-out physics). False = simulate the winch.
    manual_retract: bool = True
    manual_retract_cost_s: float = 10.0       # simulated seconds charged for a manual pull-back
    winch_force_max: float = 0.03              # N, tension limit of the winch
    junction_tolerance_mm: float = 3.5         # a backed-out magnet stuck this far past the junction counts as there
    wiggle_after: float = 1.5                  # s without backward progress before a wiggle
    wiggle_time: float = 0.6                   # s of forward pull in a wiggle
    max_seconds: float = 180.0
    max_decisions: int = 24
    magnet_speed_deg_range: tuple = (60.0, 220.0)
    latency_range: tuple = (0.0, 0.12)         # s
    randomise: bool = True
    fluid: FluidRandomisation = field(default_factory=FluidRandomisation)
    visual: VisualRandomisation = field(default_factory=VisualRandomisation)
    r_success: float = 10.0
    r_wrong_stop: float = 5.0
    r_stall: float = 1.0
    r_invalid: float = 0.3
    r_timeout: float = 3.0
    w_time: float = 0.02


def _tube_tree(phantom):
    """Parent and ordered children (index 0 = left-hand branch) of every tube."""
    parent = {}
    for tubes in phantom.routes.values():
        for a, b in zip(tubes[:-1], tubes[1:]):
            parent[b] = a
    children = {t: [] for t in phantom.tubes}
    for c, p in parent.items():
        children[p].append(c)
    for p, cs in children.items():
        t = phantom.tubes[p][-1] - phantom.tubes[p][-4]
        t /= np.linalg.norm(t)

        def left_score(c):
            d = phantom.tubes[c][4] - phantom.tubes[c][0]
            d /= np.linalg.norm(d)
            return t[2] * d[0] - t[0] * d[2]       # + = toward the left of travel (+X for +Z travel)
        cs.sort(key=left_score, reverse=True)
    root = next(t for t in phantom.tubes if t not in parent)
    return root, parent, children


def _tube_length(phantom, t):
    return float(np.linalg.norm(np.diff(phantom.tubes[t], axis=0), axis=1).sum())


class TipCameraSearchEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 10}

    def __init__(self, search_cfg: SearchConfig | None = None, sim_cfg=None, low_level_run=None,
                 low_level_model=None, record=False, record_every=1, record_size=240):
        super().__init__()
        self.sc = sc = search_cfg or SearchConfig()
        inner_ec = EnvConfig(control_hz=sc.control_hz, max_seconds=1e9, stall_seconds=1e9)
        sets, preset = [], 'search'
        if low_level_run:
            meta = json.load(open(Path(low_level_run) / 'env_config.json'))
            e = dict(meta['env'])
            e['reward'] = RewardWeights(**e['reward'])
            e['targets'] = tuple(e['targets'])
            inner_ec = EnvConfig(**dict(e, control_hz=sc.control_hz, max_seconds=1e9, stall_seconds=1e9))
            sets = meta.get('set', [])
        cfg = sim_cfg or apply_overrides(load_config(), preset, sets)
        self.low = HybneticBranchEnv(inner_ec, sim_cfg=cfg, residual=True)
        self.policy = None
        if low_level_run or low_level_model:
            from stable_baselines3 import PPO
            path = low_level_model or str(Path(low_level_run) / 'final_model.zip')
            self.policy = PPO.load(path, device='cpu')
        self.sim = self.low.sim
        self.phantom = self.low.phantom
        if self.sim.fluid is None:
            self.sim.fluid = FluidDrag(self.sim)
        self.root, self.parent, self.children = _tube_tree(self.phantom)
        self.outlets = [t for t, c in self.children.items() if not c]
        self.tube_names = list(self.phantom.tubes)
        self.route_of = {self.phantom.routes[r][-1]: r for r in self.phantom.routes}
        self.n_targets = int(self.sim.cfg.get('targets', {}).get('count', 0))
        if self.n_targets < len(self.outlets):
            raise ValueError('config [targets] count must be >= number of outlets (use preset "search")')
        m = self.sim.model
        self.target_geoms = [m.geom(f'target{i}').id for i in range(self.n_targets)]
        self.lesion_geoms = [{'disc': [m.geom(f'les{i}_disc').id],
                              'ring': [m.geom(f'les{i}_ring{k}').id for k in range(LESION_RING)],
                              'rough': [m.geom(f'les{i}_rough{k}').id for k in range(LESION_ROUGH)]}
                             for i in range(self.n_targets)]
        self.target_kind = None
        self.insert_act_gain = m.actuator_gainprm[0, 0]
        self.kp_winch = self.sim.cfg['feeder']['kp']
        m.actuator_forcelimited[0] = 1
        m.actuator_forcerange[0] = (-sc.winch_force_max, sc.winch_force_max)
        self.cam = TipCamera(self.sim, sc.image_size, sc.image_size)
        self.record = record
        self.record_every = record_every
        self.rec_cam = TipCamera(self.sim, record_size, record_size, self.cam.view) if record else None
        n_vec = len(self.tube_names) + len(self.outlets) + 4 + 3 + len(LESION_TARGETS)
        self.observation_space = gym.spaces.Dict({
            'image': gym.spaces.Box(0, 255, (sc.image_size, sc.image_size, 3), np.uint8),
            'state': gym.spaces.Box(-1.0, 1.0, (n_vec,), np.float32)})
        self.action_space = gym.spaces.Discrete(4)

    # ------------------------------------------------------------------ geometry helpers
    def _tube_start_on_route(self, route, tube):
        s = 0.0
        for t in self.phantom.routes[route]:
            if t == tube:
                return s
            s += _tube_length(self.phantom, t)
        raise KeyError(tube)

    def _route_through(self, tube):
        """Any outlet route whose tube list contains `tube` (deterministic: first one)."""
        for r, tubes in self.phantom.routes.items():
            if tube in tubes:
                return r
        raise KeyError(tube)

    def _decision_s(self, route, tube):
        """Arc length on `route` of the decision point before `tube`'s end junction."""
        return (self._tube_start_on_route(route, tube) + _tube_length(self.phantom, tube)
                - self.sc.decision_back_mm * 1e-3)

    def _true_s(self, route=None):
        p = self.sim.tip_state().position
        return self.phantom.project(route or self.low.target, p)[0]

    # ------------------------------------------------------------------ randomisation
    def _jitter(self, rgb):
        rng, vr = self.np_random, self.sc.visual
        h, s, v = colorsys.rgb_to_hsv(*rgb)
        h = (h + rng.uniform(-vr.hue_jitter, vr.hue_jitter)) % 1.0
        v = float(np.clip(v * (1 + rng.uniform(-vr.value_jitter, vr.value_jitter)), 0, 1))
        return colorsys.hsv_to_rgb(h, s, v)

    def finding_geoms(self, tube):
        """Geom ids that make up the finding placed in outlet `tube` (empty if none)."""
        b = self.beads.get(tube)
        if b is None:
            return []
        i = self.outlets.index(tube)
        G = self.lesion_geoms[i]
        return {'bead': [self.target_geoms[i]], 'bump': [self.target_geoms[i]], 'rough': G['rough'],
                'narrowing': G['ring'], 'decoy': G['disc']}[b['kind']]

    def _hide_findings(self):
        m = self.sim.model
        for g in self.target_geoms + [g for d in self.lesion_geoms for gs in d.values() for g in gs]:
            m.geom_pos[g] = (0, -1.0, 0)
            m.geom_rgba[g, 3] = 0.0

    def _wall_frame(self, tube, depth):
        """Point on the centreline `depth` into `tube`, its tangent, two normals, and arc length."""
        line = self.phantom.tubes[tube]
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
        depth = min(depth, arc[-1] - 0.004)
        j = int(np.clip(np.searchsorted(arc, depth), 1, len(line) - 1))
        p, t = line[j], line[j] - line[j - 1]
        t = t / np.linalg.norm(t)
        e1 = np.cross(t, [0.0, 1.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(t, e1)
        return p, t, e1, e2, float(arc[j])

    @staticmethod
    def _quat(x, y, z):
        q = np.empty(4)
        mujoco.mju_mat2Quat(q, np.column_stack([x, y, z]).flatten())
        return q

    def _place_lesions(self, target_outlet=None):
        """task='lesion': one target lesion, wall-coloured; other outlets get decoys, other lesions or nothing."""
        sc, rng, m = self.sc, self.np_random, self.sim.model
        r_in = self.phantom.r_in
        self.target_kind = sc.target_kind or LESION_TARGETS[rng.integers(len(LESION_TARGETS))]
        target_outlet = target_outlet or self.outlets[rng.integers(len(self.outlets))]
        wall = np.array(self.cam.view.wall_rgba[:3])
        self.beads = {}
        for i, tube in enumerate(self.outlets):
            if tube == target_outlet:
                kind = self.target_kind
            elif rng.random() < sc.lesion_empty_prob:
                continue
            elif rng.random() < sc.decoy_prob:
                kind = 'decoy'
            else:
                others = [k for k in LESION_TARGETS if k != self.target_kind]
                kind = others[rng.integers(len(others))]
            p, t, e1, e2, arc = self._wall_frame(tube, rng.uniform(*sc.target_depth_mm) * 1e-3)
            ang = rng.uniform(0, 2 * math.pi)
            radial = math.cos(ang) * e1 + math.sin(ang) * e2
            side = np.cross(t, radial)
            # Same colour as the wall, a touch darker/lighter so the shading is not identical.
            tint = np.clip(wall * rng.uniform(0.92, 1.08), 0, 1)
            G = self.lesion_geoms[i]
            if kind == 'bump':
                g = self.target_geoms[i]
                r = rng.uniform(*sc.bump_radius_mm) * 1e-3
                m.geom_pos[g] = p + (r_in + 0.1 * r) * radial      # most of the dome inside the lumen
                m.geom_size[g, 0] = r
                m.geom_rgba[g] = (*tint, 1.0)
                pos = m.geom_pos[g].copy()
            elif kind == 'rough':
                half = 0.5 * rng.uniform(*sc.rough_patch_mm) * 1e-3
                for g in G['rough']:
                    r = rng.uniform(0.25, 0.5) * 1e-3
                    u, v = rng.uniform(-half, half, 2)
                    rad = math.cos(ang + v / r_in) * e1 + math.sin(ang + v / r_in) * e2
                    m.geom_pos[g] = p + u * t + (r_in + 0.2 * r) * rad
                    m.geom_size[g, 0] = r
                    m.geom_rgba[g] = (*np.clip(tint * rng.uniform(0.85, 1.1), 0, 1), 1.0)
                pos = p + r_in * radial
            elif kind == 'narrowing':
                frac = rng.uniform(*sc.narrowing_frac)
                thick = frac * r_in
                length = rng.uniform(3.0, 6.0) * 1e-3
                n = len(G['ring'])
                for k, g in enumerate(G['ring']):
                    a = 2 * math.pi * k / n
                    rad = math.cos(a) * e1 + math.sin(a) * e2
                    tang = np.cross(t, rad)
                    m.geom_pos[g] = p + (r_in - 0.5 * thick) * rad
                    m.geom_quat[g] = self._quat(rad, tang, t)
                    m.geom_size[g] = (0.5 * thick, 1.15 * math.pi * (r_in - thick) / n + 0.5 * thick, 0.5 * length)
                    m.geom_rgba[g] = (*tint, 1.0)
                pos = p.copy()
            else:                                                   # flat red decoy painted on the wall
                g = G['disc'][0]
                r = rng.uniform(*sc.decoy_radius_mm) * 1e-3
                m.geom_pos[g] = p + (r_in - 0.00006) * radial
                m.geom_quat[g] = self._quat(side, t, radial)        # disc axis along the wall normal
                m.geom_size[g, :2] = (r, 0.00005)
                m.geom_rgba[g] = (*self._jitter(COLOURS['red']), 1.0)
                pos = m.geom_pos[g].copy()
            self.beads[tube] = {'colour': kind, 'kind': kind, 'arc': arc, 'pos': pos}
        self.red_outlet = target_outlet

    def _place_beads(self, red_outlet=None):
        sc, rng, m, ph = self.sc, self.np_random, self.sim.model, self.phantom
        self.target_kind = None
        k = rng.integers(len(self.outlets))
        red_outlet = red_outlet or self.outlets[k]
        self.beads = {}
        for i, tube in enumerate(self.outlets):
            if tube == red_outlet:
                name = sc.target_colour
            elif rng.random() < sc.empty_prob:
                continue
            elif rng.random() < sc.hard_negative_prob:
                name = HARD_NEGATIVES[rng.integers(len(HARD_NEGATIVES))]
            else:
                name = sc.distractors[rng.integers(len(sc.distractors))]
            line = ph.tubes[tube]
            arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
            depth = min(rng.uniform(*sc.target_depth_mm) * 1e-3, arc[-1] - 0.004)
            j = int(np.clip(np.searchsorted(arc, depth), 1, len(line) - 1))
            p, t = line[j], line[j] - line[j - 1]
            t /= np.linalg.norm(t)
            e1 = np.cross(t, [0.0, 1.0, 0.0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(t, e1)
            ang = rng.uniform(0, 2 * math.pi)
            radial = math.cos(ang) * e1 + math.sin(ang) * e2
            r = rng.uniform(*sc.bead_radius_mm) * 1e-3
            g = self.target_geoms[i]
            # Bead centred on the inner wall: about half of it bulges into the lumen.
            m.geom_pos[g] = p + (ph.r_in + 0.3 * r) * radial
            m.geom_size[g, 0] = r
            m.geom_rgba[g] = (*(self._jitter(COLOURS[name]) if sc.randomise else COLOURS[name]), 1.0)
            self.beads[tube] = {'colour': name, 'kind': 'bead', 'arc': float(arc[j]),
                                'pos': m.geom_pos[g].copy()}
        self.red_outlet = red_outlet

    def _randomise_world(self):
        sc, rng = self.sc, self.np_random
        vr = sc.visual
        if sc.randomise:
            self.sim.fluid.set_params(sc.fluid.sample(rng))
            self.sim.max_mag_speed = math.radians(rng.uniform(*sc.magnet_speed_deg_range))
            self.sim.command_latency = float(rng.uniform(*sc.latency_range))
            h = rng.uniform(*vr.wall_hue_range) % 1.0
            wall = colorsys.hsv_to_rgb(h, rng.uniform(*vr.wall_sat_range), rng.uniform(*vr.wall_val_range))
            murky = rng.random() < vr.murky_prob
            fog_end = rng.uniform(*(vr.murky_fog_end_range if murky else vr.fog_end_range))
            fogs = vr.murky_fog_rgb_choices if murky else vr.fog_rgb_choices
            kelvin = rng.uniform(*vr.led_kelvin_range)
            self.cam.view = TipView(
                wall_rgba=(*wall, rng.uniform(*vr.wall_alpha_range)),
                fog_rgb=fogs[rng.integers(len(fogs))],
                fog_start=0.2 * fog_end, fog_end=fog_end,
                led_intensity=rng.uniform(*vr.led_range), led_rgb=led_colour(kelvin),
                noise_std=rng.uniform(*vr.noise_std_range), extra={'led_kelvin': kelvin, 'murky': murky})
        else:
            self.cam.view = TipView()
        if self.rec_cam is not None:
            self.rec_cam.view = self.cam.view

    # ------------------------------------------------------------------ observation
    def _obs(self):
        img = self.cam.render(self.np_random)
        self.last_image = img
        sc = self.sc
        tube_oh = np.zeros(len(self.tube_names))
        tube_oh[self.tube_names.index(self.cur)] = 1
        visited = np.array([float(t in self.visited) for t in self.outlets])
        last = np.zeros(4)
        if self.last_action is not None:
            last[self.last_action] = 1
        extra = [float(self.skill_failed), min(1.0, self.sim.time / sc.max_seconds),
                 min(1.0, self.decisions / sc.max_decisions)]
        kind = np.zeros(len(LESION_TARGETS))
        if self.target_kind in LESION_TARGETS:
            kind[LESION_TARGETS.index(self.target_kind)] = 1
        state = np.concatenate([tube_oh, visited, last, extra, kind]).astype(np.float32)
        return {'image': img, 'state': state}

    def _info(self):
        return {'tube': self.cur, 'red_outlet': self.red_outlet,
                'beads': {k: v['colour'] for k, v in self.beads.items()},
                'target': self.target_kind or self.sc.target_colour,
                'fluid': self.sim.fluid.describe(), 'sim_time': self.sim.time,
                'visited': sorted(self.visited), 'decisions': self.decisions}

    # ------------------------------------------------------------------ skills
    def _set_winch(self, on):
        m = self.sim.model
        kp = self.kp_winch if on else 0.0
        m.actuator_gainprm[0, 0] = kp
        m.actuator_biasprm[0, 1] = -kp
        if on:
            self.sim.insertion_target = self.sim.insertion

    def _frame(self):
        if self.record and self._k % self.record_every == 0:
            self.frames.append({'top': self.sim.render(), 'tip': self.rec_cam.render(self.np_random),
                                't': self.sim.time, 'tube': self.cur, 'skill': self._skill_name,
                                'tip_pos': self.sim.tip_state().position.copy()})

    def _advance(self, route, s_goal):
        """Drive along `route` until the tip passes arc length s_goal. Returns True on success."""
        low = self.low
        if route != low.target:
            low.target = route
            low.steer.route = route
            low.steer.s = self.phantom.project(route, np.array([low.xz[0], 0.0, low.xz[1]]))[0]
            low.best_s = low.steer.s
        self._set_winch(False)
        t0 = self.sim.time
        while True:
            act = np.zeros(3)
            if self.policy is not None:
                act = self.policy.predict(low._obs(), deterministic=True)[0]
            low.step(act)
            self._k += 1
            self._frame()
            if self._true_s(route) >= s_goal:
                return True
            if self.sim.time - t0 > self.sc.skill_timeout or self.sim.time > self.sc.max_seconds \
                    or self._unstable():
                return False

    def _retreat(self, route, s_goal, s_ok=None):
        """Winch the tether back until the tip is at or behind s_goal on `route`.

        If the magnet stops moving back (it catches on the junction lip), slacken the winch
        and pull it forward briefly, then try again: the back-and-forth a hand on the
        tether would do. A stall at or behind `s_ok` (just past the junction) counts as
        arrived: the magnet sits in the junction mouth, from where either branch can be taken.
        """
        low, sim, sc = self.low, self.sim, self.sc
        t0 = sim.time
        dt = 1.0 / sc.control_hz
        n = max(1, int(round(dt / sim.model.opt.timestep)))
        ok = False
        self._set_winch(True)
        sim.set_insertion_rate(-sc.retract_speed)
        best_s, best_t = float('inf'), sim.time
        while True:
            st = sim.tip_state()
            s = self.phantom.project(route, st.position)[0]
            if s <= s_goal:
                ok = True
                break
            if sim.time - t0 > sc.skill_timeout or sim.time > sc.max_seconds or self._unstable():
                break
            if s < best_s - 5e-4:
                best_s, best_t = s, sim.time
            if sim.time - best_t > sc.wiggle_after:
                if s_ok is not None and s <= s_ok:
                    ok = True
                    break
                self._wiggle(route, n)
                best_s, best_t = float('inf'), sim.time
                self._set_winch(True)
                sim.set_insertion_rate(-sc.retract_speed)
                continue
            _, tang = self.phantom.point_at(route, s)
            # Keep the magnet aligned with the tube and pull it gently backward, so the winch
            # does not have to drag it alone (a taut thread snags between wall tiles).
            ang = allocate(sim.grid, st.position, tang, sim.magnet_angles, sim.moment,
                           field=low.steer.gains.field, pull=-sc.retract_pull * low.steer.gains.pull,
                           restarts=2)
            sim.set_magnet_targets(ang)
            for _ in range(n):
                sim.step()
            self._k += 1
            self._frame()
        sim.set_insertion_rate(0.0)
        self._set_winch(False)
        self._resync(route)
        return ok

    def _manual_retract(self, tube):
        """Operator pulls the tether back: restart at the entry and re-drive to `tube`'s decision point.

        The physics of this re-drive is not part of the decision (no frames, no stall), and the
        clock is set to the time before the pull-back plus `manual_retract_cost_s`. Friction,
        dipole moment and fluid stay as drawn for this episode.
        """
        sim, low = self.sim, self.low
        t_resume = sim.time + self.sc.manual_retract_cost_s
        fric, moment = sim.model.geom_friction.copy(), sim.moment
        path = self.phantom.routes[self._route_through(tube)]
        route = self._route_through(tube)
        low.reset(seed=None, options={'target': route})
        sim.model.geom_friction[:] = fric
        sim.moment = moment
        rec, self.record = self.record, False
        timeout, self.sc.skill_timeout = self.sc.skill_timeout, 60.0
        try:
            ok = True
            for t in path[:path.index(tube) + 1]:
                if self.children[t]:
                    ok = self._advance(route, self._decision_s(route, t))
                    if not ok:
                        break
        finally:
            self.record = rec
            self.sc.skill_timeout = timeout
        sim.data.time = t_resume
        self._resync(route)
        return ok

    def _wiggle(self, route, n):
        """Slack the winch and let the base controller pull forward for `wiggle_time`."""
        sim, low = self.sim, self.low
        sim.set_insertion_rate(0.0)
        self._set_winch(False)
        self._resync(route)
        for _ in range(max(1, int(round(self.sc.wiggle_time * self.sc.control_hz)))):
            low.step(np.zeros(3))
            self._k += 1
            self._frame()

    def _resync(self, route):
        """Refresh the low-level env's tracked state after driving the sim directly."""
        low, sim = self.low, self.sim
        low.xz = low._tracked()
        low.vel = np.zeros(2)
        low.prev_action = np.zeros(3)
        low.steer.s = self.phantom.project(route, sim.tip_state().position)[0]
        low.best_s = low.steer.s
        low._p_prev = sim.tip_state().position.copy()

    def _unstable(self):
        w = self.sim.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
        return w > self._bad0

    def _goal_for_child(self, child):
        route = self.route_of.get(child) or self._route_through(child)
        if self.children[child]:
            return route, self._decision_s(route, child)
        return route, self._tube_start_on_route(route, child) + self.sc.first_look_mm * 1e-3

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.low.np_random = self.np_random          # one RNG drives every randomisation
        self._randomise_world()
        self._hide_findings()
        if self.sc.task == 'lesion':
            self._place_lesions(options.get('red_outlet'))
        else:
            self._place_beads(options.get('red_outlet'))
        self.cur = self.root
        route = self._route_through(self.root)
        self.low.reset(seed=None, options={'target': route})
        if not self.sc.randomise:
            self.low.sim.moment = self.low._base_moment
            self.sim.model.geom_friction[:] = self.low._base_friction
        self.visited = set()
        self.decisions = 0
        self.last_action = None
        self.skill_failed = False
        self.frames = []
        self._k = 0
        self._skill_name = 'start'
        self._bad0 = self.sim.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
        self._advance(route, self._decision_s(route, self.root))
        self.outcome = None
        return self._obs(), self._info()

    def step(self, action):
        sc = self.sc
        action = int(action)
        self.decisions += 1
        self.last_action = action
        self.skill_failed = False
        self._skill_name = ACTION_NAMES[action]
        t0 = self.sim.time
        reward = 0.0
        terminated = truncated = False
        kids = self.children[self.cur]

        if action == STOP:
            terminated = True
            ok = self._found()
            reward += sc.r_success if ok else -sc.r_wrong_stop
            self.outcome = 'success' if ok else 'wrong_stop'
        elif action in (LEFT, RIGHT):
            if kids:
                child = kids[min(action, len(kids) - 1)]
                route, s_goal = self._goal_for_child(child)
                ok = self._advance(route, s_goal)
                if ok or self._in_tube_now(child):
                    self.cur = child
            else:                                     # outlet: move deeper
                # Use the outlet's own route: after a failed manual pull-back the low-level target
                # can be a sibling's route that does not contain this outlet.
                route = self.route_of.get(self.cur) or self._route_through(self.cur)
                end = self._tube_start_on_route(route, self.cur) + _tube_length(self.phantom, self.cur)
                s_goal = min(self._true_s(route) + sc.approach_mm * 1e-3, end - sc.outlet_margin_mm * 1e-3)
                ok = self._advance(route, s_goal) if s_goal > self._true_s(route) + 1e-3 else False
                if not ok and s_goal <= self._true_s(route) + 1e-3:
                    reward -= sc.r_invalid            # already at the end of the outlet
                    ok = True
            if not ok:
                self.skill_failed = True
                reward -= sc.r_stall
            if not self.children[self.cur]:
                self.visited.add(self.cur)
        else:                                          # BACK
            par = self.parent.get(self.cur)
            if par is None:
                reward -= sc.r_invalid
            else:
                route = self.low.target
                if self.cur not in self.phantom.routes[route]:
                    route = self._route_through(self.cur)
                s_goal = self._decision_s(route, par)
                if sc.manual_retract:
                    ok = self._manual_retract(par)
                else:
                    s_ok = s_goal + (sc.decision_back_mm + sc.junction_tolerance_mm) * 1e-3
                    ok = self._retreat(route, s_goal, s_ok)
                if ok:
                    self.cur = par
                else:
                    self.skill_failed = True
                    reward -= sc.r_stall

        reward -= sc.w_time * (self.sim.time - t0)
        if not terminated and self._unstable():
            truncated = True                        # MuJoCo reset the state: the episode is void
            self.outcome = 'sim_unstable'
        elif not terminated and (self.sim.time >= sc.max_seconds or self.decisions >= sc.max_decisions):
            truncated = True
            reward -= sc.r_timeout
            self.outcome = 'timeout'
        obs = self._obs()
        info = self._info()
        if terminated or truncated:
            info['episode_stats'] = {'outcome': self.outcome, 'success': self.outcome == 'success',
                                     'sim_time': self.sim.time, 'decisions': self.decisions,
                                     'red_outlet': self.red_outlet,
                                     'target': self.target_kind or sc.target_colour,
                                     'viscosity_mPa_s': self.sim.fluid.p.viscosity * 1e3}
        return obs, float(reward), terminated, truncated, info

    def _in_tube_now(self, tube):
        return self.phantom.nearest_tube(self.sim.tip_state().position) == tube

    def _found(self):
        if self.cur != self.red_outlet or self.red_outlet not in self.beads:
            return False
        route = self.route_of[self.cur]
        s_tip = self._true_s(route) - self._tube_start_on_route(route, self.cur)
        ahead = self.beads[self.cur]['arc'] - s_tip
        return self.sc.found_min_mm * 1e-3 <= ahead <= self.sc.found_max_mm * 1e-3

    def render(self):
        return self.last_image

    def close(self):
        self.cam.close()
        if self.rec_cam:
            self.rec_cam.close()
        self.low.close()


def config_dict(sc: SearchConfig):
    return json.loads(json.dumps(asdict(sc)))
