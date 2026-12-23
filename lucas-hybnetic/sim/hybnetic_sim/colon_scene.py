"""The colon as a scene for inspect_loop: physics, driving, tip camera and wall positions.

inspect_loop only uses the methods marked "scene interface", so another organ needs its own
scene class and no change to the loop. The scene uses the simulator's true tip position and
direction, standing in for ultrasound tracking (and for a roll sensor in the capsule).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .colon_demo import UP, ColonSteering
from .colon_lesions import KINDS, Lesions, WallLocator, clock
from .colon_shapes import use_shape
from .controller import _solve
from .sim import YTubeSim
from .spotter import LENS_RECESS, REACH, SIZE, inspection_config, sample_view
from .tip_camera import TipCamera


SHAPES = {'cylinder': 1.0, 'ring': 0.84, 'sphere': 2.0 / 3.0}   # volume against a solid cylinder
                                                               # (ring: hole 0.4 of the diameter)


@dataclass
class World:
    """The robot and what changes from run to run. Ranges are guesses until measured.

    The robot is a soft silicone string with a small tip that carries an N52 magnet and a camera.
    The string is too soft to push: the magnets pull the tip in, and a hand outside lets the string
    slide, holds it, or pulls it back. Its thickness is estimated from a photo (about 1 mm); its
    stiffness and the size a camera adds are assumptions."""

    friction: float = 0.2                # tip and string against the wall
    string_mm: float = 1.0
    string_modulus: float = 3e6          # Pa, silicone rubber
    string_density: float = 1150.0
    magnet_shape: str = 'cylinder'       # cylinder | ring | sphere
    magnet_mm: tuple = (4.0, 6.0)        # diameter, length along the string
    tip_mm: tuple = (6.0, 12.0)          # rounded tip around magnet, camera and LED
    hand: bool = True                    # False: nobody holds the string, magnets alone
    hand_delay: float = 0.4              # s from a cue to the hand doing it
    hand_noise: float = 0.3              # how uneven the hand's speed is
    viscosity: float = 4.0e-3            # Pa s; 4 = whole blood, or about 40 % glycerol in water
    density: float = 1060.0
    piston: float = 0.5                  # 0 fluid ahead moves freely .. 1 far end blocked
    moment_scale: float = 1.0
    magnet_speed_deg: float = 220.0
    latency: float = 0.0
    motors: str = 'flat'                 # 'real': the control loop of the Hybnetic computer (motors.py)
    motor_scale: float = 1.0             # with 'real': all motor speeds and ramps times this

    @staticmethod
    def tip_for(magnet_mm, wall=1.0, camera=6.0):
        """Smallest rounded tip for a magnet: `wall` mm more diameter, `camera` mm more length."""
        d = max(magnet_mm[0] + wall, 5.0)
        return d, max(magnet_mm[1] + camera, 1.6 * d)

    @staticmethod
    def sample(rng, **fixed):
        def log(lo, hi):
            return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
        shape = str(rng.choice(list(SHAPES)))
        d = float(rng.uniform(3.0, 6.0))
        magnet = (d, d if shape == 'sphere' else float(rng.uniform(3.0, 10.0)))
        world = dict(friction=log(0.1, 0.4), string_mm=float(rng.uniform(0.7, 1.5)), string_modulus=log(1e6, 1e7),
                     magnet_shape=shape, magnet_mm=magnet,
                     tip_mm=World.tip_for(magnet, float(rng.uniform(1.0, 2.0)), float(rng.uniform(5.0, 7.0))),
                     hand_delay=float(rng.uniform(0.2, 0.7)), hand_noise=float(rng.uniform(0.1, 0.5)),
                     viscosity=log(1.3e-3, 12e-3), density=float(rng.uniform(1000, 1130)),
                     piston=float(rng.uniform(0, 1)), moment_scale=float(rng.uniform(0.85, 1.15)),
                     magnet_speed_deg=float(rng.uniform(60, 220)), latency=float(rng.uniform(0, 0.12)))
        if fixed.get('motors') == 'real':                  # own stream, so a seed gives the same run either way
            world['motor_scale'] = float(rng.spawn(1)[0].uniform(0.8, 1.2))
        return World(**{**world, **fixed})


class Hand:
    """A person at the string. Does what the cue said `delay` seconds ago, at an uneven speed.

    The speed is how fast the string may slide through the fingers; the hand never pushes."""

    SPEED = {'let it slide': 1.5, 'let it slide slowly': 0.5, 'hold': 0.0, 'pull back': -0.6}

    def __init__(self, delay, noise, speed, seed=0):
        self.delay, self.noise, self.speed = delay, noise, speed
        self.rng = np.random.default_rng(seed)
        self.queue, self.doing, self.wander, self.cue = [], 'hold', 0.0, 'hold'

    def __call__(self, t, cue, dt):
        if cue != self.cue:
            self.queue.append((t + self.delay, cue))
            self.cue = cue
        while self.queue and self.queue[0][0] <= t:
            self.doing = self.queue.pop(0)[1]
        k = math.exp(-dt / 0.5)                            # speed wanders over about half a second
        self.wander = k * self.wander + math.sqrt(1 - k * k) * self.noise * self.rng.normal()
        return self.SPEED[self.doing] * self.speed * max(0.0, 1.0 + self.wander)


@dataclass
class Place:
    s: float                  # m along the centreline from the entry
    angle: float              # round the bore, 0 = left wall, 90 deg = top
    distance: float           # m from the camera when it was seen
    ring: bool = False        # goes all the way round, so `angle` means nothing

    def describe(self):
        where = 'all round' if self.ring else clock(self.angle)
        return f'{1e3 * self.s:.0f} mm in, {where}'


class InspectSteering(ColonSteering):
    """Drives like ColonSteering, but can also stop, hold, back up and turn the nose.

    The pull is a velocity PI loop with gains matched to the few-gram capsule. The integral part
    slowly builds up the force that a fold or friction needs, and drops it once the tip moves.
    Braking is mostly left to friction: at the control rates a tracker allows, a stronger brake
    than mass / time step throws the capsule backwards.
    """

    MAX_AIM = math.radians(35.0)
    KV = 0.02                    # N s/m
    KI = 1.5                     # N/m: 15 mN more per second while stuck at a 10 mm/s target
    MAX_PULL = 0.035             # N
    STUCK_S = 2.5
    BACK_PULL = 0.010            # N, easing back before a retry

    # With the real motors (motors.py): how far ahead of the magnets the command may be, and how much
    # further than needed it is, because their loop is slow near its target.
    LEAD = math.radians(45.0)
    PUSH = 2.0
    # While a magnet is still this far from where the steering wants it, do not pull harder or call the
    # tip stuck, for at most WAIT_S at a time. Only with the real motors.
    CATCH_UP = math.radians(20.0)
    WAIT_S = 4.0
    SLOW = dict(STUCK_S=4.0, BACK_S=1.0, TRY_S=3.0, KI=0.8)    # with the real motors, instead of the values above and in ColonSteering

    HAND_FORCE = 0.10            # N, the most the hand brakes or pulls
    HOLD_BIAS = 0.006            # N, pull that keeps the body straight

    def __init__(self, sim, hand=None, **kw):
        super().__init__(sim, **kw)
        self.hand = hand
        if sim.motors:
            for name, value in self.SLOW.items():
                setattr(self, name, value)
        # What the four magnets can really pull with this tip magnet, and what a miss costs.
        self.MAX_PULL = min(self.MAX_PULL, 0.18 * abs(sim.moment))
        self.BACK_PULL = min(self.BACK_PULL, 0.4 * self.MAX_PULL)
        self.HOLD_BIAS = min(self.HOLD_BIAS, 0.5 * self.MAX_PULL)
        self.force_unit = min(0.006, 0.4 * self.MAX_PULL)
        self.cue = 'hold'
        self.waited, self.settled_at = 0.0, -math.inf       # time spent waiting for the magnets, and its end

    def reset(self):
        super().reset()
        p, _, d = self._pose()
        q = self.sim.to_head(p)
        ph, dph = self.sim.grid.phasors_at(q)
        if self._score(ph, dph, self.sim.magnet_angles[None], d, d, 0.0)[0] > 1.0:
            # The start angles point the field well off the tube, which would throw the tip out: search wider.
            rng = np.random.default_rng(0)
            ends = np.array([_solve(self.sim.grid, q, d, a, a, self.sim.moment, iters=30, field=self.field,
                                    pull=1e-9, w_field=1.0, w_force=1.0, w_smooth=0.0, force_dir=d)[1]
                             for a in rng.uniform(-math.pi, math.pi, (60, 4))])
            self.sim.reset(magnet_angles=ends[int(self._score(ph, dph, ends, d, d, 0.0).argmin())])
        if self.hand:
            m = self.sim.model
            kp = 200.0
            m.actuator_gainprm[0, 0], m.actuator_biasprm[0, 1] = kp, -kp
            m.actuator_forcelimited[0] = 1
            m.actuator_forcerange[0] = (-self.HAND_FORCE, 0.0)          # it can brake and pull, not push
            self.sim.insertion_target = self.sim.insertion
        self.ref_sign = 0
        self.family, self.search = None, np.random.default_rng(0)
        self.waited, self.settled_at = 0.0, -math.inf
        self.command = dict(heading=np.zeros(3), pull=0.0)

    def drive(self, speed, goal=None, aim=None, dt=0.05, tol=0.0025):
        """One control step. goal: arc length to settle at. aim: world direction for the nose."""
        sim, t = self.sim, self.sim.time
        p, s, d = self._pose()
        ref = speed
        if goal is not None:
            ref = 0.0 if abs(goal - s) < tol else float(np.clip(2.0 * (goal - s), -speed, speed))
            if 0 < abs(ref) < 0.004:
                ref = math.copysign(0.004, ref)
        sign = int(np.sign(ref))
        if sign != self.ref_sign:                       # new direction: forget the old progress
            self.ref_sign, self.history, self.stuck_at, self.level = sign, [], None, 0.0
        self.history = [h for h in self.history if h[0] >= t - self.STUCK_S] + [(t, s)]
        t0, s0 = self.history[0]
        waiting = self._waiting(dt)
        if waiting:
            self.settled_at = t
            if self.stuck_at is not None:
                self.stuck_at += dt
        if self.head == 'follow':
            sim.set_head_target(self.head_for(p, d))
        pitch, yaw, backing = self.pitch, 0.0, False
        if sign and self.stuck_at is None and t - max(t0, self.settled_at) > 0.95 * self.STUCK_S and sign * (s - s0) < 0.003:
            self.stuck_at, self.stuck_s = t, s
        if self.stuck_at is not None:
            k, phase = divmod(t - self.stuck_at, self.BACK_S + self.TRY_S)
            backing = phase < self.BACK_S
            pitch, yaw = np.radians(self.RETRIES[int(k) % len(self.RETRIES)])
            if sign * (s - self.stuck_s) > 0.006:
                self.stuck_at, self.history, self.level = None, [(t, s)], 0.0
        self.retrying = self.stuck_at is not None
        old = next(h for h in self.history if h[0] >= t - 0.11)
        v = (s - old[1]) / max(t - old[0], dt)
        gain = self.KI if not (waiting and sign * (ref - v) > 0) else 0.0      # it may always ease off
        self.level = float(np.clip(self.level + gain * (ref - v) * dt, min(sign, 0) * self.MAX_PULL,
                                   max(sign, 0) * self.MAX_PULL))
        pull = float(np.clip(self.level + self.KV * (ref - v), -self.MAX_PULL, self.MAX_PULL))
        if self.retrying:
            pull = sign * (-self.BACK_PULL if backing else self.MAX_PULL)
        if self.hand:
            if ref > 0:
                self.cue = 'let it slide' if ref > 0.6 * self.speed else 'let it slide slowly'
            else:
                self.cue = 'pull back' if ref < 0 else 'hold'
            if backing:
                self.cue = 'pull back' if sign > 0 else 'let it slide slowly'
            rate = self.hand(t, self.cue, dt)
            sim.insertion_target = float(np.clip(sim.insertion_target, sim.insertion - 0.004, sim.insertion + 0.004))
            sim.set_insertion_rate(rate)
            if not self.retrying:                       # the hand sets the speed, the magnets keep it straight
                pull = max(self.HOLD_BIAS if sign >= 0 else 0.0, self.level if sign > 0 else 0.0)
        side = np.cross(UP, d)
        if aim is not None and not self.retrying:
            h = self._limit(np.asarray(aim, float), d)
        else:
            h = math.cos(yaw) * d + math.sin(yaw) * side
            h = math.cos(pitch) * h + math.sin(pitch) * UP
        sim.set_magnet_targets(self._angles(p, h, d, pull))
        self.command = dict(heading=h, pull=pull)
        return s

    def _waiting(self, dt):
        """Are the magnets still on their way to the last command? Never with the flat drives."""
        sim = self.sim
        if not sim.motors or self.family is None or np.abs(self.family - sim.magnet_angles).max() < self.CATCH_UP:
            self.waited = 0.0
            return False
        self.waited += dt
        return self.waited < self.WAIT_S

    def _angles(self, p, h, d, pull):
        """Magnet angles for this step, judged also by what the tip feels on the way there.

        The drives are slow, and four angles have several solutions far apart. Jumping to the best
        one passes through fields that throw the capsule, so every candidate is scored along its
        path (each magnet may turn either way), and the magnets move along it together."""
        sim = self.sim
        q, h = sim.to_head(p), h / np.linalg.norm(h)
        ph, dph = sim.grid.phasors_at(q)
        cur = np.asarray(sim.magnet_angles, float)
        kw = dict(field=self.field, pull=pull + 1e-9, w_field=1.0, w_force=1.0, w_smooth=0.0, force_dir=d)

        def solve(start, iters):
            return _solve(sim.grid, q, h, start, cur, sim.moment, iters=iters, **kw)[1]
        ends = [solve(cur, 10)]
        if self.family is not None:
            ends.append(solve(self.family, 6))
        if self._score(ph, dph, np.array(ends), h, d, pull).min() > 1.0:       # both poor: search
            ends += [solve(self.search.uniform(-math.pi, math.pi, 4), 20) for _ in range(5)]
        ways = []
        for e in ends:
            turn = (e - cur + math.pi) % (2 * math.pi) - math.pi
            other = turn - np.sign(turn) * 2 * math.pi
            long_way = np.abs(turn) > math.radians(60)        # only then is going the other way round an option
            for mask in range(16):
                pick = np.array([(mask >> i) & 1 for i in range(4)], bool)
                if not np.any(pick & ~long_way):
                    ways.append(np.where(pick, other, turn))
        ways = np.array(ways)
        frac = np.linspace(0.0, 1.0, 9)[1:]
        path = cur + frac[None, :, None] * ways[:, None, :]
        cost = self._score(ph, dph, path.reshape(-1, 4), h, d, pull).reshape(len(ways), -1)
        speed, reach, push = sim.max_mag_speed, sim.max_mag_speed * (0.15 + sim.command_latency), 1.0
        if sim.motors:
            speed, reach, push = sim.motors.cruise(self.LEAD), self.LEAD, self.PUSH
        seconds = np.abs(ways).max(1) / speed
        total = cost[:, -1] + np.minimum(seconds, 1.0) * cost.mean(1) * 2.0 + 0.2 * seconds
        k = int(total.argmin())
        self.family = cur + ways[k]
        # Look 0.15 s ahead, so the drives keep moving but stay in step with each other.
        return cur + ways[k] * min(push, reach / max(np.abs(ways[k]).max(), 1e-9))

    def _score(self, ph, dph, angles, h, d, pull):
        """How wrong field and pull are at each row of angles: 1 = one force unit (6 mN or less) or 35 deg off."""
        w = np.stack([np.cos(angles), np.sin(angles), np.ones_like(angles)])
        b = np.einsum('tnm,tmc->nc', w, ph)
        g = np.einsum('tnm,tmcj->ncj', w, dph)
        size = np.linalg.norm(b, axis=1)
        u = b / np.maximum(size, 1e-9)[:, None]
        f = self.sim.moment * np.einsum('ncj,nc,j->n', g, u, d)
        off = np.arccos(np.clip(u @ h, -1.0, 1.0))
        weak = np.clip(0.5 - size / self.field, 0.0, None) * 4.0
        return ((f - pull) / self.force_unit) ** 2 + (off / math.radians(35.0)) ** 2 + weak ** 2

    def _limit(self, aim, d):
        ang = math.acos(float(np.clip(aim @ d, -1.0, 1.0)))
        if ang <= self.MAX_AIM:
            return aim
        n = aim - (aim @ d) * d
        n /= np.linalg.norm(n)
        return math.cos(self.MAX_AIM) * d + math.sin(self.MAX_AIM) * n


class ColonScene:
    CONTROL_HZ = 40.0

    def __init__(self, world: World, rng, lesions=None, kinds=KINDS, speed=0.010, pieces=1, view=None,
                 grid=None, medium='clear', shape=None):
        self.world, self.rng, self.medium = world, rng, medium
        solid = SHAPES[world.magnet_shape]
        cfg = inspection_config(magnet=world.magnet_mm, shell=world.tip_mm, friction=world.friction,
                                cable=world.string_mm, cable_modulus=world.string_modulus,
                                cable_density=world.string_density,
                                moment_scale=world.moment_scale * solid, pieces=pieces)
        cfg['tip']['magnet_density'] *= solid
        cfg['fluid'].update(viscosity=world.viscosity, density=world.density, piston=world.piston)
        cfg['feeder']['max_speed'] = 0.03
        cfg['magnets'].update(latency=world.latency, max_speed_deg=world.magnet_speed_deg,
                              motors=world.motors, motor_scale=world.motor_scale)
        if shape is not None:                              # another tube than Willow's phantom
            use_shape(cfg, shape)
        self.sim = YTubeSim(cfg, grid=grid)
        self.phantom = self.sim.info['phantom']
        self.total = self.phantom.route_line('colon')[1][-1]
        self.nose = 0.5 * cfg['tip']['shell_length'] - LENS_RECESS
        self.end = self.total - 0.020
        self.camera = TipCamera(self.sim, SIZE, SIZE, view or sample_view(rng, medium=medium), fast=True,
                                fog=medium != 'clear')
        self.camera.reach = REACH
        # The camera looks out through the tip, so the tip itself is never in its picture.
        self.camera.hide = np.append(self.camera.hide, [self.sim.model.geom(n).id for n in ('tip_shell', 'tip_magnet')])
        self.lesions = Lesions(self.sim)
        hand = Hand(world.hand_delay, world.hand_noise, speed, int(rng.integers(1 << 31))) \
            if world.hand else None
        self.steer = InspectSteering(self.sim, head='follow', speed=speed, hand=hand)
        self.steer.reset()
        if shape is not None:
            self._settle()
        self.lesions.place(rng, self.camera.view.wall_rgba[:3], lesions, kinds)
        self.locator = WallLocator(self.phantom, cfg['tip_camera'].get('fovy', 100.0))
        self.start = self.progress()
        self.hold_at = None

    # ------------------------------------------------------- scene interface
    @property
    def time(self):
        return self.sim.time

    def progress(self):
        return self.steer._pose()[1]

    def finished(self):
        return self.progress() >= self.end

    def explore(self, seconds):
        self.hold_at = None
        self._run(seconds, self.steer.speed)

    def approach(self, place, standoff, seconds):
        """Move so the camera is `standoff` before the place, nose towards it. True once there.

        The nose only turns for the last stretch: a tilted tip catches on the folds."""
        goal = float(np.clip(place.s - self.nose - standoff, self.start, self.end))
        before = self.progress()
        self._run(seconds, self.steer.speed, goal, self._aim(place) if abs(before - goal) < 0.010 else None)
        now = self.progress()
        self.hold_at = goal
        return abs(now - goal) < 0.005 and abs(now - before) < 0.010 * seconds

    def pause(self, at, seconds):
        """Stop at arc length `at` with the nose along the tube, easing back if the tip slid past."""
        self.hold_at = None
        self._run(seconds, 0.006, at, tol=0.003)

    def standoff(self, place):
        """How far in front of the place the camera is now, m."""
        return place.s - self.nose - self.progress()

    def hold(self, place, seconds, turn=(0.0, 0.0)):
        """Stay here with the nose towards the place, or turned away from it by (right, up) rad.
        turn=None: the nose along the tube, as while driving."""
        if self.hold_at is None or abs(self.progress() - self.hold_at) > 0.02:
            self.hold_at = self.progress()
        self._run(seconds, 0.006, self.hold_at, None if turn is None else self._aim(place, turn), tol=0.007)

    def see(self):
        """The picture from the tip camera now."""
        self.sim_forward()
        return self.camera.render(self.rng)

    def locate(self, det):
        rot, pos = self._camera_pose()
        s, angle, dist, _ = self.locator(det.u, det.v, pos, rot)
        return Place(s, angle, dist, det.kind == 'narrowing')

    def same_place(self, a, b):
        """Close enough to be one lesion while tracking it. The estimate gets worse with distance."""
        return self._near(a, b, 0.010, 70.0)

    def seen_before(self, place, known):
        """Is this a place already dealt with? Looser than same_place: a lesion seen from the other
        side, or partly behind a fold, shifts by a few mm and by up to a quarter turn."""
        return self._near(place, known, 0.015, 110.0)

    @staticmethod
    def _near(a, b, along, turn):
        if abs(a.s - b.s) > along + 0.25 * max(a.distance, b.distance):
            return False
        d = abs((a.angle - b.angle + math.pi) % (2 * math.pi) - math.pi)
        return a.ring or b.ring or d < math.radians(turn)

    def ahead(self, place):
        """How far the place is in front of the tip now, m."""
        return place.s - self.progress()

    def inspectable(self, place):
        """Not on the cut ends of the phantom, whose rims look like narrowings."""
        return 0.035 < place.s < self.total - 0.015

    def state(self):
        """Everything worth logging about the robot at this moment."""
        st = self.sim.tip_state()
        rot, _ = self._camera_pose()
        return dict(tip_pos=st.position, tip_axis=st.axis, camera_axes=rot.flatten(), progress=self.progress(),
                    head=self.sim.head, magnet_command=self.sim.magnet_targets, magnet_angles=self.sim.magnet_angles,
                    heading_command=self.steer.command['heading'], pull_command=self.steer.command['pull'],
                    retrying=self.steer.retrying, hand_cue=self.steer.cue,
                    string_in=self.sim.insertion)

    def settings(self):
        v = self.camera.view
        return dict(asdict(self.world), led=v.led_intensity, noise=v.noise_std, medium=self.medium,
                    sight_mm=1e3 * v.fog_end if self.medium != 'clear' else None)

    def problem(self):
        """Reason to stop the run because the physics can no longer be trusted, or None."""
        from .colon_demo import cable_escape
        if any(w.number for w in self.sim.data.warning):
            return 'simulation became unstable'
        if cable_escape(self.sim) > 0.003:
            return 'simulation fault: the cable went through the wall'
        return None

    def cue(self):
        """What the person holding the string should do now."""
        return self.steer.cue if self.world.hand else ''

    def close(self):
        self.camera.close()
        self.sim.close()

    # ------------------------------------------------------- ground truth (scoring, simulated doctor)
    def truth_at(self, det, slack=10):
        """What is really under a detection in the current picture: index into lesions.items or None."""
        try:
            seg = self.camera.segmentation()
        except IndexError:
            return None
        y, x = int(det.v * SIZE), int(det.u * SIZE)
        patch = seg[max(0, y - slack):y + slack + 1, max(0, x - slack):x + slack + 1]
        n = self.lesions.in_view(patch)
        return int(np.argmax(n)) if len(n) and max(n) > 0 else None

    def true_depth(self, place):
        """Where a place the robot reports really is along the centreline, m."""
        return place.s

    def true_point(self, place):
        """Where to mark it in a video."""
        return self._target(place)

    # ------------------------------------------------------- inside
    def _settle(self, seconds=0.6):
        """Bring the magnets in slowly while the hand grips the string. Switching the whole field on at
        once can whip a tip that is not yet lined up back out of the entry."""
        sim, m = self.sim, self.sim.model
        full, grip = sim.moment, m.actuator_forcerange[0].copy()
        m.actuator_forcerange[0] = (-InspectSteering.HAND_FORCE, InspectSteering.HAND_FORCE)
        n = int(seconds * self.CONTROL_HZ)
        for i in range(n):
            sim.moment = full * (i + 1) / n
            sim.step(1.0 / self.CONTROL_HZ)
        sim.moment, m.actuator_forcerange[0] = full, grip
        sim.insertion_target = sim.insertion

    def _target(self, place):
        """World point to look at."""
        from .colon_lesions import wall_point
        if place.ring:
            return self.phantom.point_at('colon', place.s)[0]
        return wall_point(self.phantom, float(np.clip(place.s, 0, self.total)), place.angle)[0]

    def _aim(self, place, turn=(0.0, 0.0)):
        d = self._target(place) - self.sim.tip_state().position
        d /= np.linalg.norm(d)
        right = np.cross(d, UP)
        d = d + math.tan(turn[0]) * right / max(np.linalg.norm(right), 1e-6) + math.tan(turn[1]) * np.asarray(UP)
        return d / np.linalg.norm(d)

    def _camera_pose(self):
        d = self.sim.data
        return d.cam_xmat[self.camera.cam_id].reshape(3, 3).copy(), d.cam_xpos[self.camera.cam_id].copy()

    def sim_forward(self):
        import mujoco
        mujoco.mj_kinematics(self.sim.model, self.sim.data)
        mujoco.mj_camlight(self.sim.model, self.sim.data)

    def _run(self, seconds, speed, goal=None, aim=None, tol=0.0025):
        for _ in range(max(1, int(round(seconds * self.CONTROL_HZ)))):
            self.steer.drive(speed, goal, aim, 1.0 / self.CONTROL_HZ, tol)
            self.sim.step(1.0 / self.CONTROL_HZ)
