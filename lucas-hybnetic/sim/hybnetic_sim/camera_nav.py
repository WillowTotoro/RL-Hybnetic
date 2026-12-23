"""Drive through the colon by the tip camera, without knowing the colon's shape.

    MUJOCO_GL=egl python -m hybnetic_sim.camera_nav --seed 3 --video runs/nav.mp4
    MUJOCO_GL=egl python -m hybnetic_sim.camera_nav --runs 20 --driver camera     # or map, blind

Each look: find the opening ahead (the trained opening_net.py, or opening.py), turn its image position into a direction, and let
the magnets pull that way. When a wall or fold hides the opening: pull the string back a little and
look; if that is not enough, look around with the nose; then go further back. After `max_tries` it
stops and asks a person.

Used from the simulator: the tip's position and axis, and the camera's roll. They stand in for
ultrasound and a roll sensor, and the magnets need them to pull the right way. Not used for driving:
the centreline, the wall, or how long the colon is. Distance is the robot's own odometer. It cannot
tell yet that it has reached the end; the scene's `finished` (true position) decides that.

`CameraColonScene` is a ColonScene whose `explore` drives by camera, so inspect_loop.Inspector can
use it unchanged. `approach` and `locate` there still place lesions with the known tube;
camera_scene.UnknownColonScene does that without it too.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .colon_demo import UP
from .colon_scene import ColonScene, InspectSteering, World
from .colon_shapes import random_shape
from .opening import Opening, OpeningFinder
from .opening_net import LearnedFinder
from .spotter import sample_view
from .tracking import Tracker, tracking_error


@dataclass
class NavConfig:
    look_hz: float = 10.0
    see: float = 0.35              # confidence that counts as seeing the opening
    turn: float = 0.35             # share of the way the heading moves to the opening per look
    way_back: float = math.radians(75.0)   # further than this off its last 20 mm of travel is not ahead
    stuck_after: float = 6.0       # s without moving although it "sees" the opening: do not trust the view
    lost_after: float = 0.6        # s without an opening before recovery starts
    back: float = 0.006            # m to pull back, times the number of tries
    glance: float = math.radians(30.0)
    glance_s: float = 0.6          # s per direction when looking around
    seen_again: int = 3            # looks in a row that end a recovery
    max_tries: int = 5


class CameraSteering(InspectSteering):
    """InspectSteering along a heading set from the camera instead of the known centreline.

    `s` is distance travelled along that heading, and `trail` is the path so far."""

    def __init__(self, sim, **kw):
        self.heading, self.s, self.last_p = None, 0.0, None
        self.trail = []                                   # [(s, position)]
        super().__init__(sim, **kw)
        self.phantom = None                               # the tube is not available to this driver
        self.search, self.command = np.random.default_rng(0), dict(heading=np.zeros(3), pull=0.0)

    def _pose(self):
        st = self.sim.known_tip()
        if self.heading is None:
            self.heading = self.entry = st.axis.copy()    # it starts lying along the entry
        if self.last_p is not None:
            self.s += float((st.position - self.last_p) @ self.heading)
        self.last_p = st.position.copy()
        if not self.trail or self.s > self.trail[-1][0] + 0.002:
            self.trail.append((self.s, self.last_p))
        return self.last_p, self.s, self.heading

    def turn_to(self, direction, share):
        h = (1 - share) * self.heading + share * direction
        self.heading = h / np.linalg.norm(h)

    def way_at(self, s, over=0.020):
        """Direction it really travelled over the `over` metres up to distance s. This is what tells
        ahead from back, because a wrong heading does not move the tip far. Before the start it came
        straight in; without that, settling sideways at the entry would look like the way."""
        def at(q):
            s0, p0 = self.trail[0]
            return p0 + (q - s0) * self.entry if q < s0 else min(self.trail, key=lambda t: abs(t[0] - q))[1]
        d = at(s) - at(s - over)
        n = np.linalg.norm(d)
        return d / n if n > 0.4 * over else self.entry

    def rejoin(self):
        """Take over again after another driver moved the tip."""
        st = self.sim.known_tip()
        if self.last_p is not None:
            self.s += float((st.position - self.last_p) @ self.heading)
        self.last_p, self.heading = st.position.copy(), st.axis.copy()
        restart(self)


def restart(steer):
    """Forget the speed history, so a driver can take over in the middle of a run."""
    steer.history, steer.level, steer.stuck_at, steer.ref_sign, steer.family = [], 0.0, None, 0, None
    steer._pose()                                         # a CameraSteering notes where it starts


class Navigator:
    """Follow the opening; recover when it is lost. Call tick() at look_hz.

    `robot` needs look() -> (image, camera rotation) and move(seconds, speed, goal, aim);
    `steer` is a CameraSteering."""

    def __init__(self, robot, steer, cfg=None, finder=None):
        self.robot, self.steer = robot, steer
        self.cfg, self.finder = cfg or NavConfig(), finder or OpeningFinder()
        self.mode = 'follow'                              # follow | pull back | look around | ask
        self.opening = Opening(0.5, 0.5, 0.0, 0.0)
        self.image = None
        self.recoveries = 0
        self.lost = self.tries = self.run = 0
        self.best = (0.0, None)
        self.lost_at, self.goal, self.clock = 0.0, 0.0, 0.0
        self.moved_s, self.still = steer.s, 0.0

    def tick(self):
        cfg, st, dt = self.cfg, self.steer, 1.0 / self.cfg.look_hz
        self.image, rot = self.robot.look()
        o = self.opening = self.finder.find(self.image)
        ray = self.finder.ray(o, rot)
        # A short tip can turn right round in the bore, and the way back looks like an opening too.
        ahead = ray @ st.way_at(st.s) > math.cos(cfg.way_back)
        seen = ahead and o.confidence >= cfg.see
        confidence = o.confidence if ahead else 0.0
        self.run = self.run + 1 if seen else 0
        if self.mode == 'ask':
            self.robot.move(dt, 0.006, st.s, None)
        elif self.mode == 'follow':
            if seen:
                self.lost, self.tries = 0, self.tries if self._behind() else 0
                st.turn_to(ray, cfg.turn * o.confidence)
            else:
                self.lost += 1
            if st.s > self.moved_s + 0.003:
                self.moved_s, self.still = st.s, 0.0
            self.still += dt
            if self.lost * dt > cfg.lost_after or self.still > cfg.stuck_after:
                self._pull_back()
                return self.mode
            self.robot.move(dt, st.speed * (1.0 if seen else 0.5), None, None)
        else:
            self._recover(ray, seen, confidence, dt)
        return self.mode

    # ------------------------------------------------------------- recovery
    def _behind(self):
        """Still short of where it got lost: keep counting tries for the same trouble."""
        return self.tries and self.steer.s < self.lost_at + 0.004

    def _pull_back(self):
        if self.tries >= self.cfg.max_tries:
            self.mode = 'ask'
            return
        if not self.tries:
            self.lost_at = self.steer.s
            self.recoveries += 1
        self.tries += 1
        self.mode, self.clock, self.run, self.best = 'pull back', 0.0, 0, (0.0, None)
        self.goal = max(self.steer.s - self.cfg.back * self.tries, 0.0)
        self.steer.heading = self.steer.way_at(self.goal).copy()

    def resume(self):
        """Drive on after standing still. What it noted before that no longer counts."""
        if self.mode != 'ask':
            self._follow()

    def _follow(self):
        self.mode, self.lost, self.moved_s, self.still = 'follow', 0, self.steer.s, 0.0

    def _recover(self, ray, seen, confidence, dt):
        cfg, st = self.cfg, self.steer
        if confidence > self.best[0]:
            self.best = (confidence, ray)
        if self.run >= cfg.seen_again:
            st.turn_to(ray, 0.7)
            self._follow()
            return
        self.clock += dt
        if self.mode == 'pull back':
            self.robot.move(dt, st.speed, self.goal, ray if seen else None)
            if abs(st.s - self.goal) < 0.0025 or self.clock > 4.0:
                self.mode, self.clock = 'look around', 0.0
            return
        k = int(self.clock / cfg.glance_s)
        if k >= 6:                                        # looked everywhere: take the best, or go further back
            if self.best[0] >= 0.5 * cfg.see:
                st.turn_to(self.best[1], 0.7)
                self._follow()
            else:
                self._pull_back()
            return
        side = np.cross(UP, st.heading)
        side /= max(np.linalg.norm(side), 1e-9)
        over = np.cross(st.heading, side)
        a = 2 * math.pi * k / 6
        off = math.sin(cfg.glance) * (math.cos(a) * side + math.sin(a) * over)
        self.robot.move(dt, 0.006, self.goal, ray if seen else math.cos(cfg.glance) * st.heading + off)


class BlindNavigator(Navigator):
    """For comparison: no camera, just on in the direction of the last 20 mm. The tube does the steering."""

    def tick(self):
        self.image, _ = self.robot.look()
        st = self.steer
        st.turn_to(st.way_at(st.s), self.cfg.turn)
        self.robot.move(1.0 / self.cfg.look_hz, self.steer.speed, None, None)
        self.opening = self.finder.find(self.image)
        return self.mode


class CameraColonScene(ColonScene):
    """ColonScene that explores by camera. fog=True really draws the cloudy or coloured medium."""

    def __init__(self, world, rng, nav=None, navigator=Navigator, fog=True, finder=None, tracking=None, **kw):
        super().__init__(world, rng, **kw)
        if tracking:                                       # (error of the tip position, m; of its direction, rad)
            self.sim.tracker = Tracker(self.sim, *tracking, seed=int(rng.spawn(1)[0].integers(1 << 31)))
        self.camera.fog = fog
        self.by_map = self.steer
        self.by_camera = CameraSteering(self.sim, head='follow', speed=self.by_map.speed, hand=self.by_map.hand)
        restart(self.by_camera)
        self.nav = navigator(self, self.by_camera, nav, finder)

    def _use(self, steer):
        if self.steer is not steer:
            self.steer = steer
            steer.rejoin() if steer is self.by_camera else restart(steer)

    # what the Navigator needs
    def look(self):
        image = self.see()
        return image, self._camera_pose()[0]

    def move(self, seconds, speed, goal, aim):
        self._run(seconds, speed, goal, aim)

    # scene interface
    def progress(self):
        p = self.sim.tip_state().position                 # true position, for scoring and the report
        return self.phantom.project('colon', p)[0]

    def explore(self, seconds):
        self.hold_at = None
        self._use(self.by_camera)
        for _ in range(max(1, int(round(seconds * self.nav.cfg.look_hz)))):
            self.nav.tick()

    def approach(self, place, standoff, seconds):
        self._use(self.by_map)
        return super().approach(place, standoff, seconds)

    def hold(self, place, seconds, **kw):
        self._use(self.by_map)
        super().hold(place, seconds, **kw)

    def problem(self):
        return super().problem() or ('lost the way: asks a person' if self.nav.mode == 'ask' else None)


# ------------------------------------------------------------------ runs
# Colour of the light that comes back from the fluid itself, for a brightness of 1. Guesses, not measured.
FLUIDS = dict(clear=None, dark=None, milky=(1.0, 0.95, 0.88), bloody=(1.0, 0.30, 0.22))


def fluid_view(rng, fluid='clear', sight=None):
    """Random wall colour and light, seen through `fluid`. Clear and dark fluid send almost no light back."""
    view = sample_view(rng, 0.0)
    if sight:
        view.fog_start, view.fog_end = 0.2 * sight, sight
    if FLUIDS[fluid]:
        view.fog_rgb = tuple(rng.uniform(0.25, 0.5) * np.array(FLUIDS[fluid]))
    return view


def run_one(seed, driver='camera', vary=True, fluid='clear', sight=None, unseen=False, winding=False, lesions=None,
            seconds=150.0, video=None, nav=None, finder='net', tracking=None):
    """One pass. Everything except `driver` is the same for the same seed.

    fluid: a key of FLUIDS. sight: how far the camera sees through it, m (None: 8-20 cm).
    unseen: a random colon shape, one per seed, instead of the phantom.
    winding: a harder one, with only sharp bends to and fro.
    finder: 'net' (opening_net, trained) or 'cues' (opening, hand-written).
    tracking: error of the tip's position (m) and direction (rad) as the robot knows it; None: exact. Not for 'map'."""
    rng = np.random.default_rng(seed)
    world = World.sample(rng) if vary else World()
    view = fluid_view(np.random.default_rng([seed, 5]), fluid, sight)
    shape = random_shape(seed, winding=winding) if unseen or winding else None
    if driver == 'map':
        scene = ColonScene(world, rng, lesions=lesions, view=view, shape=shape, medium=fluid)
    else:
        scene = CameraColonScene(world, rng, nav, dict(camera=Navigator, blind=BlindNavigator)[driver],
                                 lesions=lesions, view=view, shape=shape, medium=fluid,
                                 finder=LearnedFinder() if finder == 'net' else None, tracking=tracking)
    rec, why, reach, best_t, off, modes = None, 'time limit', 0.0, 0.0, [], {}
    if video:
        from .nav_video import NavVideo
        rec = NavVideo(video, scene)
    try:
        while scene.time < seconds:
            scene.explore(0.1)
            s = scene.progress()
            if driver != 'map':
                modes[scene.nav.mode] = modes.get(scene.nav.mode, 0) + 1
                ahead = scene.phantom.point_at('colon', min(s + scene.nose, scene.total))[1]
                off.append(math.degrees(math.acos(np.clip(ahead @ scene.by_camera.heading, -1, 1))))
            if rec:
                rec(scene)
            if scene.phantom.project('colon', scene.sim.tip_state().position)[1] > scene.phantom.r_in:
                why = 'left the tube'
                break
            if s > reach + 0.002:
                reach, best_t = s, scene.time
            why = scene.problem() or why
            if scene.finished():
                why = 'reached the end'
            elif scene.time - best_t > 25.0:
                why = 'stuck'
            if why != 'time limit':
                break
    finally:
        if rec:
            rec.finish(why)
        scene.close()
    out = dict(seed=seed, driver=driver, outcome=why, reached_mm=round(1e3 * reach, 1),
               tube_mm=round(1e3 * scene.total, 1), seconds=round(scene.time, 1),
               magnet=f'{world.magnet_shape} {world.magnet_mm[0]:.1f}x{world.magnet_mm[1]:.1f}',
               friction=round(world.friction, 2), **(shape.describe() if shape else {}))
    if driver != 'map':
        out.update(heading_error_deg=round(float(np.median(off)), 1), recoveries=scene.nav.recoveries,
                   modes=modes, odometer_mm=round(1e3 * scene.by_camera.s, 1))
    return out


def summarise(rows):
    good = [r for r in rows if 'error' not in r]
    faults = [r for r in good if r['outcome'].startswith('simulation')]
    return dict(runs=len(rows), crashed=len(rows) - len(good), simulation_faults=len(faults),
                reached_end=sum(r['outcome'] == 'reached the end' for r in good),
                outcomes={o: sum(r['outcome'] == o for r in good) for o in sorted({r['outcome'] for r in good})},
                reached_mm_median=round(float(np.median([r['reached_mm'] for r in good])), 1) if good else None,
                seconds_median=round(float(np.median([r['seconds'] for r in good])), 1) if good else None)


def _job(a):
    try:
        return run_one(**a)
    except Exception as e:                                # one broken run must not lose the others
        return dict(seed=a['seed'], driver=a['driver'], error=repr(e))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--driver', choices=('camera', 'map', 'blind'), default='camera')
    ap.add_argument('--seed', type=int, default=0, help='first seed')
    ap.add_argument('--runs', type=int, default=1)
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--unseen', action='store_true', help='a random colon shape for each seed, not the phantom')
    ap.add_argument('--winding', action='store_true', help='a random shape with only sharp bends to and fro')
    ap.add_argument('--finder', choices=('net', 'cues'), default='net', help='how it finds the way ahead in a picture')
    ap.add_argument('--fluid', choices=FLUIDS, default='clear')
    ap.add_argument('--sight', type=float, help='mm the camera sees through the fluid (default 80-200)')
    ap.add_argument('--track-error', type=float, nargs=2, metavar=('MM', 'DEG'), help='error of the tip position and direction')
    ap.add_argument('--nominal', action='store_true', help='nominal friction, string and fluid, no variation')
    ap.add_argument('--seconds', type=float, default=150.0)
    ap.add_argument('--video')
    ap.add_argument('--out', help='write the rows and the summary here (json)')
    a = ap.parse_args()
    kw = dict(driver=a.driver, vary=not a.nominal, sight=a.sight and a.sight / 1e3, fluid=a.fluid, unseen=a.unseen,
              winding=a.winding, finder=a.finder, seconds=a.seconds, tracking=tracking_error(a.track_error))
    if a.runs == 1:
        print(json.dumps(run_one(a.seed, video=a.video, **kw), indent=1))
        return
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for f in as_completed([pool.submit(_job, dict(seed=s, **kw)) for s in range(a.seed, a.seed + a.runs)]):
            rows.append(f.result())
            print(json.dumps(rows[-1]), flush=True)
    rows.sort(key=lambda r: r['seed'])
    res = dict(settings=kw, summary=summarise(rows), runs=rows)
    print(json.dumps(res['summary'], indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
