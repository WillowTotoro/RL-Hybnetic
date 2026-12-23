"""The inspection loop in a colon whose shape nobody knows.

`UnknownColonScene` gives inspect_loop.Inspector everything it asks of a scene without using the
centreline, the walls, the bore or the length. What it goes by:

* the tip camera, for the way ahead (camera_nav) and for the lesions (spotter);
* the tip's position and direction and the camera's roll, from the simulator (ultrasound later);
* the path the tip took, to back up along and to measure how far in it is.

Where a lesion is. One picture gives a direction, not a distance. The first guess is where that
direction meets a tube of ordinary width (`BORE`) round the way ahead. Every further picture from
another position adds a direction, and the point nearest to all of them replaces the guess.

The true tube is still used by the simulated doctor, to score a run, to draw the video, and to end
the run at the far end (the robot cannot recognise the end by itself).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .camera_nav import CameraColonScene
from .colon_demo import UP
from .colon_scene import Place
from .opening_net import LearnedFinder

BORE = 0.012                      # m, assumed radius of a colon; the test shapes have 0.011-0.014
FARTHEST = 0.080                  # m, a lesion is never placed further away than this
AIM_ERROR = 0.08                  # rad, how well a detection gives the direction of a lesion
GUESS_ERROR = 0.4                 # share of the distance by which the first guess may be off


@dataclass
class SeenPlace(Place):
    """`s` is how far in along the robot's own path; `point` and `axis` are in the world."""
    point: np.ndarray = None
    axis: np.ndarray = None       # the way the tube ran there, as far as the robot could tell
    mark: object = None           # the Landmark it belongs to


@dataclass
class Landmark:
    """One thing on the wall, seen from several positions."""
    point: np.ndarray
    seen: float                   # time last seen
    rays: list = field(default_factory=list)      # [(camera position, direction, guessed distance)]

    def add(self, pos, ray, guess, most=30):
        if self.rays and np.linalg.norm(pos - self.rays[-1][0]) < 0.001:
            self.rays[-1] = (pos, ray, guess)              # nothing new to learn from the same position
        else:
            self.rays = self.rays[-most + 1:] + [(pos, ray, guess)]
        self.point = nearest_point(self.rays)


@dataclass
class Ring:
    """A narrowing: only how far in it is, because the spotter points now at one part of it, now at
    another. The mistake grows with the distance, so near views count most."""
    s: float
    seen: float
    views: list = field(default_factory=list)     # [(how far in, distance)]

    def add(self, s, distance, most=40):
        self.views = self.views[-most + 1:] + [(s, distance)]
        w = np.array([1.0 / max(d, 0.005) ** 4 for _, d in self.views])
        self.s = float(w @ [v for v, _ in self.views] / w.sum())


def nearest_point(rays):
    """The point that fits all directions, held near the guessed distances where they cannot tell."""
    c, d, g = (np.array(x) for x in zip(*rays))
    along = d[:, :, None] * d[:, None, :]
    across = np.eye(3) - along
    x = c[-1] + g[-1] * d[-1]
    for _ in range(3):                                     # a direction is worth more from nearby
        r = np.maximum(np.linalg.norm(x - c, axis=1), 0.005)
        # The guesses all share one mistake (the real width), so together they count as one.
        w = across / (AIM_ERROR * r)[:, None, None] ** 2 + along / (len(g) * (GUESS_ERROR * g) ** 2)[:, None, None]
        b = across / (AIM_ERROR * r)[:, None, None] ** 2 @ c[:, :, None] \
            + (along / (len(g) * (GUESS_ERROR * g) ** 2)[:, None, None]) @ (c + g[:, None] * d)[:, :, None]
        x = np.linalg.solve(w.sum(0), b.sum(0)[:, 0])
    return x


class UnknownColonScene(CameraColonScene):

    def __init__(self, world, rng, finder=None, **kw):
        super().__init__(world, rng, finder=finder or LearnedFinder(), **kw)
        self.steer = self.by_camera
        self.by_map = None                                 # the known tube is not available
        self.entry_depth, self.zero = self.start, self.steer.s      # the hand put the tip in this far
        self.landmarks, self.rings = [], []
        self.limit = None
        self.paused = None                                 # (what the loop calls this stop, own count there)
        self._frame = (None, [])

    # ------------------------------------------------------------- moving
    def move(self, seconds, speed, goal, aim):
        self._run(seconds, speed, self.limit if goal is None else goal, aim)

    def explore(self, seconds):
        if self.hold_at is not None or self.paused:        # it was standing still: nothing it noted then counts
            self.hold_at = self.paused = None
            self.nav.resume()
        super().explore(seconds)

    def approach(self, place, standoff, seconds):
        """Further in: follow the opening, but stop short. Back: along the way it came. The nose
        only turns for the last stretch: a tilted tip catches on the folds."""
        st = self.steer
        goal = max(st.s + self.standoff(place) - standoff, self.zero)
        before = st.s
        if goal > before + 0.010:
            self.limit = goal
            try:
                self.nav.tick()
            finally:
                self.limit = None
        else:
            if goal < before - 0.004:
                st.heading = st.way_at(before).copy()
            self._run(seconds, st.speed, goal, self._aim(place) if abs(goal - before) < 0.010 else None)
        self.hold_at = goal
        return abs(st.s - goal) < 0.005 and abs(st.s - before) < 0.010 * seconds

    def pause(self, at, seconds):
        """Stop here. `at` is the true depth, so it only serves to tell one stop from the next."""
        if self.paused is None or self.paused[0] != at:
            self.paused = at, self.steer.s
        self.hold_at = None
        self._run(seconds, 0.006, self.paused[1], tol=0.003)

    def standoff(self, place):
        _, pos = self._camera_pose()
        return float((place.point - pos) @ self.steer.heading)

    def hold(self, place, seconds, turn=(0.0, 0.0)):
        if self.hold_at is None or abs(self.steer.s - self.hold_at) > 0.02:
            self.hold_at = self.steer.s
        self._run(seconds, 0.006, self.hold_at, None if turn is None else self._aim(place, turn), tol=0.007)

    def _target(self, place):
        if place.ring:                                     # look through the middle of a narrowing
            _, pos = self._camera_pose()
            return pos + max(self.standoff(place), 0.005) * self.steer.heading
        return place.point

    # ------------------------------------------------------------- placing
    def locate(self, det):
        """Where a detection is. Asking twice about one picture gives the same answer."""
        now = self.time
        if self._frame[0] != now:
            self._frame = (now, [])
        for known, place in self._frame[1]:
            if known == det:
                return place
        rot, pos = self._camera_pose()
        ray, axis = self.locator.ray(det.u, det.v, rot), self.steer.heading.copy()
        off = max(math.sin(math.acos(float(np.clip(ray @ axis, -1, 1)))), 1e-3)
        guess, ring = min(BORE / off, FARTHEST), det.kind == 'narrowing'
        point = pos + guess * ray
        side, depth = np.cross(UP, axis), self.depth()
        if ring:
            s = depth + float((point - self.steer.last_p) @ axis)
            mark = min((m for m in self.rings if abs(m.s - s) < 0.010 + 0.6 * guess and not self._passed(m.s)),
                       key=lambda m: abs(m.s - s), default=None)
            if mark is None:
                mark = Ring(s, now)
                self.rings.append(mark)
            mark.add(s, guess)
            point = self.steer.last_p + (mark.s - depth) * axis
        else:
            mark = self._known(pos, ray, guess)
            if mark is None:
                mark = Landmark(point, now)
                self.landmarks.append(mark)
            mark.add(pos, ray, guess)
            point = mark.point.copy()
        mark.seen = now
        place = SeenPlace(depth + float((point - self.steer.last_p) @ axis), math.atan2(ray @ UP, ray @ side),
                          float(np.linalg.norm(point - pos)), ring, point, axis, mark)
        self._frame[1].append((det, place))
        return place

    def _known(self, pos, ray, guess):
        """The landmark this direction points at, if any."""
        best = None
        for m in self.landmarks:
            r = m.point - pos
            along, dist = float(r @ ray), float(np.linalg.norm(r))
            aside = math.sqrt(max(dist ** 2 - along ** 2, 0.0))
            if along > 0 and aside < 0.005 + 0.15 * dist and abs(along - guess) < 0.010 + 0.6 * max(dist, guess) \
                    and (best is None or aside < best[0]):
                best = aside, m
        return best and best[1]

    def _near_points(self, a, b, along, across):
        if a.mark is b.mark:
            return True
        far = max(a.distance, b.distance)
        d = a.point - b.point
        lengthwise = abs(float(d @ b.axis))
        return lengthwise < along + 0.35 * far and \
            (a.ring or b.ring or math.sqrt(max(d @ d - lengthwise ** 2, 0.0)) < across + 0.2 * far)

    def same_place(self, a, b):
        return self._near_points(a, b, 0.010, 0.008)

    def _passed(self, s):
        """The camera is beyond this depth, so what it sees now is something else."""
        return self.depth() + self.nose > s + 0.008

    def seen_before(self, place, known):
        return not self._passed(known.s) and self._near_points(place, known, 0.015, 0.014)

    def ahead(self, place):
        return place.s - self.depth()

    def depth(self):
        """How far in the tip is, by the robot's own count."""
        return self.entry_depth + self.steer.s - self.zero

    def inspectable(self, place):
        """Not at the entry, and not the rim of an open end, which looks like a narrowing."""
        return place.s > 0.035 and not (place.ring and self.nav.opening.exit > 0.0)

    # ------------------------------------------------------------- truth, for scoring and the video
    def true_depth(self, place):
        return self.phantom.project('colon', place.point)[0]

    def true_point(self, place):
        return place.point
