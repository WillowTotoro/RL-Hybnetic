"""The full inspection loop: drive, spot, move closer, look again, ask the doctor, carry on, report.

    MUJOCO_GL=egl python -m hybnetic_sim.inspect_loop --seed 3 --out runs/inspect --video
    MUJOCO_GL=egl python -m hybnetic_sim.inspect_loop --seed 3 --doctor ask          # you are the doctor
    python -m hybnetic_sim.inspect_loop --look-for "only look for polyps please"

The Inspector below knows nothing about tubes or magnets. It works on a scene with explore,
pause, approach, hold, standoff, see, locate, same_place, seen_before, inspectable, ahead, progress,
finished, state and problem (see colon_scene), a spotter with detect(image), and a doctor with answer(...).

Every run folder gets report.md, report.json, the pictures shown to the doctor, and flight.npz: each
camera frame with the time, tip pose, magnet command, phase and instruction of the same moment.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .colon_lesions import FINDINGS, NAMES
from .doctor import ConsoleDoctor, SimDoctor, parse_instruction, parse_reply
from .spotter import Detection
from .tracking import tracking_error


@dataclass
class InspectConfig:
    look_hz: float = 10.0
    spot_score: float = 0.5          # one frame: worth remembering
    spot_hits: int = 2               # frames that must agree before turning towards it
    # Something in a single frame: stop there and look for this many frames before going on.
    glance_frames: int = 12          # 0 = do not stop
    glance_enough: int = 5           # sightings that end the stop early
    max_glances: int = 2             # at the same place
    confirm_score: float = 0.6       # mean over the second look
    look_frames: int = 8
    settle_frames: int = 6           # wait for the hand to stop before those
    # m from camera to lesion for the second look. If it shows nothing: go back to where the lesion
    # was seen best on the way ('best'), turn the nose there, then closer (behind a fold), then back.
    standoffs: tuple = (0.015, 'best', 0.008, 0.024)
    # None = nose along the tube, as it was when the lesion was seen.
    turns: tuple = (None, (0.26, 0.0), (-0.26, 0.0), (0.0, 0.26), (0.0, -0.26))   # rad, right and up
    # Turning, looking from further back, and showing the doctor the best picture from the way are
    # only for places seen this often and this clearly on the way. False alarms rarely are.
    memory_frames: int = 4
    memory_score: float = 0.8
    place_seconds: float = 35.0      # after this long at one place, take no further position
    max_dismissals: int = 2          # a place dismissed once gets another chance if it is seen again
    max_reopened: int = 4            # and more chances if it is then seen often and clearly
    closer_step: float = 0.005
    nearer_by: float = 0.015         # m; something this much nearer than the target is looked at first
    approach_timeout: float = 15.0
    max_questions: int = 3
    max_seconds: float = 240.0
    # With a checker (Qwen): every this many frames while driving, ask it about findings the spotter
    # was never taught. 5 at 10 Hz = twice a second.
    screen_every: int = 5


@dataclass
class Track:
    """Something seen in one or more frames, not yet looked at."""
    place: object
    first: float                     # time
    distance: float                  # m, when first seen
    last: float = 0.0
    seen: list = field(default_factory=list)     # (kind, score) of every frame that showed it
    best: dict | None = None
    dismissed: int = 0               # how often this place was dismissed before


@dataclass
class Finding:
    place: object
    robot_kind: str
    score: float
    status: str = 'unanswered'       # confirmed | rejected | unanswered | dismissed
    kind: str | None = None
    dialogue: list = field(default_factory=list)
    spotted_at: float = 0.0
    spotted_from: float = 0.0        # m, distance when first spotted
    closest: float = 0.0             # m, distance at the last look
    time: float = 0.0
    picture: np.ndarray | None = None
    truth: int | None = None         # index into the scene's true lesions, for scoring only
    seen: list = field(default_factory=list)     # (kind, score) of every frame that showed it on the way
    best: dict | None = None         # the best of those views
    how: str = ''                    # which look settled it: a standoff in mm, 'best', 'turn' or 'memory'
    spotter_score: float | None = None   # with a checker: the spotter's own mean over the same frames


class Stop(Exception):
    pass


class Inspector:
    def __init__(self, scene, spotter, doctor, cfg=None, instruction='', on_frame=None, checker=None):
        self.scene, self.spotter, self.doctor = scene, spotter, doctor
        self.checker = checker               # None: the spotter's votes decide the second look
        self.cfg = cfg or InspectConfig()
        self.instruction = instruction
        self.kinds = parse_instruction(instruction)
        self.on_frame = on_frame
        self.findings: list[Finding] = []
        self.tracks: list[Track] = []
        self.glanced = []                      # places it stopped for
        self.phase, self.caption = 'explore', ''
        self.log = []
        self.image, self.dets = None, []
        self.outcome = None
        self.ticks = 0
        self.unknown = tuple(k for k in self.kinds if k not in FINDINGS)   # only a checker can see these

    # ------------------------------------------------------------- one tick
    def _look(self):
        self.image = self.scene.see()
        self.dets = [d for d in self.spotter.detect(self.image, self.cfg.spot_score)]
        self.ticks += 1
        if (self.checker and self.unknown and self.phase in ('explore', 'glance')
                and self.ticks % self.cfg.screen_every == 1):
            self.dets += self._screen()
        best = next((d for d in self.dets if d.kind in self.kinds), None)
        self.log.append(dict(image=self.image, t=self.scene.time, phase=self.phase,
                             detection=[best.score, best.u, best.v] if best else [0.0, 0.0, 0.0],
                             detection_kind=best.kind if best else '', **self.scene.state()))
        if self.on_frame:
            self.on_frame(self)
        why = self.scene.problem()
        if why:
            raise Stop(why)
        if self.scene.time > self.cfg.max_seconds:
            raise Stop('time limit')
        return self.dets

    def _screen(self):
        """Ask the checker about findings the spotter never learned. On a yes, pause and ask again
        about each quarter of a fresh picture, to point at it: the image centre lands on a far wall."""
        out = []
        for kind, s in self.checker.screen(self.image, self.unknown):
            at = self.scene.progress()
            self.scene.pause(at, self.dt)
            u, v, q, seconds = self.checker.where(self.scene.see(), kind)
            for _ in range(int(round(seconds * self.cfg.look_hz))):      # its time, standing still
                self.scene.pause(at, self.dt)
            if q >= getattr(self.checker, 'screen_score', self.cfg.spot_score):
                out.append(Detection(kind, max(min(s, q), self.cfg.spot_score), u, v, 0.05))
        return out

    @property
    def dt(self):
        return 1.0 / self.cfg.look_hz

    # ------------------------------------------------------------- the loop
    def run(self):
        try:
            self._look()
            while not self.scene.finished():
                self.phase, self.caption = 'explore', ''
                self.scene.explore(self.dt)
                track = self._spot(self._look()) or self._glance()
                while track:
                    track = self._inspect(track)
            self.outcome = 'reached the end'
        except Stop as e:
            self.outcome = str(e)
        self.phase = 'done'
        return self.findings

    def _spot(self, dets, target=None, wait=False):
        """Remember what is seen, and return a new place once it was seen often enough. With a
        target, only places clearly nearer than that count. wait: only remember."""
        now = self.scene.time
        self.tracks = [t for t in self.tracks if now - t.last < 1.5]
        for d in dets:
            if d.kind not in self.kinds:
                continue
            place = self.scene.locate(d)
            if not self.scene.inspectable(place):
                continue
            if target and (self.scene.same_place(place, target) or
                           self.scene.ahead(place) > self.scene.ahead(target) - self.cfg.nearer_by):
                continue
            known = [f for f in self.findings if self.scene.seen_before(place, f.place)]
            if any(f.status != 'dismissed' for f in known) or len(known) >= self.cfg.max_reopened:
                continue
            for t in self.tracks:
                if self.scene.same_place(place, t.place):
                    if place.distance <= t.place.distance:
                        t.place = place
                    break
            else:
                t = Track(place, now, place.distance)
                self.tracks.append(t)
            t.last, t.dismissed = now, len(known)
            self._keep_view(t, d, place)
        return None if wait else self._ready()

    def _ready(self):
        ready = [t for t in self.tracks if len(t.seen) >= self.cfg.spot_hits and
                 (t.dismissed < self.cfg.max_dismissals or self._convincing(t))]
        if not ready:
            return None
        self.tracks = []
        return min(ready, key=lambda t: t.place.distance)

    def _glance(self):
        """Something new in this one frame: stop where it was seen and look before driving on."""
        def often(place):
            return sum(self.scene.same_place(place, g) for g in self.glanced) >= self.cfg.max_glances
        new = [t for t in self.tracks if t.last == self.scene.time and t.dismissed < self.cfg.max_dismissals
               and not often(t.place)]
        if not self.cfg.glance_frames or not new:
            return None
        t = min(new, key=lambda t: t.place.distance)
        self.glanced.append(t.place)
        self.phase, self.caption = 'glance', f'Something {t.place.describe()}. Stopping to look.'
        at = self.scene.progress()
        for _ in range(self.cfg.glance_frames):
            self.scene.pause(at, self.dt)
            self._spot(self._look(), wait=True)
            if len(t.seen) >= self.cfg.glance_enough:
                break
        return self._ready()

    def _inspect(self, track):
        """Go and look at one place. Returns a nearer place if one turned up on the way there; the
        first is then left for later, and will be spotted again."""
        f = Finding(track.place, '', 0.0, spotted_at=track.first, spotted_from=track.distance,
                    seen=list(track.seen), best=track.best)
        t0 = self.scene.time
        for k, step in enumerate(self.cfg.standoffs):
            standoff = step
            if k and self.scene.time - t0 > self.cfg.place_seconds:
                continue
            if k and step == self.cfg.standoffs[-1] and self.cfg.turns and not self._convincing(f):
                continue
            if step == 'best':
                if f.best is None or f.best['score'] < self.cfg.confirm_score:
                    continue
                f.place, standoff = f.best['place'], f.best['standoff']
            f.place, nearer = self._approach(f.place, standoff, f)
            if nearer:
                return nearer
            f.how = step if step == 'best' else f'{1e3 * step:.0f} mm'
            if self._second_look(f) or (step == 'best' and self._convincing(f) and self._turn_and_look(f)):
                break
        else:
            standoff = self.cfg.standoffs[0]
            if not self._remember(f):
                f.status, f.time = 'dismissed', self.scene.time
                self.findings.append(f)
                return None
        # It set off for a new place but the look ended on one already settled, for example because the
        # tip got stuck on the way. Do not ask again; count the new place as looked at.
        if any(g.status != 'dismissed' and g.robot_kind == f.robot_kind and self.scene.seen_before(f.place, g.place)
               for g in self.findings):
            f.place, f.status, f.time = track.place, 'dismissed', self.scene.time
            self.findings.append(f)
            return None
        self.findings.append(f)
        self._ask(f, standoff)
        return None

    def _turn_and_look(self, f):
        """Same position, nose turned a little each way."""
        f.how = 'turn'
        return any(self._second_look(f, turn) for turn in self.cfg.turns)

    def _convincing(self, f):
        return len(f.seen) >= self.cfg.memory_frames and np.mean([s for _, s in f.seen]) >= self.cfg.memory_score

    def _remember(self, f):
        """Not to be seen again from anywhere. Use the best view from the way, if that was convincing."""
        if not self._convincing(f):
            return False
        kinds = [k for k, _ in f.seen]
        b = f.best
        f.robot_kind, f.score, f.how = max(set(kinds), key=kinds.count), float(np.mean([s for _, s in f.seen])), 'memory'
        f.place, f.picture, f.truth, f.closest = b['place'], b['picture'], b['truth'], b['place'].distance
        return True

    def _keep_view(self, f, det, place):
        """Note a frame that shows the place. The best one is sure and shows it large."""
        f.seen.append((det.kind, det.score))
        value = float(det.score * np.sqrt(det.size))
        if f.best is None or value > f.best['value']:
            f.best = dict(value=value, score=det.score, place=place, picture=self.image,
                          truth=self.scene.truth_at(det), standoff=self.scene.standoff(place))

    def _approach(self, place, standoff, f=None):
        self.phase, self.caption = 'approach', f'Possible lesion {place.describe()}. Moving closer.'
        t0 = self.scene.time
        while self.scene.time - t0 < self.cfg.approach_timeout:
            there = self.scene.approach(place, standoff, self.dt)
            dets = self._look()
            seen = self._matching(dets, place)
            if seen and f:
                self._keep_view(f, *seen)
            if seen and seen[1].distance <= place.distance:
                place = seen[1]                            # nearer view, better position
            nearer = self._spot(dets, place)
            if nearer:
                return place, nearer
            if there:
                break
        return place, None

    def _matching(self, dets, place):
        hits = [(d, self.scene.locate(d)) for d in dets if d.kind in self.kinds]
        hits = [h for h in hits if self.scene.same_place(h[1], place)]
        return max(hits, key=lambda h: h[0].score) if hits else None

    def _second_look(self, f, turn=(0.0, 0.0)):
        """Hold still, look at several frames, and average. True if it is still a lesion."""
        self.phase, self.caption = 'second look', f'Looking again {f.place.describe()}.'
        for _ in range(self.cfg.settle_frames):
            self.scene.hold(f.place, self.dt, turn)
            hit = self._matching(self._look(), f.place)
            if hit:                                        # too early to judge, but worth remembering
                self._keep_view(f, *hit)
        if self.checker:
            return self._checked_look(f, turn)
        votes, best = {}, None
        for _ in range(self.cfg.look_frames):
            self.scene.hold(f.place, self.dt, turn)
            hit = self._matching(self._look(), f.place)
            if hit:
                det, place = hit
                votes[det.kind] = votes.get(det.kind, 0.0) + det.score
                if best is None or det.score > best[0].score:
                    best = det, place, self.image
                    f.truth = self.scene.truth_at(det)
        f.score = sum(votes.values()) / self.cfg.look_frames
        if best is None or f.score < self.cfg.confirm_score:
            return False
        f.robot_kind = max(votes, key=votes.get)
        f.place, f.picture, f.closest = best[1], best[2], best[1].distance
        return True

    def _checked_look(self, f, turn):
        """The second look by the checker: it sees the held-still frames and the doctor's words."""
        from .spotter import SIZE
        frames, hits, truths = [], [], []
        for _ in range(self.cfg.look_frames):
            self.scene.hold(f.place, self.dt, turn)
            hit = self._matching(self._look(), f.place)
            frames.append(self.image)
            hits.append(hit)
            # Which lesion is really in view, for scoring only: under the detection, else the largest.
            centre = Detection('', 1.0, 0.5, 0.5, 0.0)
            truths.append(self.scene.truth_at(hit[0]) if hit else self.scene.truth_at(centre, slack=SIZE // 2))
        f.spotter_score = sum(h[0].score for h in hits if h) / self.cfg.look_frames
        kind, s, i, seconds = self.checker.check(frames, self.kinds, self.instruction)
        self.caption = f'Checked: {NAMES[kind]}, {s:.0%}.'
        self._wait(f.place, seconds)                       # its thinking time, holding still
        f.score = s
        if s < self.cfg.confirm_score:
            return False
        hit = hits[i] or next((h for h in hits if h), None)
        place = hit[1] if hit else f.place
        f.robot_kind, f.place, f.picture, f.closest, f.truth = kind, place, frames[i], place.distance, truths[i]
        return True

    def _ask(self, f, standoff):
        f.status = 'unanswered'
        for attempt in range(self.cfg.max_questions):
            what = f'{NAMES[f.robot_kind]} {f.place.describe()} ({f.score:.0%} sure)'
            question = f'I saw a {what} on the way, but I cannot see it from here. Is this picture right?' \
                if f.how == 'memory' else f'I see a {what}. Is that right?'
            self.phase, self.caption = 'ask doctor', f'Robot: {question}'
            truth = None if f.truth is None else self.scene.lesions.items[f.truth]['kind']
            text = self.doctor.answer(question, f.picture, f.robot_kind, truth, attempt)
            self._wait(f.place, 0.6 * self.doctor.delay)
            reply = parse_reply(text)
            f.dialogue.append(dict(t=round(self.scene.time, 2), robot=question, doctor=text, understood=reply.action,
                                   kind=reply.kind))
            self.caption = f'Doctor: {text}'
            self._wait(f.place, 0.4 * self.doctor.delay)
            f.time = self.scene.time
            if reply.action == 'confirm':
                f.status, f.kind = 'confirmed', reply.kind or f.robot_kind
                return
            if reply.action == 'reject':
                f.status = 'rejected'
                return
            if reply.action == 'stop':
                raise Stop('stopped by the doctor')
            if reply.action in ('closer', 'further'):
                step = self.cfg.closer_step * (1 if reply.action == 'further' else -1)
                standoff = float(np.clip(standoff + step, 0.004, 0.035))
                f.place, _ = self._approach(f.place, standoff)
                keep = f.picture, f.robot_kind, f.score, f.truth
                if self._second_look(f):
                    f.how = 'closer look'
                else:                                      # lost it: ask with the last good picture
                    f.picture, f.robot_kind, f.score, f.truth = keep

    def _wait(self, place, seconds):
        for _ in range(int(round(seconds * self.cfg.look_hz))):
            self.scene.hold(place, self.dt)
            self._look()


# ------------------------------------------------------------------ report, log, score
def score(inspector):
    """Compare the report with the simulator's truth."""
    items = inspector.scene.lesions.items
    real = [i for i, o in enumerate(items) if o['kind'] in inspector.kinds]
    confirmed = [f for f in inspector.findings if f.status == 'confirmed']
    hit = {f.truth for f in confirmed if f.truth in real}
    named = {f.truth for f in confirmed if f.truth in real and f.robot_kind == items[f.truth]['kind']}
    reach = max(r['progress'] for r in inspector.log)
    depth = getattr(inspector.scene, 'true_depth', lambda place: place.s)
    err = [abs(depth(f.place) - items[f.truth]['s']) for f in confirmed if f.truth is not None]
    asked = [f for f in inspector.findings if f.dialogue]
    # The sim's tube ends in an open rim, which looks like a narrowing. A colon has none, so count it apart.
    end = getattr(inspector.scene, 'total', np.inf)
    rim = [f for f in asked if f.truth is None and depth(f.place) > end - 0.020]
    return dict(outcome=inspector.outcome, finished=inspector.outcome == 'reached the end',
                lesions=len(real), reported=len(hit), named_right_by_robot=len(named),
                passed_unreported=sum(items[i]['s'] < reach and i not in hit for i in real),
                asked=len(asked), needless_questions=sum(f.truth not in real for f in asked) - len(rim),
                open_end_questions=len(rim),
                duplicates=len([f for f in confirmed if f.truth in real]) - len(hit),
                settled_by=[f.how for f in confirmed],
                dismissed=sum(f.status == 'dismissed' for f in inspector.findings),
                position_error_mm=[round(1e3 * e, 1) for e in err],
                spotted_from_mm=[round(1e3 * f.spotted_from, 1) for f in confirmed],
                closest_mm=[round(1e3 * f.closest, 1) for f in confirmed],
                reached_mm=round(1e3 * reach, 1), seconds=round(inspector.scene.time, 1))


def write_report(inspector, out, result=None):
    import imageio
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sc = inspector.scene
    rows, records = [], []
    for i, f in enumerate(inspector.findings, 1):
        pic = None
        if f.picture is not None:
            pic = f'finding_{i}.png'
            imageio.imwrite(out / pic, np.kron(f.picture, np.ones((3, 3, 1), np.uint8)))
        records.append(dict(number=i, status=f.status, kind=f.kind, robot_said=f.robot_kind or None,
                            robot_score=round(f.score, 3), position_mm=round(1e3 * f.place.s, 1),
                            where=f.place.describe(), time_s=round(f.time, 1),
                            spotted_from_mm=round(1e3 * f.spotted_from, 1), dialogue=f.dialogue, picture=pic,
                            settled_by=f.how, seen_frames=len(f.seen),
                            seen_score=round(float(np.mean([s for _, s in f.seen])), 3) if f.seen else 0.0,
                            truth=f.truth if f.truth is not None else (f.best or {}).get('truth'),
                            **({} if f.spotter_score is None else dict(spotter_score=round(f.spotter_score, 3)))))
    ok = [r for r in records if r['status'] == 'confirmed']
    for r in ok:
        said = ' / '.join(d['doctor'] for d in r['dialogue'])
        rows.append(f"| {r['number']} | {NAMES[r['kind']]} | {r['where']} | {NAMES[r['robot_said']]} "
                    f"({r['robot_score']:.0%}) | {said} | ![]({r['picture']}) |")
    reach = 1e3 * max(r['progress'] for r in inspector.log)
    text = ['# Inspection report', '',
            f"- Asked to look for: {', '.join(NAMES[k] for k in inspector.kinds)}"
            + (f' ("{inspector.instruction}")' if inspector.instruction else ''),
            f'- Inspected: {reach:.0f} of {1e3 * sc.total:.0f} mm in {sc.time:.0f} s. Ended: {inspector.outcome}.',
            f'- Confirmed by the doctor: {len(ok)}', '']
    if rows:
        text += ['| No. | Finding | Where | Robot said | Doctor said | Picture |', '|---|---|---|---|---|---|', *rows, '']
    for status, title in (('unanswered', 'No clear answer from the doctor: needs review'),
                          ('rejected', 'Doctor said no'), ('dismissed', 'Gone on the second look, not shown to the doctor')):
        some = [r for r in records if r['status'] == status]
        if some:
            text += [f'## {title}', ''] + [
                f"- {r['where']}" + (f": robot said {NAMES[r['robot_said']]}, doctor said \"{r['dialogue'][-1]['doctor']}\""
                                     if r['dialogue'] else '') for r in some] + ['']
    (out / 'report.md').write_text('\n'.join(text))
    (out / 'report.json').write_text(json.dumps(dict(instruction=inspector.instruction, outcome=inspector.outcome,
                                                     settings=sc.settings(), findings=records, score=result), indent=1))


def write_log(inspector, out):
    """flight.npz: one row per camera frame, everything on the same clock."""
    log = inspector.log
    arrays = {k: np.stack([np.asarray(r[k]) for r in log]) for k in log[0]}
    arrays = {k: a.astype(np.float32) if a.dtype == np.float64 else a for k, a in arrays.items()}
    arrays['t'] = np.array([r['t'] for r in log])
    np.savez_compressed(Path(out) / 'flight.npz', instruction=np.array(inspector.instruction),
                        looking_for=np.array(inspector.kinds), outcome=np.array(str(inspector.outcome)),
                        true_lesions=np.array(json.dumps([{k: o[k] for k in ('kind', 's', 'angle', 'size')}
                                                          for o in inspector.scene.lesions.items])),
                        settings=np.array(json.dumps(inspector.scene.settings())), **arrays)


def run_one(seed, out=None, look_for='', doctor='sim', vary=True, lesions=None, video=None, spotter=None,
            unsure=0.2, cfg=None, log=True, medium='clear', checker=None, kinds=None,
            driver='map', shape=None, tracking=None):
    """driver: 'map' knows the tube, 'camera' does not. shape: None (the phantom), 'random' or 'winding',
    another colon for every seed. tracking: error of the tip's position (m) and direction (rad) as the robot
    knows it, for the camera driver only; None: exact."""
    from .colon_scene import ColonScene, World
    from .spotter import Spotter
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    world = World.sample(rng) if vary else World()
    kw = dict(lesions=lesions, medium=medium, **({'kinds': kinds} if kinds else {}))
    if shape:
        from .colon_shapes import random_shape
        kw['shape'] = random_shape(seed, winding=shape == 'winding')
    if driver == 'camera':
        from .camera_scene import UnknownColonScene
        scene = UnknownColonScene(world, rng, tracking=tracking, **kw)
    else:
        scene = ColonScene(world, rng, **kw)
    if doctor == 'ask':
        doc = ConsoleDoctor(str(Path(out) / 'question.png'))
    else:
        doc = SimDoctor(np.random.default_rng(seed + 10_000), unsure)
    rec = None
    if video:
        from .inspect_video import InspectVideo
        rec = InspectVideo(video, scene)
    if spotter is None:                                   # the second one was trained on many colons, not one
        models = Path(__file__).resolve().parents[1] / 'models'
        spotter = Spotter(models / ('colon_spotter_any' if driver == 'camera' or shape else 'colon_spotter'))
    ins = Inspector(scene, spotter, doc, cfg, look_for, rec, checker)
    try:
        ins.run()
        res = dict(seed=seed, medium=medium, driver=driver, shape=shape, tracking=tracking, **score(ins),
                   moment_Am2=round(scene.sim.moment, 4),
                   **{k: round(v, 5) if isinstance(v, float) else v for k, v in asdict(world).items()})
        if rec:
            rec.finish(ins)
        if out:
            write_report(ins, out, res)
            if log:
                write_log(ins, out)
    finally:
        if rec:
            rec.out.close()
        scene.close()
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='runs/inspect')
    ap.add_argument('--look-for', default='', help='instruction in words; empty = every kind of lesion')
    ap.add_argument('--doctor', choices=('sim', 'ask'), default='sim')
    ap.add_argument('--lesions', type=int, help='how many to place, decoys included (default: random 2-4)')
    ap.add_argument('--nominal', action='store_true', help='nominal friction, cable and fluid, no variation')
    ap.add_argument('--medium', default='clear', choices=('clear', 'haze', 'fog', 'milky', 'mix'), help='what the fluid looks like')
    ap.add_argument('--driver', default='map', choices=('map', 'camera'), help='camera: does not know the tube')
    ap.add_argument('--shape', choices=('random', 'winding'), help='another colon for every seed, not the phantom')
    ap.add_argument('--track-error', type=float, nargs=2, metavar=('MM', 'DEG'),
                    help='error of the tip position and direction the robot goes by (camera driver only)')
    ap.add_argument('--video', action='store_true')
    ap.add_argument('--checker', choices=('spotter', 'qwen'), default='spotter', help='who decides the second look')
    ap.add_argument('--qwen-adapter', help='LoRA folder, e.g. runs/vlm_colon/adapter; none = Qwen as it comes')
    ap.add_argument('--qwen-mode', default='both', choices=('name', 'correct', 'both'))
    ap.add_argument('--kinds', nargs='+', help='lesion kinds to place, e.g. bump bleeding decoy (default: the known ones)')
    a = ap.parse_args()
    checker = None
    if a.checker == 'qwen':
        from .qwen_check import QwenChecker
        checker = QwenChecker(adapter=a.qwen_adapter, mode=a.qwen_mode)
    res = run_one(a.seed, a.out, a.look_for, a.doctor, not a.nominal, a.lesions,
                  str(Path(a.out) / 'run.mp4') if a.video else None, medium=a.medium, checker=checker,
                  kinds=tuple(a.kinds) if a.kinds else None, driver=a.driver, shape=a.shape,
                  tracking=tracking_error(a.track_error))
    print((Path(a.out) / 'report.md').read_text())
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
