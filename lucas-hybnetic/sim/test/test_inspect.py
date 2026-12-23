"""The inspection loop on a toy scene, the doctor's replies, and pixel -> wall position."""
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('MUJOCO_GL', 'egl')

from hybnetic_sim.colon_lesions import WallLocator, wall_point  # noqa: E402
from hybnetic_sim.colon_scene import Place  # noqa: E402
from hybnetic_sim.doctor import parse_instruction, parse_reply  # noqa: E402
from hybnetic_sim.inspect_loop import Finding, InspectConfig, Inspector, score  # noqa: E402
from hybnetic_sim.phantom import make_phantom  # noqa: E402
from hybnetic_sim.spotter import KINDS, Detection, cell_targets, decode, inspection_config  # noqa: E402


@pytest.mark.parametrize('text, action, kind', [
    ('Yes, record it.', 'confirm', None), ('Correct.', 'confirm', None),
    ("yes but it's a polyp", 'confirm', 'bump'), ("No, that's a rough patch", 'confirm', 'rough'),
    ('Not a raised bump, it is a narrowing.', 'confirm', 'narrowing'),
    ('No that is just a fold', 'reject', None), ("No, it's not a bump", 'reject', None),
    ('Ignore it, a red stain.', 'reject', None), ("I can't tell from here, move closer.", 'closer', None),
    ('back up a bit, too close', 'further', None), ('Stop the exam', 'stop', None),
    ("don't stop, yes it's a bump", 'confirm', 'bump'), ('hmm', 'unclear', None),
    ("that's not a stain", 'unclear', None), ('that is not normal', 'unclear', None)])
def test_doctor_replies(text, action, kind):
    r = parse_reply(text)
    assert (r.action, r.kind) == (action, kind)


def test_instruction_picks_lesion_kinds():
    assert parse_instruction('only look for polyps please') == ('bump',)
    assert parse_instruction('look for strictures and ulcers, not bumps') == ('rough', 'narrowing')
    assert parse_instruction('') == ('bump', 'rough', 'narrowing')
    assert parse_instruction('look for bleeding or a tumour') == ('bleeding', 'mass')


class ToyScene:
    """A straight line with things on it. The spotter sees whatever is up to 40 mm ahead."""

    def __init__(self, items):
        self.lesions = SimpleNamespace(items=[dict(kind=k, s=s) for k, s in items])
        self.s, self.time, self.min_gap, self.pauses = 0.0, 0.0, {}, 0

    def progress(self): return self.s
    def finished(self): return self.s >= 0.25
    def explore(self, dt): self.s, self.time = self.s + 0.01 * dt, self.time + dt
    def hold(self, place, dt, turn=(0.0, 0.0)): self.time, self.turn = self.time + dt, turn
    def standoff(self, place): return place.s - self.s
    def pause(self, at, dt): self.s, self.time, self.pauses = at, self.time + dt, self.pauses + 1
    def see(self): return np.zeros((4, 4, 3), np.uint8)
    def state(self): return dict(progress=self.s)
    def problem(self): return None
    def locate(self, det): return Place(self.s + det.u, 0.0, det.u)
    def same_place(self, a, b): return abs(a.s - b.s) < 0.01
    def seen_before(self, a, b): return self.same_place(a, b)
    def inspectable(self, place): return True
    def ahead(self, place): return place.s - self.s
    def truth_at(self, det, slack=10):
        if det.kind:
            return int(det.v)
        near = [i for i, o in enumerate(self.lesions.items) if 0 < o['s'] - self.s < 0.04]   # whole view
        return near[0] if near else None

    def approach(self, place, standoff, dt):
        self.time += dt
        goal = place.s - standoff
        self.s += float(np.clip(goal - self.s, -0.01 * dt, 0.01 * dt))
        return abs(self.s - goal) < 1e-6

    def detect(self, image, threshold):
        return [Detection(o['kind'], 0.9, o['s'] - self.s, i, 0.01) for i, o in enumerate(self.lesions.items)
                if 0 < o['s'] - self.s < 0.04]


class Script:
    delay = 0.5

    def __init__(self, *replies): self.replies, self.asked = list(replies), []

    def answer(self, question, image, robot_kind, truth, attempt):
        self.asked.append(robot_kind)
        return self.replies.pop(0)


def _run(items, replies, instruction='', **cfg):
    scene, doctor = ToyScene(items), Script(*replies)
    ins = Inspector(scene, scene, doctor, InspectConfig(**cfg), instruction)
    ins.run()
    return ins, doctor


def test_loop_asks_once_per_lesion_and_carries_on():
    ins, doc = _run([('bump', 0.08), ('narrowing', 0.18)], ['Yes.', "No, that's a rough patch"])
    assert ins.outcome == 'reached the end'
    assert doc.asked == ['bump', 'narrowing']
    assert [(f.status, f.kind) for f in ins.findings] == [('confirmed', 'bump'), ('confirmed', 'rough')]
    s = score(ins)
    assert (s['lesions'], s['reported'], s['named_right_by_robot'], s['duplicates']) == (2, 2, 2, 0)
    # First seen from far away, last looked at from close by.
    assert ins.findings[0].spotted_from > 0.03 and ins.findings[0].closest < 0.02


def test_move_closer_then_ask_again():
    ins, doc = _run([('bump', 0.08)], ["I can't tell, move closer.", 'yes'])
    assert len(ins.findings) == 1 and len(ins.findings[0].dialogue) == 2
    assert ins.findings[0].closest < 0.0125


def test_unclear_answers_are_reported_as_open_not_guessed():
    ins, _ = _run([('bump', 0.08)], ['hmm'] * 3)
    assert ins.findings[0].status == 'unanswered' and ins.findings[0].kind is None
    assert ins.outcome == 'reached the end'


def test_doctor_can_stop_the_run():
    ins, _ = _run([('bump', 0.08), ('bump', 0.18)], ['stop'])
    assert ins.outcome == 'stopped by the doctor' and len(ins.findings) == 1


def test_only_the_requested_kind_is_followed_up():
    _, doc = _run([('rough', 0.08), ('bump', 0.18)], ['yes'], 'only look for polyps')
    assert doc.asked == ['bump']


def test_a_nearer_lesion_is_looked_at_first():
    class Hidden(ToyScene):                      # the rough patch is behind a fold until 20 mm away
        def detect(self, image, threshold):
            return [d for d in super().detect(image, threshold) if d.kind != 'rough' or d.u < 0.02]
    scene, doc = Hidden([('rough', 0.10), ('bump', 0.12)]), Script('yes', 'yes')
    ins = Inspector(scene, scene, doc, InspectConfig())
    ins.run()
    assert doc.asked == ['rough', 'bump'] and ins.outcome == 'reached the end'


def test_a_brief_flicker_is_dismissed_without_asking():
    class Flicker(ToyScene):                     # there for 3 frames, then gone
        def detect(self, image, threshold):
            return super().detect(image, threshold) if self.time < 4.25 else []
    scene, doc = Flicker([('bump', 0.08)]), Script()
    ins = Inspector(scene, scene, doc, InspectConfig())
    ins.run()
    assert [f.status for f in ins.findings] == ['dismissed'] and not doc.asked


def _seen_only(when, **cfg):
    class Shy(ToyScene):
        turn = (0.0, 0.0)

        def detect(self, image, threshold):
            return super().detect(image, threshold) if when(self) else []
    scene, doc = Shy([('bump', 0.10)]), Script('yes')
    ins = Inspector(scene, scene, doc, InspectConfig(**cfg))
    ins.run()
    assert ins.outcome == 'reached the end' and len(ins.findings) == 1
    return ins.findings[0], doc


def test_goes_back_to_where_it_was_seen_best():
    f, doc = _seen_only(lambda sc: 0.018 < 0.10 - sc.s < 0.023)       # hidden from the usual 15 mm
    assert f.status == 'confirmed' and f.how == 'best' and doc.asked == ['bump']


def test_stops_for_something_seen_in_a_single_frame():
    class Blink(ToyScene):                       # driving on, it is in view for one frame only
        def detect(self, image, threshold):
            return super().detect(image, threshold) if self.pauses or 0.0285 < 0.10 - self.s < 0.0295 else []
    for frames, asked in ((12, ['bump']), (0, [])):
        scene, doc = Blink([('bump', 0.10)]), Script('yes')
        Inspector(scene, scene, doc, InspectConfig(glance_frames=frames)).run()
        assert doc.asked == asked


def test_stops_only_briefly_and_not_again_and_again():
    class Specks(ToyScene):                      # a false alarm at one place, never there once it has stopped
        def explore(self, dt):
            super().explore(dt)
            self.driving = True

        def pause(self, at, dt):
            super().pause(at, dt)
            self.driving = False

        def detect(self, image, threshold):
            seen = 0 < 0.10 - self.s < 0.075 and self.driving and round(1000 * self.s) % 20 == 0
            return [Detection('bump', 0.9, 0.10 - self.s, 0, 0.01)] if seen else []
    scene = Specks([])
    scene.driving = False
    ins = Inspector(scene, scene, Script(), InspectConfig())
    ins.run()
    assert ins.outcome == 'reached the end' and not ins.findings and scene.pauses == 24


def test_looks_again_at_a_dismissed_place_only_when_it_is_seen_clearly():
    place = Place(0.10, 0.0, 0.02)
    for score, asked in ((0.9, ['bump']), (0.6, [])):
        scene, doc = ToyScene([('bump', 0.10)]), Script('yes')
        det = scene.detect
        scene.detect = lambda image, threshold: [Detection(d.kind, score, d.u, d.v, d.size) for d in det(image, threshold)]
        ins = Inspector(scene, scene, doc, InspectConfig())
        ins.findings = [Finding(place, '', 0.0, status='dismissed') for _ in range(2)]
        ins.run()
        assert doc.asked == asked


def test_does_not_ask_again_when_the_look_ends_on_a_settled_lesion():
    class Drifting(ToyScene):                    # after the first question, the lesion first seems 40 mm further on
        def locate(self, det):
            p = super().locate(det)
            if ins.findings and ins.phase in ('explore', 'glance'):
                p.s += 0.04
            return p

        def same_place(self, a, b): return abs(a.s - b.s) < 0.05

        def seen_before(self, a, b): return abs(a.s - b.s) < 0.01
    scene, doc = Drifting([('bump', 0.10)]), Script('yes', 'yes', 'yes')
    ins = Inspector(scene, scene, doc, InspectConfig())
    ins.run()
    assert ins.outcome == 'reached the end' and doc.asked == ['bump']


def test_turns_the_nose_when_going_back_is_not_enough():
    seen = lambda sc: (sc.turn and sc.turn[1] > 0) or (0.018 < 0.10 - sc.s < 0.040 and sc.time < 9.0)     # noqa: E731
    f, _ = _seen_only(seen)
    assert f.status == 'confirmed' and f.how == 'turn'


def test_asks_from_memory_only_when_the_view_on_the_way_was_convincing():
    early = lambda sc: sc.time < 8.0                                  # never to be seen again    # noqa: E731
    f, doc = _seen_only(early)
    assert f.status == 'confirmed' and f.how == 'memory' and 'on the way' in f.dialogue[0]['robot']
    f, doc = _seen_only(early, memory_frames=1000)
    assert f.status == 'dismissed' and not doc.asked


def test_lesion_hidden_by_fog_is_neither_positive_nor_negative():
    from hybnetic_sim.colon_lesions import HAZY
    from hybnetic_sim.spotter import cell_targets
    m = np.zeros((1, 128, 128), np.uint8)
    m[0, :8, :8], m[0, 64:72, 64:72] = HAZY, 1
    y, ok = cell_targets(m)
    assert not ok[0, 0, 0] and y[0, 0, 0] == 0 and ok[0, 8, 8] and y[0, 8, 8] == 1 and ok[0, 4, 4]


def test_wall_locator_recovers_a_wall_point():
    ph = make_phantom(inspection_config())
    loc = WallLocator(ph, 100.0)
    s0 = 0.12
    p, d, side, _ = ph._frame(loc.line, s0)
    up = np.array([0.0, 1.0, 0.0])
    right = np.cross(d, up)
    rot = np.column_stack([right, up, -d])
    for s, a in ((0.135, 0.3), (0.14, 2.0), (0.13, -1.2)):
        q = wall_point(ph, s, a)[0] - p
        x, y, z = rot.T @ q
        u, v = 0.5 + 0.5 * x / -z / loc.tan, 0.5 - 0.5 * y / -z / loc.tan
        s1, a1, dist, _ = loc(u, v, p, rot)
        assert s1 == pytest.approx(s, abs=0.003)
        assert math.cos(a1 - a) > math.cos(math.radians(6))
        assert dist == pytest.approx(np.linalg.norm(q), abs=0.0015)


def test_cells_and_decoding_agree_on_kind_and_place():
    m = np.zeros((1, 128, 128), np.uint8)
    m[0, 80:96, 24:40] = 1 + KINDS.index('rough')
    y, ok = cell_targets(m)
    assert (y[0, 10:12, 3:5] == 2).all() and (y > 0).sum() == 4 and ok.all()
    p = np.eye(5)[y[0]].transpose(2, 0, 1)
    d, = decode(p)
    assert d.kind == 'rough' and d.u == pytest.approx(0.25, abs=0.04) and d.v == pytest.approx(0.69, abs=0.04)


class KnownOnly:
    """The spotter: it never learned the held-out findings."""

    def __init__(self, scene): self.scene = scene

    def detect(self, image, threshold):
        return [d for d in self.scene.detect(image, threshold) if d.kind in ('bump', 'rough', 'narrowing', 'decoy')]


def _checked(items, instruction, replies, **fake):
    from hybnetic_sim.qwen_check import FakeChecker

    class ToyChecker(FakeChecker):
        def screen(self, image, kinds):
            self.calls += 1
            return [(d.kind, self.score) for d in scene.detect(image, 0.5) if d.kind in kinds and d.kind in self.screen_hits]

        def where(self, image, kind):              # points where the toy scene's lesion really is
            d = next(d for d in scene.detect(image, 0.5) if d.kind == kind)
            return d.u, d.v, self.score, 0.0

    scene = ToyScene(items)
    checker = ToyChecker(**fake)
    ins = Inspector(scene, KnownOnly(scene), Script(*replies), InspectConfig(), instruction, checker=checker)
    ins.run()
    return ins, checker


def test_checker_decides_the_second_look_and_its_time_counts():
    yes, c = _checked([('bump', 0.08)], '', ['Yes.'], score=0.9, kind='bump', seconds=0.0)
    assert [(f.status, f.robot_kind) for f in yes.findings] == [('confirmed', 'bump')] and c.calls
    slow, _ = _checked([('bump', 0.08)], '', ['Yes.'], score=0.9, kind='bump', seconds=2.0)
    assert slow.scene.time >= yes.scene.time + 1.9          # its thinking time is spent holding still
    # Checker says no: the loop falls back as it does for the spotter (here, asking from memory).
    no, _ = _checked([('bump', 0.08)], '', ['No, just a fold.'] * 3, score=0.1)
    assert no.findings and not any(f.status == 'confirmed' for f in no.findings)
    assert all(f.how != '15 mm' for f in no.findings)


def test_screen_finds_what_the_spotter_cannot_see():
    scene = ToyScene([('bleeding', 0.10)])
    blind = Inspector(scene, KnownOnly(scene), Script(), InspectConfig(), 'look for bleeding')
    blind.run()
    assert blind.unknown == ('bleeding',) and blind.findings == []
    ins, _ = _checked([('bleeding', 0.10)], 'look for bleeding', ['Yes, record it.'],
                      score=0.9, kind='bleeding', screen_hits=('bleeding',))
    assert [(f.status, f.robot_kind) for f in ins.findings] == [('confirmed', 'bleeding')]
    assert score(ins)['reported'] == 1
