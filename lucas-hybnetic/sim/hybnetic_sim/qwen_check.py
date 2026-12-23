"""Qwen as the inspection loop's second look, and as a screen for findings the spotter was never taught.

The small spotter still finds candidates while driving. When the robot holds still in front of
one, `check` asks Qwen whether the frames show what the doctor asked for, by name, by appearance
or both, and returns the kind it believes in with P(yes). For a finding the spotter does not know
(bleeding, a cancer-like mass), `screen` asks Qwen about every few frames while driving; on a yes
the loop pauses and `where` asks about each quarter of the picture to point at it, so the robot
can approach and look again.

    MUJOCO_GL=egl python -m hybnetic_sim.inspect_loop --seed 3 --checker qwen \\
        --qwen-adapter runs/vlm_colon/adapter --look-for "look for bleeding" --kinds bleeding bump decoy

The comparison: the same seeds with the spotter's second look and with Qwen's, in clear fluid and
fog, plus runs where bleeding or a mass is placed and the instruction names it. One process, so
Qwen is loaded once; the spotter-only runs can also go through inspect_sweep with many workers.

    MUJOCO_GL=egl python -m hybnetic_sim.qwen_check --seeds 200-219 --media clear fog \\
        --adapter runs/vlm_colon/adapter --out runs/qwen_second_look

Qwen's own time is returned, so the loop can count it as time spent holding still.
"""
from __future__ import annotations

import time

import numpy as np

from .colon_lesions import FINDINGS, NAMES
from .vlm_colon import QwenColon, yes_no_question


class QwenChecker:
    """mode: 'name' (medical name), 'correct' (appearance only), 'both'. frames: how many of the
    held-still frames Qwen looks at (evenly spaced); their P(yes) is averaged per kind."""

    def __init__(self, model='Qwen/Qwen2.5-VL-7B-Instruct', adapter=None, upscale=448, mode='both',
                 frames=3, screen_score=0.5):
        self.q = QwenColon(model, upscale)
        if adapter:
            from peft import PeftModel
            self.q.model = PeftModel.from_pretrained(self.q.model, adapter)
            self.q.model.eval()
        self.mode, self.frames, self.screen_score, self.upscale = mode, frames, screen_score, upscale
        self.calls = 0

    def _question(self, kind):
        # 'correct' has no text for the decoy-like or known kinds beyond DESC; both cover all findings
        return yes_no_question(kind, self.mode)

    def check(self, frames, kinds, instruction=''):
        """frames: images held still in front of one place. Returns (kind, score, best_index, seconds)."""
        t0 = time.perf_counter()
        idx = np.unique(np.linspace(0, len(frames) - 1, min(self.frames, len(frames))).round().astype(int))
        p = np.array([[self.q.p_yes(frames[i], self._question(k)) for i in idx] for k in kinds])
        self.calls += p.size
        k = int(p.mean(1).argmax())
        return kinds[k], float(p[k].mean()), int(idx[p[k].argmax()]), time.perf_counter() - t0

    def screen(self, image, kinds):
        """[(kind, P(yes))] for the kinds Qwen says yes to, on the whole picture."""
        out = []
        for k in kinds:
            s = self.q.p_yes(image, self._question(k))
            self.calls += 1
            if s >= self.screen_score:
                out.append((k, float(s)))
        return out

    def where(self, image, kind):
        """Ask about each quarter of the picture. Returns (u, v, P(yes), seconds) of the best quarter,
        u and v from the top left, 0..1. Qwen's boxes were too unreliable to aim with."""
        t0 = time.perf_counter()
        h, w = image.shape[0] // 2, image.shape[1] // 2
        quads = [(r, c) for r in (0, 1) for c in (0, 1)]
        p = [self.q.p_yes(np.ascontiguousarray(image[r * h:(r + 1) * h, c * w:(c + 1) * w]), self._question(kind))
             for r, c in quads]
        self.calls += 4
        r, c = quads[int(np.argmax(p))]
        return (c + 0.5) / 2, (r + 0.5) / 2, float(max(p)), time.perf_counter() - t0


class FakeChecker:
    """No GPU: says yes to `kind` with a fixed score, for tests of the loop's wiring."""

    def __init__(self, score=0.9, kind=None, seconds=0.2, screen_hits=()):
        self.score, self.kind, self.seconds, self.screen_hits = score, kind, seconds, list(screen_hits)
        self.calls = 0

    def check(self, frames, kinds, instruction=''):
        self.calls += 1
        k = self.kind if self.kind in kinds else kinds[0]
        return k, self.score, len(frames) // 2, self.seconds

    def screen(self, image, kinds):
        self.calls += 1
        return [(k, self.score) for k in kinds if k in self.screen_hits]

    def where(self, image, kind):
        return 0.75, 0.75, self.score, self.seconds


def describe(kind):
    return NAMES[kind] + ('' if kind in FINDINGS else ' (never trained on)')


NEW = {'bleeding': 'look for bleeding', 'mass': 'look for a tumour or a mass'}


def _seeds(text):
    a, _, b = text.partition('-')
    return list(range(int(a), int(b) + 1)) if b else [int(a)]


def main():
    import argparse
    import json
    from pathlib import Path

    from .inspect_loop import run_one
    from .inspect_sweep import summarise
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seeds', default='200-219', help='e.g. 200-219')
    ap.add_argument('--media', nargs='+', default=['clear', 'fog'])
    ap.add_argument('--adapter', help='LoRA folder; none = Qwen as it comes')
    ap.add_argument('--mode', default='both', choices=('name', 'correct', 'both'))
    ap.add_argument('--checkers', nargs='*', default=['spotter', 'qwen'])
    ap.add_argument('--new', nargs='*', default=['bleeding', 'mass'], help='new-finding runs (Qwen only)')
    ap.add_argument('--screen-score', type=float, default=0.5, help='P(yes) that makes the screen stop and point')
    ap.add_argument('--out', default='runs/qwen_second_look')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    qwen = QwenChecker(adapter=a.adapter, mode=a.mode, screen_score=a.screen_score) if 'qwen' in a.checkers or a.new else None
    jobs = [(c, m, None) for m in a.media for c in a.checkers] + [('qwen', m, n) for m in a.media for n in a.new]
    rows = json.loads((out / 'runs.json').read_text()) if (out / 'runs.json').exists() else []
    done = {(r['checker'], r['medium'], r['new'], r['seed']) for r in rows}
    for checker, medium, new in jobs:
        for seed in _seeds(a.seeds):
            if (checker, medium, new, seed) in done:
                continue
            tag = f"{checker}_{medium}" + (f'_{new}' if new else '')
            try:
                r = run_one(seed, str(out / tag / f'run_{seed:03d}'), NEW[new] if new else '', medium=medium,
                            checker=qwen if checker == 'qwen' else None, log=False,
                            kinds=(new, new, 'bump', 'decoy') if new else None)
            except Exception as e:                       # one broken run must not lose the others
                r = dict(seed=seed, medium=medium, error=repr(e))
            r.update(checker=checker, new=new)
            rows.append(r)
            print(tag, seed, r.get('error') or f"{r['outcome']}: {r['reported']}/{r['lesions']}, "
                  f"{r['needless_questions']} needless, {r['seconds']} s", flush=True)
            (out / 'runs.json').write_text(json.dumps(rows, indent=1))
    table = {}
    for checker, medium, new in jobs:
        tag = f"{checker}_{medium}" + (f'_{new}' if new else '')
        table[tag] = summarise([r for r in rows if (r['checker'], r['medium'], r['new']) == (checker, medium, new)])
    (out / 'summary.json').write_text(json.dumps(table, indent=1))
    print(f"{'':24s} {'reached':>7s} {'found':>9s} {'needless':>8s} {'median s':>8s}")
    for tag, t in table.items():
        print(f"{tag:24s} {t['reached_end']:4d}/{t['runs']:<2d} {t['reported']:4d}/{t['lesions']:<4d} "
              f"{t['needless_questions']:8d} {t['seconds_median'] or 0:8.1f}")


if __name__ == '__main__':
    main()
