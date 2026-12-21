"""Step 2: collect tip-camera frames with labels the simulator knows for free.

    python -m hybnetic_sim.collect_frames --episodes 50 --out data/frames --worker 0
    # several workers in parallel, each with its own --worker (seeds don't overlap):
    for w in 0 1 2 3; do python -m hybnetic_sim.collect_frames --episodes 50 --worker $w --out data/frames & done

Runs the search env (search_env.py, fully randomised) with the camera-only DFS policy, plus
`--explore` random decisions so wrong branches, early stops and empty outlets show up too.
Every `--every`-th control step (10 Hz), if the tip has moved, it saves the 64x64 tip image the policy sees and:

    episode, step, sim_time         where in the run
    tube, red_outlet                tube the tip is in, and where the red bead is
    at_decision                     1 on the frame a decision was taken from
    action                          decision taken from this frame (-1 between decisions)
    found                           1 if STOP here would count as success
    bead_ahead_mm                   arc distance from the magnet to the bead in this tube (nan if none)
    bead_colour                     colour name of the bead in this tube ('' if none)
    px_<colour>                     pixels of each colour's bead in view (geometry only: no fog,
                                    so a far bead counts even if too dim to see in the image)
    roll_deg                        camera roll against gravity
    viscosity_mPa_s, fog_end_mm, led, noise_std   the episode's randomisation

Output: <out>/frames_w<worker>.npz with `images` (N, 64, 64, 3) uint8 and one array per label,
and <out>/frames_w<worker>.csv with the same labels (no images) for a quick look.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from .search_demo import DFSPolicy
from .search_env import ACTION_NAMES, COLOURS, SearchConfig, TipCameraSearchEnv

LABELS = ['episode', 'step', 'sim_time', 'tube', 'red_outlet', 'at_decision', 'action', 'found',
          'bead_ahead_mm', 'bead_colour'] + [f'px_{c}' for c in COLOURS] + \
         ['roll_deg', 'viscosity_mPa_s', 'fog_end_mm', 'led', 'noise_std']


class Collector:
    def __init__(self, env, every, min_move_mm=0.3):
        self.env, self.every = env, every
        self.min_move = min_move_mm * 1e-3
        self.last_p = None
        self.rows, self.images = [], []
        self.episode = 0
        self.action = -1
        env._frame = self._frame                     # hook: called on every control step

    def _labels(self, img, at_decision):
        env = self.env
        seg = env.cam.segmentation()
        px = {c: 0 for c in COLOURS}
        for tube, b in env.beads.items():
            g = env.target_geoms[env.outlets.index(tube)]
            px[b['colour']] += int((seg == g).sum())
        bead = env.beads.get(env.cur)
        ahead = math.nan
        if bead is not None:
            route = env.route_of[env.cur]
            s_tip = env._true_s(route) - env._tube_start_on_route(route, env.cur)
            ahead = (bead['arc'] - s_tip) * 1e3
        v = env.cam.view
        row = {'episode': self.episode, 'step': env._k, 'sim_time': round(env.sim.time, 3),
               'tube': env.cur, 'red_outlet': env.red_outlet, 'at_decision': int(at_decision),
               'action': self.action if at_decision else -1, 'found': int(env._found()),
               'bead_ahead_mm': round(ahead, 2), 'bead_colour': bead['colour'] if bead else '',
               'roll_deg': round(math.degrees(env.cam.roll()), 1),
               'viscosity_mPa_s': round(env.sim.fluid.p.viscosity * 1e3, 3),
               'fog_end_mm': round(v.fog_end * 1e3, 1), 'led': round(v.led_intensity, 3),
               'noise_std': round(v.noise_std, 2)}
        row.update({f'px_{c}': n for c, n in px.items()})
        self.rows.append(row)
        self.images.append(img)

    def _frame(self):
        env = self.env
        if env._k % self.every:
            return
        p = env.sim.tip_state().position
        if self.last_p is not None and np.linalg.norm(p - self.last_p) < self.min_move:
            return                                   # stalled: skip near-duplicate frames
        self.last_p = p.copy()
        self._labels(env.cam.render(env.np_random), at_decision=False)

    def decision(self, obs, action):
        self.action = action
        self._labels(obs['image'], at_decision=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--episodes', type=int, default=50)
    ap.add_argument('--worker', type=int, default=0, help='seeds start at 10000 * (worker + 1)')
    ap.add_argument('--out', default='data/frames')
    ap.add_argument('--every', type=int, default=3, help='save every n-th control step (10 Hz)')
    ap.add_argument('--min-move-mm', type=float, default=0.3,
                    help='skip a frame if the tip moved less than this since the last one')
    ap.add_argument('--explore', type=float, default=0.15, help='chance of a random decision')
    ap.add_argument('--image-size', type=int, default=64)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = TipCameraSearchEnv(SearchConfig(image_size=a.image_size))
    col = Collector(env, a.every, a.min_move_mm)
    policy = DFSPolicy(env)
    rng = np.random.default_rng(a.worker)
    seed0 = 10000 * (a.worker + 1)
    outcomes = []
    for k in range(a.episodes):
        col.episode = seed0 + k
        col.last_p = None
        obs, _ = env.reset(seed=seed0 + k)
        policy.reset()
        while True:
            act = policy(obs)
            if rng.random() < a.explore:
                act = int(rng.integers(4))
            col.decision(obs, act)
            obs, _, term, trunc, info = env.step(act)
            if term or trunc:
                col.decision(obs, -1)
                outcomes.append(info['episode_stats']['outcome'])
                break
        print(f'episode {seed0 + k}: {outcomes[-1]}, {len(col.rows)} frames so far', flush=True)
        if (k + 1) % 10 == 0 or k + 1 == a.episodes:
            save(out, a.worker, col)
    env.close()
    print({o: outcomes.count(o) for o in set(outcomes)})


def save(out, worker, col):
    arrays = {'images': np.stack(col.images).astype(np.uint8)}
    for key in LABELS:
        vals = [r[key] for r in col.rows]
        arrays[key] = np.array(vals) if not isinstance(vals[0], str) else np.array(vals, dtype='U16')
    np.savez_compressed(out / f'frames_w{worker}.npz', **arrays)
    with open(out / f'frames_w{worker}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=LABELS)
        w.writeheader()
        w.writerows(col.rows)


if __name__ == '__main__':
    main()
