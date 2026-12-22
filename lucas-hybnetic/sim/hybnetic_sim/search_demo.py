"""Baselines, evaluation and video for the tip-camera search task (search_env.py).

    python -m hybnetic_sim.search_demo --policy dfs --episodes 6 --out runs/search_eval
    python -m hybnetic_sim.search_demo --policy dfs --video search.mp4 --seed 3
    python -m hybnetic_sim.search_demo --policy oracle --episodes 6

Policies:
    dfs     exhaustive depth-first search, left branch first, using only the tip image:
            in an outlet it approaches a red blob until it is large and stops; it backs out
            when it sees another colour, or after `probe_steps` steps with nothing seen.
            Stuck with red in sight, it stops there; all outlets checked, it gives up.
    oracle  knows where the red bead is (upper bound on time; tests the low level).
    random  uniform random actions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .search_env import ACTION_NAMES, BACK, LEFT, RIGHT, STOP, SearchConfig, TipCameraSearchEnv


def colour_blobs(img_rgb):
    """Fraction of pixels that look like the red target, and like any other saturated bead."""
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    sat = (s > 170) & (v > 70)
    red = sat & ((h <= 6) | (h >= 173))
    other = sat & ~red & ~((h <= 10) | (h >= 170))
    n = img_rgb.shape[0] * img_rgb.shape[1]
    return red.sum() / n, other.sum() / n


class DFSPolicy:
    def __init__(self, env, stop_area=0.0025, seen_area=0.0003, other_area=0.002, probe_steps=3):
        self.env = env
        self.stop_area, self.seen_area, self.other_area = stop_area, seen_area, other_area
        self.probe_steps = probe_steps
        self.reset()

    def reset(self):
        self.done_tubes = set()
        self.probes = 0

    def _unfinished(self, tube):
        kids = self.env.children[tube]
        if not kids:
            return tube not in self.done_tubes
        return any(self._unfinished(k) for k in kids)

    def __call__(self, obs):
        env = self.env
        red, other = colour_blobs(obs['image'])
        kids = env.children[env.cur]
        if not kids:                                   # in an outlet
            if red >= self.stop_area:
                return STOP
            if env.skill_failed and red >= self.seen_area:
                return STOP                            # stuck with red in sight: best guess
            if env.skill_failed:                       # can't get any deeper here: give up on it
                self.done_tubes.add(env.cur)
                self.probes = 0
                return BACK
            if red >= self.seen_area:
                self.probes = 0
                return LEFT                            # advance toward it
            if other >= self.other_area or self.probes >= self.probe_steps:
                self.done_tubes.add(env.cur)
                self.probes = 0
                return BACK
            self.probes += 1
            return LEFT
        for i, k in enumerate(kids):
            if self._unfinished(k):
                return (LEFT, RIGHT)[min(i, 1)]
        return STOP                                    # every outlet checked: give up


class OraclePolicy:
    def __init__(self, env):
        self.env = env

    def reset(self):
        pass

    def __call__(self, obs):
        env = self.env
        goal = env.red_outlet
        path = env.phantom.routes[env.route_of[goal]]
        if env.cur == goal:
            return STOP if env._found() else LEFT
        if env.cur in path:
            nxt = path[path.index(env.cur) + 1]
            return (LEFT, RIGHT)[env.children[env.cur].index(nxt)]
        return BACK


class RandomPolicy:
    def __init__(self, env):
        self.env = env

    def reset(self):
        pass

    def __call__(self, obs):
        return int(self.env.np_random.integers(4))


POLICIES = {'dfs': DFSPolicy, 'oracle': OraclePolicy, 'random': RandomPolicy}


def run_episode(env, policy, seed, options=None, verbose=True):
    obs, info = env.reset(seed=seed, options=options)
    policy.reset()
    ret, log = 0.0, []
    while True:
        a = policy(obs)
        red, other = colour_blobs(obs['image'])
        obs, r, term, trunc, info = env.step(a)
        ret += r
        log.append((env.decisions, ACTION_NAMES[a], info['tube'], round(info['sim_time'], 1),
                    round(red * 100, 2), env.skill_failed))
        if verbose:
            print(f'  {ACTION_NAMES[a]:14s} -> {info["tube"]:10s} t={info["sim_time"]:6.1f}s '
                  f'red={red * 100:.2f}% other={other * 100:.2f}% r={r:+.2f}'
                  + ('  (stalled)' if env.skill_failed else ''), flush=True)
        if term or trunc:
            st = dict(info['episode_stats'], **{'return': ret, 'beads': info['beads'], 'seed': seed})
            return st, log


def _annotate_top(img_rgb, env, tip_pos):
    """Top-view frame with bead markers (true colours, enlarged) and a ring on the tip."""
    img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    cal = env.sim.camera_calibration()
    s = cal['px_per_mm'] * 1000.0

    def px(p):
        return int(round(cal['origin_u'] - p[2] * s)), int(round(cal['origin_v'] + p[0] * s))
    for tube, b in env.beads.items():
        rgb = env.sim.model.geom_rgba[env.finding_geoms(tube)[0], :3]
        col = tuple(int(255 * c) for c in rgb[::-1])
        cv2.circle(img, px(b['pos']), 7, col, -1)
        cv2.circle(img, px(b['pos']), 7, (40, 40, 40), 1)
    cv2.circle(img, px(tip_pos), 9, (0, 170, 0), 2)
    return img


def film(env, policy, out, seed, options=None, fps=20, hold=8):
    """Top view + tip camera side by side, 2x real time; each decision is held for `hold` frames."""
    import imageio
    env.record = True
    stats, log = run_episode(env, policy, seed, options)
    frames = []
    prev_skill = None
    for f in env.frames:
        top = _annotate_top(f['top'], env, f['tip_pos'])
        tip = cv2.cvtColor(f['tip'], cv2.COLOR_RGB2BGR)
        h = top.shape[0]
        tip = cv2.resize(tip, (h, h), interpolation=cv2.INTER_LINEAR)
        canvas = np.hstack([top, tip])
        txt = [f"t = {f['t']:5.1f} s   skill: {f['skill']}   tube: {f['tube']}",
               f"find the RED bead   viscosity {env.sim.fluid.p.viscosity * 1e3:.1f} mPa s"]
        for i, t in enumerate(txt):
            cv2.putText(canvas, t, (12, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2)
        cv2.putText(canvas, 'tip camera', (top.shape[1] + 12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2)
        if f['skill'] != prev_skill and frames:
            frames += [frames[-1]] * hold                # pause on what the camera saw at the decision
        prev_skill = f['skill']
        frames.append(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    # Last frame held for a second, with the outcome.
    last = frames[-1].copy()
    cv2.putText(last, f"outcome: {stats['outcome']}", (12, last.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 120, 0) if stats['success'] else (0, 0, 200), 2)
    frames += [last] * fps
    imageio.mimsave(out, frames, fps=fps, macro_block_size=1)
    env.record = False
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--policy', choices=sorted(POLICIES), default='dfs')
    ap.add_argument('--episodes', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--red-outlet', default=None, help='force the red bead into this outlet tube')
    ap.add_argument('--no-randomise', action='store_true')
    ap.add_argument('--task', choices=('colour', 'lesion'), default='colour',
                    help="'lesion': find a wall-coloured bump / rough patch / narrowing among red decoys; "
                         "the colour DFS then acts as the colour-filter baseline")
    ap.add_argument('--target', default=None, help='task lesion: bump, rough or narrowing (default random)')
    ap.add_argument('--low-level-run', default=None, help='PPO run dir for the low-level controller')
    ap.add_argument('--video', default=None)
    ap.add_argument('--out', default=None, help='write eval json here')
    a = ap.parse_args()

    sc = SearchConfig(randomise=not a.no_randomise, task=a.task, target_kind=a.target)
    env = TipCameraSearchEnv(sc, low_level_run=a.low_level_run, record=bool(a.video))
    policy = POLICIES[a.policy](env)
    opts = {'red_outlet': a.red_outlet} if a.red_outlet else None
    if a.video:
        st = film(env, policy, a.video, a.seed, opts)
        print('video', a.video, st)
    rows = []
    for k in range(a.episodes):
        print(f'episode {k} seed {a.seed + 100 + k}')
        st, _ = run_episode(env, policy, a.seed + 100 + k, opts)
        print('  ->', st['outcome'], f"{st['sim_time']:.1f}s", st['beads'], f"target in {st['red_outlet']}")
        rows.append(st)
    if rows:
        summary = {'policy': a.policy, 'episodes': len(rows),
                   'success_rate': float(np.mean([r['success'] for r in rows])),
                   'mean_time_s': float(np.mean([r['sim_time'] for r in rows])),
                   'mean_decisions': float(np.mean([r['decisions'] for r in rows])),
                   'outcomes': {o: sum(r['outcome'] == o for r in rows) for o in {r['outcome'] for r in rows}},
                   'episodes_detail': rows}
        print(json.dumps({k: v for k, v in summary.items() if k != 'episodes_detail'}, indent=1))
        if a.out:
            Path(a.out).mkdir(parents=True, exist_ok=True)
            json.dump(summary, open(Path(a.out) / f'search_eval_{a.policy}.json', 'w'), indent=1, default=float)
    env.close()


if __name__ == '__main__':
    main()
