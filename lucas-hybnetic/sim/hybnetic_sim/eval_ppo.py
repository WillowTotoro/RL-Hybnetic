"""Evaluate a trained PPO residual policy against the base controller, plot, and film it.

    python -m hybnetic_sim.eval_ppo --run runs/ppo1 --episodes 10
    python -m hybnetic_sim.eval_ppo --run runs/ppo1 --video rollout.mp4 --video-targets left middle right
    python -m hybnetic_sim.eval_ppo --run runs/ppo1 --plots-only

Writes into --run: eval.json (success rate, speed and contact per target, policy vs
base controller), learning_curves.png (from episodes.csv), and the optional video.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .demo import apply_overrides
from .rl_env import EnvConfig, HybneticBranchEnv, RewardWeights
from .sim import load_config


def load_env(run, residual=True, render=False):
    meta = json.load(open(Path(run) / 'env_config.json'))
    e = dict(meta['env'])
    e['reward'] = RewardWeights(**e['reward'])
    e['targets'] = tuple(e['targets'])
    ec = EnvConfig(**e)
    cfg = apply_overrides(load_config(), meta.get('preset'), meta.get('set', []))
    return HybneticBranchEnv(ec, sim_cfg=cfg, residual=residual)


def evaluate(run, model_path, episodes, seed=1000, residual=True, deterministic=True):
    from stable_baselines3 import PPO
    env = load_env(run, residual=residual)
    model = PPO.load(model_path, device='cpu') if residual else None
    rows = []
    for target in env.targets:
        for k in range(episodes):
            obs, _ = env.reset(seed=seed + k, options={'target': target})
            ret = 0.0
            while True:
                act = model.predict(obs, deterministic=deterministic)[0] if model else np.zeros(3)
                obs, r, term, trunc, info = env.step(act)
                ret += r
                if term or trunc:
                    break
            st = dict(info['episode_stats'], **{'return': ret})
            rows.append(st)
            print(('policy' if residual else 'base  '), target, k, st['outcome'],
                  f"t={st['sim_time']:.1f}s v_max={st['max_speed'] * 1e3:.1f}mm/s "
                  f"contact={st['mean_contact_N'] * 1e3:.1f}mN", flush=True)
    env.close()
    summary = {}
    for target in env.targets:
        rs = [r for r in rows if r['target'] == target]
        summary[target] = {
            'success_rate': float(np.mean([r['success'] for r in rs])),
            'outcomes': {o: sum(r['outcome'] == o for r in rs) for o in sorted({r['outcome'] for r in rs})},
            'mean_time_success_s': float(np.mean([r['sim_time'] for r in rs if r['success']]))
            if any(r['success'] for r in rs) else None,
            'mean_speed_mm_s': float(np.mean([r['mean_speed'] for r in rs]) * 1e3),
            'max_speed_mm_s': float(np.mean([r['max_speed'] for r in rs]) * 1e3),
            'over_speed_frac': float(np.mean([r['over_speed_frac'] for r in rs])),
            'mean_side_contact_mN': float(np.mean([r['mean_contact_N'] for r in rs]) * 1e3),
            'mean_return': float(np.mean([r['return'] for r in rs])),
        }
    summary['overall_success_rate'] = float(np.mean([r['success'] for r in rows]))
    return summary


def plot_curves(run, window=60):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import csv

    rows = list(csv.DictReader(open(Path(run) / 'episodes.csv')))
    if not rows:
        return None
    t = np.array([int(r['timesteps']) for r in rows])
    succ = np.array([r['success'] == 'True' for r in rows], float)
    ret = np.array([float(r['return']) for r in rows])
    vmax = np.array([float(r['max_speed']) for r in rows]) * 1e3
    cont = np.array([float(r['mean_contact_N']) for r in rows]) * 1e3
    targets = sorted({r['target'] for r in rows})

    def smooth(x, w):
        w = max(1, min(w, len(x)))
        return np.convolve(x, np.ones(w) / w, mode='valid'), w

    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
    y, w = smooth(ret, window)
    ax[0, 0].plot(t / 1e3, ret, '.', color='#bbb', ms=2)
    ax[0, 0].plot(t[w - 1:] / 1e3, y, color='#2a6fdb', lw=2)
    ax[0, 0].set(title='Episode return', xlabel='training steps (k)',
                 ylim=(np.percentile(ret, 1) - 2, np.percentile(ret, 99.5) + 2))
    colors = {'left': '#2a6fdb', 'middle': '#e08a1e', 'right': '#2a9d58'}
    for tg in targets:
        m = np.array([r['target'] == tg for r in rows])
        if m.sum() < 2:
            continue
        y, w = smooth(succ[m], max(5, window // len(targets)))
        ax[0, 1].plot(t[m][w - 1:] / 1e3, y * 100, lw=2, label=tg, color=colors.get(tg))
    ax[0, 1].set(title='Success rate per target (moving average)', xlabel='training steps (k)',
                 ylabel='%', ylim=(-3, 103))
    ax[0, 1].legend(frameon=False)
    y, w = smooth(vmax, window)
    ax[1, 0].plot(t / 1e3, vmax, '.', color='#bbb', ms=2)
    ax[1, 0].plot(t[w - 1:] / 1e3, y, color='#c0392b', lw=2)
    meta = json.load(open(Path(run) / 'env_config.json'))
    ax[1, 0].axhline(meta['env']['reward']['v_safe'] * 1e3, ls='--', color='k', lw=1, label='v_safe')
    ax[1, 0].set(title='Peak tip speed per episode', xlabel='training steps (k)', ylabel='mm/s',
                 ylim=(0, np.percentile(vmax, 99) * 1.1))
    ax[1, 0].legend(frameon=False)
    # Contact is bimodal (sliding ~10 mN, wedged across the bore ~1 N): plot per target, median.
    for tg in targets:
        m = np.array([r['target'] == tg for r in rows])
        w = max(5, window // len(targets))
        if m.sum() < w:
            continue
        c = cont[m]
        med = np.array([np.median(c[i - w + 1:i + 1]) for i in range(w - 1, len(c))])
        ax[1, 1].plot(t[m] / 1e3, c, '.', color=colors.get(tg), ms=1.5, alpha=0.25)
        ax[1, 1].plot(t[m][w - 1:] / 1e3, med, lw=2, color=colors.get(tg), label=tg)
    ax[1, 1].set(title='Side-wall contact force per episode (moving median)',
                 xlabel='training steps (k)', ylabel='mN (log)', yscale='log')
    ax[1, 1].legend(frameon=False)
    for a in ax.flat:
        a.spines[['top', 'right']].set_visible(False)
    path = Path(run) / 'learning_curves.png'
    fig.savefig(path, dpi=130)
    return path


def film(run, model_path, out, targets, seed=2000, seconds=None, side_view=True, base=False):
    """Camera-view rollouts of the policy, one per target, concatenated into one mp4."""
    import cv2
    import imageio
    import mujoco
    from stable_baselines3 import PPO
    env = load_env(run, residual=not base)
    model = None if base else PPO.load(model_path, device='cpu')
    sim = env.sim
    cal = sim.camera_calibration()
    s = cal['px_per_mm'] * 1000.0
    frames = []

    def px(x, z):
        return (int(round(cal['origin_u'] - z * s)), int(round(cal['origin_v'] + x * s)))

    for target in targets:
        obs, _ = env.reset(seed=seed, options={'target': target})
        line, _ = env.phantom.route_line(target)
        outcome = None
        k = 0
        linger = 0
        while True:
            act = np.zeros(3) if model is None else model.predict(obs, deterministic=True)[0]
            if outcome is None:
                obs, r, term, trunc, info = env.step(act)
            else:
                sim.step(1.0 / env.ec.control_hz)
                linger += 1
                p = sim.tip_state().position
                env.xz = np.array([p[0], p[2]])   # keep the marker on the magnet after the episode
            img = cv2.cvtColor(sim.render(), cv2.COLOR_RGB2BGR)
            pts = np.array([px(p[0], p[2]) for p in line], np.int32)
            cv2.polylines(img, [pts], False, (0, 170, 255), 1, cv2.LINE_AA)
            x, z = env.xz
            cv2.circle(img, px(x, z), 7, (40, 200, 40), 2)
            if env.ec.mode == 'force' and not base:
                fw, fa, _ = getattr(env, 'last_force', (np.zeros(2), np.zeros(2), None))
                act_line = (f'force-RL: asked F = ({fw[0] * 1e3:+.1f}, {fw[1] * 1e3:+.1f}) mN, '
                            f'LM got ({fa[0] * 1e3:+.1f}, {fa[1] * 1e3:+.1f}) mN')
                name = 'PPO force-RL + LM'
            else:
                dh, ps, fs = env._scaled(env.prev_action)
                act_line = f'residual: heading {math.degrees(dh):+5.1f} deg  pull x{ps:.2f}  field x{fs:.2f}'
                name = 'PPO residual'
            lines = [f'{"base controller" if base else name}   target outlet: {target}',
                     f't = {sim.time:4.1f} s   speed {info["speed"] * 1e3:4.1f} mm/s   '
                     f'side contact {info["contact"] * 1e3:5.1f} mN',
                     act_line]
            if outcome is not None:
                lines.append(f'result: {outcome}')
            for i, t in enumerate(lines):
                cv2.putText(img, t, (12, 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1,
                            cv2.LINE_AA)
            top = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if side_view:
                cid = sim.model.camera('side').id
                look = 0.5 * sim.info['side_target'] + 0.5 * sim.tip_state().position
                sim.model.cam_pos[cid] = look + 0.8 * sim.info['side_offset']
                mujoco.mj_camlight(sim.model, sim.data)
                side = sim.render('side', top.shape[1], top.shape[0])
                top = np.hstack([side, top])
            frames.append(top)
            k += 1
            if outcome is None and (term or trunc):
                outcome = info['episode_stats']['outcome']
            if outcome is not None and linger >= 10:
                break
    imageio.mimwrite(out, frames, fps=env.ec.control_hz, macro_block_size=1)
    env.close()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True)
    ap.add_argument('--model', default=None, help='default: <run>/final_model.zip')
    ap.add_argument('--episodes', type=int, default=10, help='per target')
    ap.add_argument('--no-base', action='store_true', help='skip the base-controller comparison')
    ap.add_argument('--plots-only', action='store_true')
    ap.add_argument('--video', default=None)
    ap.add_argument('--video-base', default=None, help='also film the base controller here')
    ap.add_argument('--video-targets', nargs='+', default=['left', 'middle', 'right'])
    a = ap.parse_args()
    run = Path(a.run)
    model = a.model or str(run / 'final_model.zip')
    print('curves ->', plot_curves(run))
    if a.plots_only:
        return
    if a.episodes > 0:
        res = {'model': model, 'episodes_per_target': a.episodes,
               'policy': evaluate(run, model, a.episodes)}
        if not a.no_base:
            res['base_controller'] = evaluate(run, model, a.episodes, residual=False)
        json.dump(res, open(run / 'eval.json', 'w'), indent=2)
        print(json.dumps(res, indent=2))
    if a.video:
        print('video ->', film(run, model, a.video, a.video_targets))
    if a.video_base:
        print('video ->', film(run, model, a.video_base, a.video_targets, base=True))


if __name__ == '__main__':
    main()
