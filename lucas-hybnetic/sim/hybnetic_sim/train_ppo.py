"""Train a PPO residual policy for branch navigation in the HybNetic tube phantom.

    python -m hybnetic_sim.train_ppo --steps 300000 --envs 4 --out runs/ppo1
    python -m hybnetic_sim.train_ppo --steps 2000 --envs 1 --out runs/smoke   # quick check
    python -m hybnetic_sim.train_ppo --mode force --out runs/force1           # force-RL ablation

Writes into --out:
    episodes.csv     one row per finished training episode (target, outcome, speed, contact)
    progress.csv     SB3 training diagnostics (losses, entropy, mean episode reward)
    checkpoints/     policy snapshots every --save-every steps
    final_model.zip  the last policy
    env_config.json  the EnvConfig and reward weights used
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback  # noqa: E402
from stable_baselines3.common.logger import configure  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor  # noqa: E402

from .demo import apply_overrides  # noqa: E402
from .rl_env import EnvConfig, HybneticBranchEnv, config_dict  # noqa: E402
from .sim import load_config  # noqa: E402

FIELDS = ['timesteps', 'target', 'outcome', 'success', 'sim_time', 'progress_m', 'mean_contact_N',
          'mean_speed', 'max_speed', 'over_speed_frac', 'final_tube', 'return']


class EpisodeLogger(BaseCallback):
    """Append every finished episode's stats to episodes.csv."""

    def __init__(self, path):
        super().__init__()
        self.path = Path(path)
        self.returns = None

    def _on_training_start(self):
        new = not self.path.exists()
        self.f = open(self.path, 'a', newline='')
        self.w = csv.DictWriter(self.f, FIELDS)
        if new:
            self.w.writeheader()
        self.returns = np.zeros(self.training_env.num_envs)

    def _on_step(self):
        self.returns += self.locals['rewards']
        for i, info in enumerate(self.locals['infos']):
            st = info.get('episode_stats')
            if st is not None:
                row = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in st.items()}
                row.update(timesteps=self.num_timesteps, **{'return': round(float(self.returns[i]), 3)})
                self.w.writerow(row)
                self.f.flush()
                self.returns[i] = 0.0
        return True

    def _on_training_end(self):
        self.f.close()


def make_env(rank, seed, env_cfg, sim_overrides):
    def _init():
        torch.set_num_threads(1)
        cfg = apply_overrides(load_config(), sim_overrides.get('preset'), sim_overrides.get('set', []))
        env = HybneticBranchEnv(env_cfg, sim_cfg=cfg)
        env.reset(seed=seed + rank)
        return env
    return _init


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--steps', type=int, default=300_000)
    ap.add_argument('--envs', type=int, default=4)
    ap.add_argument('--out', default='runs/ppo')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--save-every', type=int, default=20_000)
    ap.add_argument('--resume', default=None, help='model .zip to continue from')
    ap.add_argument('--preset', default=None)
    ap.add_argument('--set', action='append', default=[], metavar='SECTION.KEY=VALUE')
    ap.add_argument('--n-steps', type=int, default=512, help='PPO rollout length per env')
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--mode', choices=('residual', 'force'), default='residual',
                    help='residual: PPO corrects the route controller; force: PPO outputs the force '
                         '(force-RL ablation), LM solves the magnet angles')
    ap.add_argument('--max-heading-offset-deg', type=float, default=None,
                    help='residual mode: limit on the heading correction (default 60)')
    ap.add_argument('--field-scale-min', type=float, default=None,
                    help='residual mode: lowest field scale the policy may ask for (default 0.5)')
    ap.add_argument('--max-seconds', type=float, default=None, help='episode time limit (default 45 s)')
    ap.add_argument('--randomise-fluid', action='store_true',
                    help='fluid drag with viscosity randomised around normal blood (fluid.py)')
    ap.add_argument('--fluid-viscosity', type=float, nargs=2, default=None, metavar=('LO', 'HI'),
                    help='with --randomise-fluid: viscosity range in mPa s, log-uniform (default 1.3 12)')
    ap.add_argument('--fluid-density', type=float, nargs=2, default=None, metavar=('LO', 'HI'),
                    help='with --randomise-fluid: density range in kg/m^3 (default 1000 1100)')
    ap.add_argument('--randomise-drives', action='store_true',
                    help='random magnet speed cap (60-220 deg/s) and command lag (0-120 ms) per episode')
    ap.add_argument('--success-depth-mm', type=float, default=None,
                    help='how far into the outlet counts as success (default 5 mm; beads sit 12-28 mm deep)')
    ap.add_argument('--log-std-init', type=float, default=None,
                    help='initial log std of the policy (default -1 residual, -0.5 force)')
    a = ap.parse_args()

    out = Path(a.out)
    (out / 'checkpoints').mkdir(parents=True, exist_ok=True)
    ec = EnvConfig(mode=a.mode)
    if a.max_heading_offset_deg is not None:
        ec.max_heading_offset = math.radians(a.max_heading_offset_deg)
    if a.max_seconds is not None:
        ec.max_seconds = a.max_seconds
    if a.field_scale_min is not None:
        ec.field_scale_min = a.field_scale_min
    ec.randomise_fluid = a.randomise_fluid
    ec.randomise_drives = a.randomise_drives
    if a.fluid_viscosity:
        ec.fluid_viscosity_range = tuple(a.fluid_viscosity)
    if a.fluid_density:
        ec.fluid_density_range = tuple(a.fluid_density)
    if a.success_depth_mm is not None:
        ec.success_depth = a.success_depth_mm * 1e-3
    log_std = a.log_std_init if a.log_std_init is not None else (-1.0 if a.mode == 'residual' else -0.5)
    json.dump({'env': config_dict(ec), 'preset': a.preset, 'set': a.set, 'args': vars(a)},
              open(out / 'env_config.json', 'w'), indent=2)
    overrides = {'preset': a.preset, 'set': a.set}
    fns = [make_env(i, a.seed, ec, overrides) for i in range(a.envs)]
    venv = SubprocVecEnv(fns) if a.envs > 1 else DummyVecEnv(fns)
    venv = VecMonitor(venv)

    if a.resume:
        model = PPO.load(a.resume, env=venv, device='cpu')
    else:
        model = PPO(
            'MlpPolicy', venv, seed=a.seed, device='cpu',
            n_steps=a.n_steps, batch_size=256, n_epochs=10, learning_rate=a.lr,
            gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
            # Small initial std and a zero-mean start keep early actions close to the base
            # controller, so the first rollouts already reach the junctions.
            policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128]), log_std_init=log_std),
            verbose=1)
    model.set_logger(configure(str(out), ['stdout', 'csv']))
    cbs = [EpisodeLogger(out / 'episodes.csv'),
           CheckpointCallback(max(a.save_every // a.envs, 1), str(out / 'checkpoints'), 'ppo')]
    model.learn(a.steps, callback=cbs, reset_num_timesteps=a.resume is None)
    model.save(out / 'final_model')
    venv.close()


if __name__ == '__main__':
    main()
