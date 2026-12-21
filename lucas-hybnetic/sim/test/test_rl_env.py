"""Smoke tests for the PPO residual environment (no training)."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('MUJOCO_GL', 'egl')

gym = pytest.importorskip('gymnasium')

from hybnetic_sim.rl_env import EnvConfig, HybneticBranchEnv  # noqa: E402


@pytest.fixture(scope='module')
def env():
    e = HybneticBranchEnv(EnvConfig(max_seconds=2.0))
    yield e
    e.close()


def test_spaces_and_step(env):
    obs, info = env.reset(seed=0, options={'target': 'middle'})
    assert info['target'] == 'middle'
    assert env.observation_space.contains(obs)
    obs, r, term, trunc, info = env.step(env.action_space.sample())
    assert obs.shape == env.observation_space.shape
    assert np.isfinite(r)
    assert {'r_progress', 'r_speed', 'r_contact', 'speed', 'contact'} <= set(info)


def test_zero_action_is_base_controller(env):
    dh, ps, fs = env._scaled(np.zeros(3))
    assert dh == 0.0 and ps == 1.0 and fs == 1.0
    dh, ps, fs = env._scaled(np.array([1.0, -1.0, 1.0]))
    assert ps == pytest.approx(env.ec.pull_scale_min)
    assert fs == pytest.approx(env.ec.field_scale_max)


def test_episode_ends_with_stats(env):
    env.reset(seed=1, options={'target': 'left'})
    for _ in range(int(env.ec.max_seconds * env.ec.control_hz) + 5):
        *_, term, trunc, info = env.step(np.zeros(3))
        if term or trunc:
            break
    assert term or trunc
    st = info['episode_stats']
    assert st['target'] == 'left' and 'outcome' in st and st['mean_contact_N'] >= 0


def test_force_mode_moves_magnet():
    e = HybneticBranchEnv(EnvConfig(mode='force', max_seconds=2.0, randomise_friction=0.0,
                                    randomise_moment=0.0, tracker_noise=0.0))
    e.reset(seed=0, options={'target': 'left'})
    p0 = e.sim.tip_state().position.copy()
    _, d = e.phantom.entry()
    for _ in range(10):                       # ask for a pull along the trunk
        e.step(np.array([d[0], d[2], 0.0]))
    force, achieved, _ = e.last_force
    assert np.dot(achieved, force) > 0
    assert np.dot(e.sim.tip_state().position - p0, d) > 0.002
    e.close()
