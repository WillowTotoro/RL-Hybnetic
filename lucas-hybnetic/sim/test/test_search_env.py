"""Fluid drag model and the tip-camera search environment."""
import math

import numpy as np
import pytest

from hybnetic_sim.demo import apply_overrides
from hybnetic_sim.fluid import FluidRandomisation, annulus_coefficients
from hybnetic_sim.sim import YTubeSim, load_config


def test_annulus_coefficients_scale():
    ax0, sh0 = annulus_coefficients(4e-3, 0.0015, 0.003, 0.0025, piston=0.0)
    ax1, _ = annulus_coefficients(4e-3, 0.0015, 0.003, 0.0025, piston=1.0)
    ax2, _ = annulus_coefficients(8e-3, 0.0015, 0.003, 0.0025, piston=1.0)
    assert ax0 == pytest.approx(sh0)
    assert ax1 > 3 * ax0                      # piston dominates for a 1 mm gap
    assert ax2 == pytest.approx(2 * ax1)      # linear in viscosity
    # 3 mm magnet at 10 mm/s in 4 mPa s: well below the ~1 mN magnetic pull
    assert ax1 * 0.01 < 1e-4


def test_viscosity_randomisation_brackets_blood():
    rng = np.random.default_rng(0)
    mus = [FluidRandomisation().sample(rng).viscosity for _ in range(500)]
    assert 1.2e-3 < min(mus) and max(mus) < 12.1e-3
    assert 2.5e-3 < np.exp(np.mean(np.log(mus))) < 6e-3   # geometric mean near 4 mPa s


def test_drag_slows_free_fall_in_viscous_fluid():
    """Same sim with and without very viscous fluid: the tether settles slower in fluid."""
    def drop(enabled):
        cfg = apply_overrides(load_config(), 'search')
        cfg['fluid']['enabled'] = enabled
        cfg['fluid']['viscosity'] = 0.5
        cfg['tip_camera']['enabled'] = False
        sim = YTubeSim(cfg)
        sim.reset(magnet_angles=[0.0, math.pi, 0.0, math.pi])
        sim.step(0.2)
        return np.linalg.norm(sim.data.qvel)
    assert drop(True) < drop(False)


@pytest.fixture(scope='module')
def search_env():
    from hybnetic_sim.search_env import TipCameraSearchEnv
    env = TipCameraSearchEnv()
    yield env
    env.close()


def test_search_env_spaces_and_tree(search_env):
    env = search_env
    assert env.root == 'trunk'
    assert env.children['trunk'] == ['left', 'mid']          # index 0 = left-hand branch
    assert env.children['mid'] == ['mid_left', 'mid_right']
    assert sorted(env.outlets) == ['left', 'mid_left', 'mid_right']
    obs, info = env.reset(seed=0, options={'red_outlet': 'left'})
    assert env.observation_space.contains(obs)
    assert info['beads']['left'] == 'red'
    assert sum(c == 'red' for c in info['beads'].values()) == 1
    assert info['tube'] == 'trunk'


def test_oracle_finds_red_in_left_outlet(search_env):
    from hybnetic_sim.search_demo import OraclePolicy, run_episode
    env = search_env
    st, log = run_episode(env, OraclePolicy(env), seed=1, options={'red_outlet': 'left'}, verbose=False)
    assert st['outcome'] == 'success', log
    assert st['decisions'] <= 6


def test_tip_camera_sees_red_bead_up_close(search_env):
    from hybnetic_sim.search_demo import colour_blobs
    env = search_env
    env.sc.randomise = False
    try:
        obs, _ = env.reset(seed=2, options={'red_outlet': 'left'})
        red0, _ = colour_blobs(obs['image'])
        for _ in range(8):
            obs, _, term, _, _ = env.step(0)
            if env._found():
                break
        red1, _ = colour_blobs(obs['image'])
        assert env._found()
        assert red1 > max(red0, 1e-3)
    finally:
        env.sc.randomise = True


def test_lesion_task_places_wall_coloured_target_and_decoys():
    from hybnetic_sim.search_env import LESION_TARGETS, SearchConfig, TipCameraSearchEnv
    env = TipCameraSearchEnv(SearchConfig(task='lesion', decoy_prob=1.0, lesion_empty_prob=0.0))
    try:
        for seed in range(3):
            obs, info = env.reset(seed=seed, options={'red_outlet': 'mid_right'})
            assert env.observation_space.contains(obs)
            assert info['target'] in LESION_TARGETS
            assert info['beads']['mid_right'] == info['target']
            assert all(k == 'decoy' for t, k in info['beads'].items() if t != 'mid_right')
            g = env.finding_geoms('mid_right')[0]
            wall = np.array(env.cam.view.wall_rgba[:3])
            assert np.allclose(env.sim.model.geom_rgba[g, :3], wall, atol=0.25 * wall.max())
            assert obs['state'][-len(LESION_TARGETS):].sum() == 1
    finally:
        env.close()
