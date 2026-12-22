"""Checks of the colon phantom geometry and a short drive through its first folds."""
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('MUJOCO_GL', 'egl')

from hybnetic_sim import colon  # noqa: E402
from hybnetic_sim.colon_demo import run, tip_config  # noqa: E402
from hybnetic_sim.phantom import make_phantom  # noqa: E402


def _phantom(**kw):
    return make_phantom(tip_config(**kw))


def test_piece_matches_mould():
    line, arc = _phantom().route_line('colon')
    assert arc[-1] == pytest.approx(0.2878, abs=1e-3)
    assert np.ptp(line[:, 2]) == pytest.approx(0.224, abs=1e-6)
    assert np.abs(line[:, 0]).max() == pytest.approx(0.038, abs=1e-4)
    k = colon.AMPLITUDE * (2 * math.pi / colon.PERIOD) ** 2
    assert 1 / k == pytest.approx(0.0294, abs=1e-4)


@pytest.mark.parametrize('half1_up', [True, False])
def test_folds_stand_proud_by_fold_height(half1_up):
    ph = _phantom(half1_up=half1_up)
    line, _ = ph.route_line('colon')
    caps = ph.fold_capsules()
    ends = np.array([c[0] for c in caps])
    clear = ph._dist_to_polyline(ends, line) - caps[0][2]
    assert clear.min() == pytest.approx(ph.r_in - colon.FOLD_HEIGHT, abs=2e-4)
    assert len(ph.folds()) == 40


def test_floor_gutter_only_with_half1_down():
    def on_floor(ph):
        return sum(abs(math.sin(th) + 1) < 1e-6 for *_, th in ph.folds())
    assert on_floor(_phantom(half1_up=True)) == 13
    assert on_floor(_phantom(half1_up=False)) == 0


def test_chained_pieces_join_smoothly():
    ph = _phantom(pieces=3)
    a, b = ph._fine['piece1'], ph._fine['piece2']
    assert np.allclose(a[-1], b[0])
    da, db = a[-1] - a[-2], b[1] - b[0]
    assert da @ db / np.linalg.norm(da) / np.linalg.norm(db) > 0.9999
    assert ph.route_line('colon')[1][-1] == pytest.approx(3 * 0.2878, abs=3e-3)


def test_unknown_kind_is_rejected():
    cfg = tip_config()
    cfg['phantom']['kind'] = 'sigmoid'
    with pytest.raises(ValueError):
        make_phantom(cfg)


def test_tip_advances_past_first_folds():
    res, _ = run(tip_config(), head='follow', seconds=2.0)
    assert res['reached_mm'] > 40
    assert res['cable_escape_mm'] < 1.0
    assert res['weight_in_fluid_mN'] > 0          # it sinks
