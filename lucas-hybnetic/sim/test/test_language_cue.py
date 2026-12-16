"""Language-guided tracking: sentence -> cue, colour search, and re-acquisition."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('MUJOCO_GL', 'egl')

from hybnetic_sim.demo import _set_tip_visible, apply_overrides  # noqa: E402
from hybnetic_sim.field_grid import PhasorFieldGrid  # noqa: E402
from hybnetic_sim.language_cue import TrackingCue, parse_cue, parse_cue_rules  # noqa: E402
from hybnetic_sim.sim import YTubeSim, load_config  # noqa: E402

cv2 = pytest.importorskip('cv2')

SMALL = dict(x=[-0.03, 0.03], y=[-0.006, 0.006], z=[-0.14, -0.06], spacing=0.003)
REGIONS = ('left', 'middle', 'right', 'trunk', 'mid', 'mid_left', 'mid_right')


@pytest.fixture(scope='module')
def grid():
    return PhasorFieldGrid.build(**SMALL, verbose=False)


def _sim(grid, preset):
    return YTubeSim(apply_overrides(load_config(), preset), grid=grid)


def _truth_xz(sim):
    p = sim.tip_state().position
    return p[0], p[2]


def test_rule_parser():
    c = parse_cue_rules('the robot is shinning with a green LED', REGIONS)
    assert (c.colour, c.region) == ('green', 'anywhere')
    c = parse_cue_rules('red tip, it should be in the left branch', REGIONS)
    assert (c.colour, c.region) == ('red', 'left')
    c = parse_cue_rules('find the dark magnet near the entry', REGIONS)
    assert (c.colour, c.region) == ('dark', 'trunk')
    assert parse_cue_rules('track it', REGIONS).colour == 'dark'


def test_llm_parser_uses_schema_and_falls_back():
    seen = {}

    def fake_parse(**kw):
        seen.update(kw)
        out = kw['output_format'](colour='green', region='middle')
        return SimpleNamespace(stop_reason='end_turn', parsed_output=out)

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(parse=fake_parse)))
    cue = parse_cue('the light in the middle branch', REGIONS, use_llm=True, client=client)
    assert cue == TrackingCue('green', 'middle', 'the light in the middle branch', 'llm')
    schema = seen['output_format'].model_json_schema()['properties']
    assert 'anywhere' in schema['region']['enum'] and 'dark' in schema['colour']['enum']

    def broken(**kw):
        raise RuntimeError('no credentials')

    bad = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(parse=broken)))
    cue = parse_cue('red tip on the left', REGIONS, use_llm='auto', client=bad)
    assert (cue.colour, cue.region, cue.source) == ('red', 'left', 'rules')
    with pytest.raises(RuntimeError):
        parse_cue('red tip', REGIONS, use_llm=True, client=bad)


@pytest.mark.parametrize('preset,colour', [('green_led', 'green'), ('red_tip', 'red'), (None, 'dark')])
def test_colour_finder_picks_the_described_tip_only(grid, preset, colour):
    from hybnetic_sim.vision import LanguageGuidedTracker
    sim = _sim(grid, preset)
    tr = LanguageGuidedTracker.for_sim(sim, use_llm=False)
    frame = sim.render()
    x, z = _truth_xz(sim)
    c = tr.finder.find(frame, TrackingCue(colour, 'anywhere'))
    assert c is not None
    px, pz, _ = tr._to_pose(c)
    assert abs(px - x) < 1e-3 and abs(pz - z) < 1e-3
    # Wrong colours and the wrong region find nothing.
    for other in ('red', 'green', 'blue', 'yellow'):
        if other != colour:
            assert tr.finder.find(frame, TrackingCue(other, 'anywhere')) is None
    assert tr.finder.find(frame, TrackingCue(colour, 'left')) is None
    assert tr.finder.find(frame, TrackingCue(colour, 'trunk')) is not None
    sim.close()


def test_wrong_sentence_then_correction_then_reacquire(grid):
    from hybnetic_sim.vision import LanguageGuidedTracker
    sim = _sim(grid, 'green_led')
    tr = LanguageGuidedTracker.for_sim(sim, use_llm=False, lost_frames=3)
    tr.set_cue('the red tip')                       # wrong: the robot carries a green LED
    assert tr.track(sim.render()) is None and tr.state == 'search'
    tr.set_cue('the robot is shining with a green LED')
    pose = tr.track(sim.render())
    assert pose is not None and tr.state == 'track'
    _set_tip_visible(sim, False)                    # occlusion
    for _ in range(3):
        assert tr.track(sim.render()) is None
    assert tr.state == 'search'
    _set_tip_visible(sim, True)
    pose = tr.track(sim.render())
    x, z = _truth_xz(sim)
    assert pose is not None and abs(pose[0] - x) < 1e-3 and abs(pose[1] - z) < 1e-3
    assert [e for _, e, _ in tr.events] == ['cue', 'cue', 'acquired', 'lost', 'acquired']
    sim.close()


def test_wait_for_operator_after_loss(grid):
    from hybnetic_sim.vision import LanguageGuidedTracker
    sim = _sim(grid, 'red_tip')
    tr = LanguageGuidedTracker.for_sim(sim, use_llm=False, lost_frames=2, auto_reacquire=False)
    tr.set_cue('red paint on the magnet')
    assert tr.track(sim.render()) is not None
    _set_tip_visible(sim, False)
    tr.track(sim.render())
    tr.track(sim.render())
    _set_tip_visible(sim, True)
    assert tr.state == 'wait' and tr.track(sim.render()) is None
    tr.set_cue('the red tip near the entry')
    assert tr.track(sim.render()) is not None and tr.state == 'track'
    sim.close()


def test_tracks_the_led_not_the_sleeve_behind_it(grid):
    """With a dark sleeve behind the magnet the foreground blob is long; the tracker
    reports the described feature instead of the blob centre."""
    from hybnetic_sim.vision import LanguageGuidedTracker
    cfg = apply_overrides(load_config(), 'simple_y')
    cfg['tip'].update(marker_colour='green', marker_emission=1.0)
    sim = YTubeSim(cfg, grid=grid)
    tr = LanguageGuidedTracker.for_sim(sim, use_llm=False)
    tr.set_cue('the green LED')
    tr.track(sim.render())
    pose = tr.track(sim.render())        # second frame: blob tracking + colour refinement
    x, z = _truth_xz(sim)
    assert tr.state == 'track' and abs(pose[0] - x) < 1e-3 and abs(pose[1] - z) < 1e-3
    sim.close()
