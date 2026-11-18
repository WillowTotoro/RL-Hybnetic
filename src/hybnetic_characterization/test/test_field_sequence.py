"""Check step boundaries, linear ramps, and vector experiment timing."""
import numpy as np
import pytest

from hybnetic_characterization.field_sequence import FieldSequence


def test_step_program_has_three_transitions_and_final_zero_hold():
    program = FieldSequence('step', [5, 0, 0], [10, 0, 0])
    assert program.duration_s == 10
    for elapsed, expected in [(0, 0), (1.999, 0), (2, 5), (4.999, 5),
                              (5, 10), (7.999, 10), (8, 0), (9.999, 0), (10, 0)]:
        field, _ = program.sample(elapsed)
        np.testing.assert_allclose(field, [expected, 0, 0])
    assert program.sample(10)[1] is None


def test_ramp_interpolates_each_component_and_is_continuous_at_boundaries():
    program = FieldSequence('ramp', [6, -3, 0], [-3, 0, 9], ramp_hold_s=0)
    assert program.duration_s == 13
    for elapsed, expected in [(2, [0, 0, 0]), (3.5, [3, -1.5, 0]),
                              (5, [6, -3, 0]), (6.5, [1.5, -1.5, 4.5]),
                              (8, [-3, 0, 9]), (9.5, [-1.5, 0, 4.5]),
                              (11, [0, 0, 0]), (13, [0, 0, 0])]:
        np.testing.assert_allclose(program.sample(elapsed)[0], expected)
    for boundary in (2, 5, 8, 11):
        np.testing.assert_allclose(program.sample(boundary - 1e-8)[0],
                                   program.sample(boundary)[0], atol=1e-7)


def test_both_program_repeats_step_then_ramp():
    program = FieldSequence('both', [5, 0, 0], [10, 0, 0], repeats=2)
    assert program.duration_s == 54
    assert program.sample(0)[1].sequence == 'step'
    assert program.sample(10)[1].sequence == 'ramp'
    assert program.sample(27)[1].cycle == 2
    np.testing.assert_allclose(program.sample(54)[0], [0, 0, 0])


@pytest.mark.parametrize('hold_s', [2.0, 0.5])
def test_ramp_holds_exact_peaks_before_continuing(hold_s):
    program = FieldSequence('ramp', [6, -3, 0], [-3, 0, 9], ramp_hold_s=hold_s)
    assert program.duration_s == 13 + 2 * hold_s
    for start, expected, label in [(5, [6, -3, 0], 'level_1_hold'),
                                    (8 + hold_s, [-3, 0, 9], 'level_2_hold')]:
        for elapsed in [start, start + hold_s / 2, start + hold_s - 1e-8]:
            field, segment = program.sample(elapsed)
            np.testing.assert_allclose(field, expected)
            assert segment.label == label
            assert not segment.ramp
        np.testing.assert_allclose(program.sample(start + hold_s)[0], expected)
        assert program.sample(start + hold_s)[1].ramp
    for segment in program.segments[1:]:
        np.testing.assert_allclose(program.sample(segment.start_s - 1e-8)[0],
                                   program.sample(segment.start_s)[0], atol=1e-7)
    assert program.sample(program.duration_s)[1] is None


@pytest.mark.parametrize('kwargs', [
    {'sequence': 'invalid'}, {'level_1': [1, 2]}, {'level_2': [0, float('nan'), 0]},
    {'ramp_duration_s': 0}, {'step_hold_s': -1}, {'repeats': 0}, {'repeats': 1.5},
    {'ramp_hold_s': -1}, {'ramp_hold_s': float('nan')},
    {'ramp_hold_s': float('inf')},
])
def test_invalid_program_is_rejected(kwargs):
    args = {'sequence': 'both', 'level_1': [5, 0, 0], 'level_2': [10, 0, 0]}
    args.update(kwargs)
    with pytest.raises(ValueError):
        FieldSequence(**args)
