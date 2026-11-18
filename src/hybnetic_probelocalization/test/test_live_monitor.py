import math

import pytest

from hybnetic_probelocalization.live_monitor import History, ProbeClock, arguments


def test_interpolation_and_gaps():
    history = History()
    history.add(1.0, 2)
    history.add(1.1, 4)
    match = history.at(1.025, 0.1)
    assert match.mode == 'interp'
    assert match.value == pytest.approx(2.5)
    assert match.before_ms == pytest.approx(25)
    assert match.after_ms == pytest.approx(75)
    assert history.at(2, 0.1) is None


def test_nearest_does_not_extrapolate():
    history = History()
    assert history.at(1, 0.1) is None
    history.add(1, 3)
    match = history.at(1.05, 0.1)
    assert match.value == 3 and match.mode == 'nearest'
    history.add(1.1, math.nan)
    assert history.at(1.05, 0.1) is None


def test_continuous_angles_are_not_wrapped():
    history = History()
    history.add(1, 2 * math.pi - 0.1)
    history.add(2, 2 * math.pi + 0.1)
    assert history.at(1.5, 1).value == pytest.approx(2 * math.pi)


def test_receipt_health_is_independent_of_probe_matching():
    history = History()
    assert history.status(10) == 'never received'
    history.add(10, 0.0)
    assert history.at(9, 0.1) is None
    assert history.status(10.025) == 'received=1, age=25 ms'
    history.add(10.1, math.nan)
    assert history.at(10.1, 0.1) is None
    assert history.status(10.2) == 'received=2, age=100 ms, last value nonfinite'
    history.add(10.3, 0.0)
    assert history.at(10.3, 0.1).value == 0.0
    assert history.status(10.3) == 'received=3, age=0 ms'


def test_clock_preserves_spacing_despite_later_serial_backlog():
    clock = ProbeClock()
    assert clock.map(1000, 10) == 10
    assert clock.map(1020, 10.1) == pytest.approx(10.02)
    assert clock.map(1040, 10.1) == pytest.approx(10.04)
    epoch = clock.epoch
    assert clock.map(5, 11) == 11
    assert clock.epoch == epoch + 1


def test_clock_improves_minimum_delay_estimate():
    clock = ProbeClock()
    clock.map(1000, 10.1)
    assert clock.map(1020, 10.05) == pytest.approx(10.05)
    assert clock.map(1040, 10.1) == pytest.approx(10.07)


@pytest.mark.parametrize('option,value', [('--print-hz', '0'), ('--max-gap-ms', 'nan'),
                                         ('--holdback-ms', '-1')])
def test_invalid_arguments(option, value):
    with pytest.raises(SystemExit):
        arguments([option, value])
