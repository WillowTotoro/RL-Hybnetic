"""Regression checks for live rotating-field solution handoffs."""
import itertools
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from field_model import rotating_mode as mode
from field_model.rotating_field_solver import RotatingSolution, eval_field, precompute_phasors


def solution(dirs=(1, -1, 1, -1)):
    return RotatingSolution(
        phi=np.array([0.3, -0.5, 1.2, -0.8, 0.7]), I0=2.0,
        dirs=np.array(dirs), cost=0.0, p_T=np.array([0.0, 0.135, 0.0]),
        rot_axis=np.array([0.0, 0.0, 1.0]), e1=np.array([1.0, 0.0, 0.0]))


@pytest.mark.parametrize('dirs', [d for d in itertools.product((-1, 1), repeat=4)
                                  if abs(sum(d)) != 2])
def test_repeated_handoffs_preserve_entire_field_cycle(dirs):
    opt = solution(dirs)
    original_phi = opt.phi.copy()
    runtime = mode._runtime_solution(opt)
    phasors = precompute_phasors(opt.p_T)
    elapsed_phase = 0.0
    for step in range(30):
        advance = 0.31 + 0.17 * step
        elapsed_phase += advance
        old_angles = runtime.phi[:4] + runtime.dirs * advance
        # Equivalent wrapped motor angles must not alter the handoff.
        old_angles = (old_angles + np.pi) % (2 * np.pi) - np.pi
        runtime = mode._runtime_solution(opt, old_angles)
        for theta in np.linspace(0.0, 2 * np.pi, 17):
            expected = eval_field(theta + elapsed_phase, opt.phi, opt.I0, opt.dirs, *phasors)
            actual = eval_field(theta, runtime.phi, runtime.I0, runtime.dirs, *phasors)
            np.testing.assert_allclose(actual, expected, atol=1e-12)
    np.testing.assert_array_equal(opt.phi, original_phi)


class Time:
    def __init__(self, seconds):
        self.nanoseconds = int(seconds * 1e9)

    def __sub__(self, other):
        return Time((self.nanoseconds - other.nanoseconds) * 1e-9)


@pytest.fixture
def controller(monkeypatch):
    # Exercise the real controller without ROS discovery or a background worker.
    monkeypatch.setattr(mode.threading, 'Thread', Mock())
    monkeypatch.setattr(mode.rclpy, 'ok', lambda: True)
    params = {}
    node = Mock()
    node.mode = 'rotating'
    node.declare_parameter.side_effect = lambda key, value: params.setdefault(key, value)
    node.get_parameter.side_effect = lambda key: SimpleNamespace(value=params[key])
    node.get_clock().now.return_value = Time(0)
    ctrl = mode.RotatingModeController(node, Mock(), Mock())
    ctrl._opt_sol = solution()
    ctrl._sol = mode._runtime_solution(ctrl._opt_sol)
    ctrl._omega = 0.6
    ctrl._p_T = ctrl._opt_sol.p_T.copy()
    node.get_clock().now.return_value = Time(7)
    return ctrl


def run_one_solve(ctrl, monkeypatch, during_solve=lambda: None):
    def solve(*args, **kwargs):
        during_solve()
        ctrl._solver_running = False
        return solution()
    monkeypatch.setattr(mode, 'solve_rotating_sequence', solve)
    ctrl._solve_trigger.set()
    ctrl._solver_loop()
    ctrl.node.get_logger().error.assert_not_called()


def test_gui_speed_update_preserves_phase_and_seed(controller):
    c = controller
    seed = c._opt_sol.phi.copy()
    before = c._sol.phi + np.r_[c._sol.dirs, 1] * c._omega * 7
    c.on_param('rotating.omega', 1.7)
    after = c._sol.phi + np.r_[c._sol.dirs, 1] * c._omega * 7
    np.testing.assert_allclose(after, before, atol=1e-12)
    np.testing.assert_array_equal(c._opt_sol.phi, seed)


def test_handoff_uses_speed_and_phase_at_completion(controller, monkeypatch):
    c = controller
    expected = c._sol.phi + np.r_[c._sol.dirs, 1] * c._omega * 7

    def change_speed():
        c.on_param('rotating.omega', 1.7)
        c.node.get_clock().now.return_value = Time(9)

    expected += np.r_[c._sol.dirs, 1] * 1.7 * 2
    run_one_solve(c, monkeypatch, change_speed)
    np.testing.assert_allclose(np.cos(c._sol.phi), np.cos(expected), atol=1e-12)
    np.testing.assert_allclose(np.sin(c._sol.phi), np.sin(expected), atol=1e-12)


def test_request_during_solve_is_not_lost(controller, monkeypatch):
    run_one_solve(controller, monkeypatch, lambda: controller.on_param('rotating.B_mag', 0.006))
    assert controller._solve_trigger.is_set()


@pytest.mark.parametrize('restart', [False, True])
def test_inflight_result_cannot_survive_deactivation(controller, monkeypatch, restart):
    def stop():
        controller.on_deactivate()
        if restart:
            controller.on_activate()
        else:
            controller.node.mode = 'off'
    run_one_solve(controller, monkeypatch, stop)
    assert controller._sol is None
    assert controller._opt_sol is None
    if restart:
        assert controller._solve_trigger.is_set()


def test_cold_result_does_not_share_runtime_phases(controller, monkeypatch):
    controller._sol = None
    controller._opt_sol = None
    run_one_solve(controller, monkeypatch)
    seed = controller._opt_sol.phi.copy()
    controller._submode = mode._MODE_ROTATE
    controller.node.get_clock().now.return_value = Time(12)
    controller.on_omega(1.2)
    np.testing.assert_array_equal(controller._opt_sol.phi, seed)
    assert not np.shares_memory(controller._sol.phi, controller._opt_sol.phi)


def test_apply_during_full_alignment_keeps_alignment(controller, monkeypatch):
    controller._submode = mode._MODE_ALIGN
    run_one_solve(controller, monkeypatch)
    assert controller._submode == mode._MODE_ALIGN
