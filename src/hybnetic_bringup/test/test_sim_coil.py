"""Ideal coil state and launch selection regression checks."""

import math
import importlib.util
from pathlib import Path

import pytest

from hybnetic_bringup.sim_coil import IdealCoil


def test_initial_current_and_held_bipolar_commands():
    coil = IdealCoil()
    assert coil.current_a == 0.0
    for value in (2.5, -1.2, 0.0):
        assert coil.command(value)
        assert coil.current_a == value


def test_invalid_command_preserves_last_state():
    coil = IdealCoil()
    coil.command(1.5)
    for value in (math.nan, math.inf, -math.inf):
        assert not coil.command(value)
        assert coil.current_a == 1.5


def test_launch_selects_only_one_coil_backend(monkeypatch, tmp_path):
    pytest.importorskip('launch_ros')
    from launch import LaunchContext
    from launch_ros.actions import Node
    from launch.utilities import normalize_to_list_of_substitutions, perform_substitutions

    monkeypatch.setenv('ROS_LOG_DIR', str(tmp_path))
    path = Path(__file__).parents[1] / 'launch' / 'bringup.launch.py'
    spec = importlib.util.spec_from_file_location('bringup', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    nodes = [item for item in module.generate_launch_description().entities
             if isinstance(item, Node)]
    for hardware, coil in [('false', 'false'), ('false', 'true'),
                           ('true', 'false'), ('true', 'true')]:
        context = LaunchContext()
        context.launch_configurations.update(hardware=hardware, coil=coil)
        selected = {}
        for node in nodes:
            executable = perform_substitutions(
                context, normalize_to_list_of_substitutions(node.node_executable))
            if executable in ('sim_coil', 'coil_canopen_node'):
                selected[executable] = node.condition.evaluate(context)
        assert selected == {
            'sim_coil': hardware == 'false' and coil == 'false',
            'coil_canopen_node': coil == 'true',
        }
