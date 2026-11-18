"""Check panel unit conversion without creating a GUI or running ROS discovery."""
import math
from types import SimpleNamespace

import pytest

from hybnetic_control_panel.tip_control_tab import TipControlTab, display_to_si, readable_value


@pytest.mark.parametrize('key,value,expected', [
    ('position_z', 50.0, 0.05),
    ('dipole_x', -10.0, -0.01),
    ('desired_torque', 0.1, 0.0001),
    ('kp', 0.1, 0.0001),
    ('ki', 0.2, 0.0002),
    ('torque_max', 0.2, 0.0002),
    ('field_max', 20.0, 0.02),
    ('parallel_field', 5.0, 0.005),
    ('field_tolerance', 1.0, 0.001),
    ('desired_angle', 90.0, math.pi / 2),
    ('joystick_angle_min', 90.0, math.pi / 2),
    ('joystick_angle_max', 270.0, 3 * math.pi / 2),
    ('current_max', 10.0, 10.0),
])
def test_entries_convert_to_si(key, value, expected):
    assert display_to_si(key, value) == pytest.approx(expected)


def test_parameter_request_contains_si_vectors_and_scalars():
    tab = TipControlTab.__new__(TipControlTab)
    entries = {'position_x': 5.0, 'position_y': 0.0, 'position_z': 50.0,
               'dipole_x': -10.0, 'dipole_y': 0.0, 'dipole_z': 0.0,
               'angle': 90.0, 'desired_angle': 45.0, 'desired_torque': 0.1,
               'parallel_field': 5.0}
    tab.vars = {key: SimpleNamespace(get=lambda value=value: str(value))
                for key, value in entries.items()}
    tab.input_mode = SimpleNamespace(get=lambda: 'torque')
    tab.pose_source = SimpleNamespace(get=lambda: 'manual')
    tab.joystick_enabled = SimpleNamespace(get=lambda: False)
    tab.polarity_confirmed = SimpleNamespace(get=lambda: False)
    params, values = tab._parameters()
    np_position = values['tip.position']
    assert np_position == pytest.approx([0.005, 0.0, 0.05])
    assert values['tip.dipole_local'] == pytest.approx([-0.01, 0.0, 0.0])
    assert values['tip.angle'] == pytest.approx(math.pi / 2)
    by_name = {param.name: param.value for param in params}
    assert by_name['tip.desired_torque'].double_value == pytest.approx(0.0001)
    assert by_name['tip.parallel_field'].double_value == pytest.approx(0.005)
    assert list(by_name['tip.position'].double_array_value) == pytest.approx([0.005, 0.0, 0.05])


def test_readout_uses_decimal_engineering_units_without_negative_zero():
    assert readable_value(0.007854, 1000) == '+7.854'
    assert readable_value(0.0001, 1000) == '+0.100'
    assert readable_value(-1e-12, 1000) == '+0.000'


def test_camera_source_and_polarity_are_typed_parameters():
    tab = TipControlTab.__new__(TipControlTab)
    tab.vars = {f'{prefix}_{axis}': SimpleNamespace(get=lambda: '1.0')
                for prefix in ('position', 'dipole') for axis in 'xyz'}
    tab.input_mode = SimpleNamespace(get=lambda: 'orientation')
    tab.pose_source = SimpleNamespace(get=lambda: 'camera')
    tab.joystick_enabled = SimpleNamespace(get=lambda: False)
    tab.polarity_confirmed = SimpleNamespace(get=lambda: True)
    params, _ = tab._parameters()
    by_name = {p.name: p.value for p in params}
    assert by_name['tip.pose_source'].string_value == 'camera'
    assert by_name['tip.camera_polarity_confirmed'].bool_value is True


def test_camera_source_change_cancels_pending_activation():
    from unittest.mock import Mock
    tab = TipControlTab.__new__(TipControlTab)
    tab.active = False
    tab.pending = object()
    tab._generation = 3
    tab.node = Mock()
    tab.status = Mock()
    tab._pose_source_changed()
    assert tab._generation == 4
    tab.node.set_mode.assert_called_once_with('off')


def test_hardware_apply_submits_configuration_with_manual_y():
    from unittest.mock import MagicMock
    tab = TipControlTab.__new__(TipControlTab)
    tab.node = MagicMock()
    tab.node.hardware_mode = True
    tab.node.control_atomic_param_client.service_is_ready.return_value = True
    tab.pending = None
    tab._generation = 0
    tab.status = MagicMock()
    tab.apply_button = MagicMock()
    entries = {'position_x': '0', 'position_y': '17', 'position_z': '50',
               'dipole_x': '10', 'dipole_y': '0', 'dipole_z': '0'}
    tab.vars = {key: SimpleNamespace(get=lambda v=value: v) for key, value in entries.items()}
    tab.input_mode = SimpleNamespace(get=lambda: 'orientation')
    tab.pose_source = SimpleNamespace(get=lambda: 'camera')
    tab.joystick_enabled = SimpleNamespace(get=lambda: False)
    tab.polarity_confirmed = SimpleNamespace(get=lambda: True)
    tab._camera_pose = lambda: ([0.012, 0.099, 0.034], 0.7, 1.0)
    tab.apply()
    assert tab.pending is not None
    request = tab.node.control_atomic_param_client.call_async.call_args.args[0]
    params = {p.name: p.value for p in request.parameters}
    assert params['tip.position'].double_array_value[1] == pytest.approx(0.017)
    assert tab.node.mode == 'tip_control'


def test_field_position_uses_same_applied_y_as_camera_tip_controller():
    import threading
    import time
    from unittest.mock import Mock
    from hybnetic_control_panel.control_panel import ControlPanelNode
    node = SimpleNamespace(
        lock=threading.Lock(), mode='tip_control', target_position=[0.0, 0.017, 0.05],
        _pending_halt=False, _pending_go_safe=False,
        _pending_coil_enable=False, _pending_coil_disable=False,
        _pos_ctrl_enabled=False, _pos_tab_active=False, tip_pose_source='camera',
        tip_camera_pose=([0.012, 0.099, 0.034], 0.7, 1.0),
        tip_camera_received=time.monotonic(), pub_position=Mock(),
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=1_000_000_000)))
    ControlPanelNode._timer_publish(node)
    msg = node.pub_position.publish.call_args.args[0]
    assert [msg.x, msg.y, msg.z] == pytest.approx([0.012, 0.017, 0.034])
