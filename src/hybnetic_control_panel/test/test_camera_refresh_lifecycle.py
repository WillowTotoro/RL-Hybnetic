"""Exercise tab switching with a deterministic Tk timer queue, without hardware."""
from types import SimpleNamespace
from unittest.mock import MagicMock

from hybnetic_control_panel.control_panel import ControlPanelGUI


class Timers:
    def __init__(self):
        self.pending = {}
        self.serial = 0

    def after(self, delay, callback):
        self.serial += 1
        self.pending[self.serial] = callback
        return self.serial

    def after_cancel(self, timer_id):
        del self.pending[timer_id]

    def tick(self):
        callbacks = list(self.pending.values())
        self.pending.clear()
        for callback in callbacks:
            callback()


def panel():
    gui = ControlPanelGUI.__new__(ControlPanelGUI)
    gui.root = Timers()
    gui.node = SimpleNamespace(
        _pos_tab_active=False, lock=MagicMock(), _tracker_pose=None,
        _omega=0.0, rotating_status='idle', actual_field=[0.0]*3,
        _actual_coil_current=0.0)
    gui._on_pos_tab = False
    gui._camera_after_id = None
    gui._get_debug_image = lambda: None
    gui._recording = gui._exp_recording = False
    gui._pos_target_px = None
    for name in ('axis', 'omega_disp', 'track_x', 'track_y', 'track_theta',
                 'solver', 'coil', 'status'):
        attr = '_pos_omega_disp' if name == 'omega_disp' else f'_pos_{name}_var'
        setattr(gui, attr, MagicMock())
    gui._pos_field_vars = [MagicMock() for _ in range(3)]
    return gui


def test_rapid_leave_and_reenter_keeps_one_refresh_loop():
    gui = panel()
    gui._set_camera_visible(True)
    for _ in range(100):
        gui._set_camera_visible(False)
        assert not gui.root.pending
        assert not gui.node._pos_tab_active
        gui._set_camera_visible(True)
        assert len(gui.root.pending) == 1
        gui.root.tick()
        assert len(gui.root.pending) == 1
    gui._set_camera_visible(False)
    gui.root.tick()
    assert not gui.root.pending


def test_repeated_visibility_events_do_not_duplicate_timer():
    gui = panel()
    for _ in range(100):
        gui._set_camera_visible(True)
    assert len(gui.root.pending) == 1
    gui.root.tick()
    assert len(gui.root.pending) == 1
