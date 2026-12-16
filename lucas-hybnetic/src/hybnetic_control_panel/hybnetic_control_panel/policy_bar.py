"""Status + human-takeover strip for hybnetic_policy_control's policy_controller.

Shows the controller's ``/hybnetic/policy/status`` and toggles
``/hybnetic/policy/override`` (True = the human has control). HALT and
Emergency Stop also take over, so a policy never resumes on its own after
the operator stopped the robot.
"""
import time
import tkinter as tk
from tkinter import ttk

from std_msgs.msg import Bool, String

_STALE_S = 2.0
_COLOURS = {
    'ACTIVE': '#2e7d32',
    'HUMAN': '#cc6600',
    'FAULT': '#cc0000',
    'WAITING': '#555555',
    'DISABLED': '#555555',
}


class PolicyBar:
    """One row of widgets; call refresh() from the GUI's periodic update."""

    def __init__(self, parent, node):
        self._node = node
        self._status = None            # (text, monotonic receipt time)
        self._human = False
        self._pub = node.create_publisher(Bool, '/hybnetic/policy/override', 1)
        node.create_subscription(String, '/hybnetic/policy/status', self._cb_status, 1)

        frame = ttk.Frame(parent)
        frame.pack(fill='x', padx=10, pady=(0, 6))
        ttk.Label(frame, text='Policy:').pack(side='left')
        self._label_var = tk.StringVar(value='no policy controller running')
        self._label = tk.Label(frame, textvariable=self._label_var, fg='#555555',
                               anchor='w', width=70)
        self._label.pack(side='left', padx=6)
        self._btn = tk.Button(frame, text='Take over', width=18,
                              bg='#cc6600', fg='white', command=self.toggle)
        self._btn.pack(side='right')

    def _cb_status(self, msg):
        self._status = (msg.data, time.monotonic())

    def _publish(self):
        self._pub.publish(Bool(data=self._human))
        if self._human:
            self._btn.config(text='Hand back to policy', bg='#2e7d32')
        else:
            self._btn.config(text='Take over', bg='#cc6600')

    def toggle(self):
        self._human = not self._human
        self._publish()

    def take_over(self):
        """Force human control (used by HALT / Emergency Stop)."""
        self._human = True
        self._publish()

    def refresh(self):
        status = self._status
        if status is None or time.monotonic() - status[1] > _STALE_S:
            self._label_var.set('no policy controller running')
            self._label.config(fg='#555555')
            return
        text = status[0]
        self._label_var.set(text)
        self._label.config(fg=_COLOURS.get(text.split(' ', 1)[0], '#555555'))
