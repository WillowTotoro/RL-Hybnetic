"""Manual or camera-pose tip control for simulated and hardware actuators."""
import math
import time
import tkinter as tk
from tkinter import ttk

from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import GetParameters, SetParametersAtomically


# User-facing quantities use mm, mT, N·mm and mA·m²; ROS stays in SI.
_DISPLAY_TO_SI = {
    **{f'position_{axis}': 0.001 for axis in 'xyz'},
    **{f'dipole_{axis}': 0.001 for axis in 'xyz'},
    'angle': math.pi / 180.0,
    'desired_angle': math.pi / 180.0,
    'joystick_angle_min': math.pi / 180.0,
    'joystick_angle_max': math.pi / 180.0,
    'desired_torque': 0.001,
    'kp': 0.001,
    'ki': 0.001,
    'torque_max': 0.001,
    'field_max': 0.001,
    'parallel_field': 0.001,
    'field_tolerance': 0.001,
}


def display_to_si(key, value):
    """Convert a labelled panel entry to the controller's SI parameter units."""
    return value * _DISPLAY_TO_SI.get(key, 1.0)


def readable_value(value, scale=1.0):
    """Format scaled telemetry with decimals and suppress rounded negative zero."""
    rounded = round(value * scale, 3)
    return f'{0.0 if rounded == 0.0 else rounded:+.3f}'


class TipControlTab:
    """Edit manual pose and control inputs and preview modelled results."""

    def __init__(self, parent, node):
        """Build controls and a planar field/axis diagram."""
        self.node = node
        self.active = False
        self.visible = False
        self.pending = None
        self.applied = None
        self._generation = 0
        self._apply_error = None
        self._video_set_client = node.create_client(
            SetParametersAtomically, '/flir_tracker/set_parameters_atomically')
        self._video_get_client = node.create_client(GetParameters, '/flir_tracker/get_parameters')
        self._video_pending = None
        self._video_poll_at = 0.0
        self._video_recording = False
        self._video_known = False
        self.vars = {}
        self.status = tk.StringVar(value='Set the manual device pose, then Apply & Start.')
        ttk.Label(parent, text=('Manual / camera device pose • '
                               + ('hardware' if node.hardware_mode else 'simulated actuators')
                               + ' • X–Z plane'),
                  font=('', 11, 'bold')).grid(row=0, column=0, columnspan=2, sticky='w')
        ttk.Label(parent, text='Camera mode uses tracked X/Z and angle; enter Y manually below, then Apply.\n'
                  '0° points along +Z; +90° points along +X. Positive torque is about +Y.',
                  wraplength=780).grid(row=1, column=0, columnspan=2, sticky='w', pady=(4, 8))
        controls = ttk.Frame(parent)
        controls.grid(row=2, column=0, sticky='nw', padx=(0, 15))
        preview = ttk.Frame(parent)
        preview.grid(row=2, column=1, sticky='nw')
        self.pose_source = tk.StringVar(value='manual')
        self.polarity_confirmed = tk.BooleanVar(value=False)
        self.pose_readout = tk.StringVar(value='Camera: waiting for black body + coloured marker.')
        ttk.Label(controls, text='Pose source').grid(row=0, column=0, sticky='w')
        selector = ttk.Combobox(controls, textvariable=self.pose_source,
                                values=('manual', 'camera'), state='readonly', width=13)
        selector.grid(row=0, column=1, sticky='w')
        selector.bind('<<ComboboxSelected>>', self._pose_source_changed)
        ttk.Checkbutton(controls, text='Signed dipole polarity verified',
                        variable=self.polarity_confirmed).grid(row=1, column=0, columnspan=2, sticky='w')
        self.joystick_enabled = tk.BooleanVar(value=False)
        ttk.Checkbutton(controls, text='Joystick twist controls target rate (Apply)',
                        variable=self.joystick_enabled).grid(row=2, column=0, columnspan=2, sticky='w')
        row = 3
        for label, keys, defaults in (
            ('Magnet centre (mm): x / Y (manual) / z', ['position_x', 'position_y', 'position_z'],
             ['0.0', '-50.0', '50.0']),
            ('Local dipole (mA·m²): x / y / z', ['dipole_x', 'dipole_y', 'dipole_z'],
             ['-10.0', '0.0', '0.0']),
        ):
            ttk.Label(controls, text=label).grid(row=row, column=0, sticky='w')
            entries = ttk.Frame(controls)
            entries.grid(row=row + 1, column=0, columnspan=2, sticky='w', pady=(2, 6))
            for key, default in zip(keys, defaults):
                var = self.vars[key] = tk.StringVar(value=default)
                entry = ttk.Entry(entries, textvariable=var, width=10)
                entry.pack(side='left', padx=(0, 4))
                entry.bind('<Return>', lambda _event: self.apply())
            row += 2
        ttk.Label(controls, text='Input').grid(row=row, column=0, sticky='w')
        self.input_mode = tk.StringVar(value='orientation')
        ttk.Combobox(controls, textvariable=self.input_mode, values=('orientation', 'torque'),
                     state='readonly', width=13).grid(row=row, column=1, sticky='w')
        row += 1
        for key, label, default in (
            ('angle', 'Manual device angle (°)', '0.0'),
            ('desired_angle', 'Desired / initial joystick angle (°)', '180.0'),
            ('joystick_angle_min', 'Joystick minimum angle (°)', '30.0'),
            ('joystick_angle_max', 'Joystick maximum angle (°)', '330.0'),
            ('desired_torque', 'Direct torque Y (N·mm)', '0.1'),
            ('kp', 'Kp (N·mm / rad)', '0.1'),
            ('ki', 'Ki (N·mm / rad s)', '0.05'),
            ('integral_limit', 'Integral limit (rad s)', '2.0'),
            ('torque_max', 'Torque limit (N·mm)', '0.3'),
            ('field_max', 'Field limit (mT)', '80.0'),
            ('parallel_field', 'Holding field (mT)', '5.0'),
            ('current_max', 'Current limit (A, ≤10)', '10.0'),
            ('motor_speed_max', 'Motor target slew (rad/s)', '1.0'),
            ('current_slew_max', 'Current slew limit (A/s)', '5.0'),
            ('field_tolerance', 'PI field tolerance (mT)', '1.0'),
        ):
            ttk.Label(controls, text=label).grid(row=row, column=0, sticky='w', pady=1)
            var = self.vars[key] = tk.StringVar(value=default)
            entry = ttk.Entry(controls, textvariable=var, width=13)
            entry.grid(row=row, column=1, sticky='w', pady=1)
            entry.bind('<Return>', lambda _event: self.apply())
            row += 1
        ttk.Label(controls, text='Axis points from black body toward the marker.\n'
                  'Dipole +m points toward marker; −m away.\n'
                  'Axial dipole: [signed m, 0, 0]. Apply resets PI.\n'
                  'Holding field remains along the dipole at zero torque.',
                  wraplength=330).grid(row=row, column=0, columnspan=2, sticky='w', pady=6)
        buttons = ttk.Frame(controls)
        buttons.grid(row=row + 1, column=0, columnspan=2, sticky='w')
        self.apply_button = ttk.Button(buttons, text='Apply & Start / Update', command=self.apply)
        self.apply_button.pack(side='left', padx=(0, 6))
        ttk.Button(buttons, text='Stop (hold actuators)', command=self.stop).pack(side='left')
        self.video_status = tk.StringVar(value='Video: waiting for FLIR tracker')
        self.video_button = ttk.Button(preview, text='Start video',
                                       command=self._toggle_video, state='disabled')
        self.video_button.pack(anchor='w', pady=4)
        ttk.Label(preview, textvariable=self.video_status, wraplength=380).pack(anchor='w')
        ttk.Label(preview, textvariable=self.pose_readout, wraplength=380).pack(anchor='w', pady=4)
        self.canvas = tk.Canvas(preview, width=380, height=260, background='white',
                                highlightthickness=1, highlightbackground='#bbb')
        self.canvas.pack()
        ttk.Label(preview, text='Red: marker end    Green: target axis\n'
                  'Purple: requested field    Blue: modelled field\n'
                  'Arrow lengths are scaled to the field limit.',
                  wraplength=380).pack(anchor='w', pady=6)
        self.readout = tk.StringVar(value='No tip-control result yet.')
        ttk.Label(preview, textvariable=self.readout, font=('Courier', 10),
                  justify='left', wraplength=380).pack(anchor='w', pady=4)
        ttk.Label(parent, textvariable=self.status, wraplength=780, justify='left').grid(
            row=3, column=0, columnspan=2, sticky='w', pady=(8, 0))
        self._draw(None, [0.0] * 3, [0.0] * 3)

    def _toggle_video(self):
        if self._video_pending is not None or not self._video_known:
            return
        if not self._video_set_client.service_is_ready():
            self._video_known = False
            self.video_status.set('Video: FLIR tracker unavailable')
            self.video_button.configure(state='disabled')
            return
        start = not self._video_recording
        values = {'record_raw': start}
        if start:
            values['record_overlay'] = True
        params = [Parameter(name=name, value=ParameterValue(
            type=ParameterType.PARAMETER_BOOL, bool_value=value))
            for name, value in values.items()]
        future = self._video_set_client.call_async(
            SetParametersAtomically.Request(parameters=params))
        self._video_pending = (future, 'set', time.monotonic(), start)
        self.video_button.configure(state='disabled')
        self.video_status.set('Starting video…' if start else 'Stopping / finalizing video…')

    def _refresh_video(self):
        now = time.monotonic()
        if self._video_pending is not None:
            future, kind, started, requested = self._video_pending
            if not future.done() and now - started < 3.0:
                return
            self._video_pending = None
            try:
                if not future.done():
                    future.cancel()
                    raise RuntimeError('FLIR tracker response timed out')
                response = future.result()
                if kind == 'set':
                    if not response.result.successful:
                        raise RuntimeError(response.result.reason)
                    self._video_recording = requested
                else:
                    if (not response.values
                            or response.values[0].type != ParameterType.PARAMETER_BOOL):
                        raise RuntimeError('Tracker recording parameter unavailable')
                    self._video_recording = response.values[0].bool_value
                self._video_known = True
                self.video_button.configure(state='normal', text=(
                    'Stop video' if self._video_recording else 'Start video'))
                self.video_status.set('Recording axes video → ~/hybnetic_recordings/'
                                      if self._video_recording else
                                      'Video idle / finalizing. Files: ~/hybnetic_recordings/')
                self._video_poll_at = now + (0.2 if kind == 'set' else 1.0)
            except Exception as exc:
                self._video_known = False
                self.video_button.configure(state='disabled')
                self.video_status.set(f'Video: {exc}')
                self._video_poll_at = now + 3.0
        if self._video_pending is None and now >= self._video_poll_at:
            self._video_poll_at = now + 1.0
            if not self._video_get_client.service_is_ready():
                self._video_known = False
                self.video_button.configure(state='disabled')
                self.video_status.set('Video: start the FLIR tracker first')
                return
            future = self._video_get_client.call_async(
                GetParameters.Request(names=['record_raw']))
            self._video_pending = (future, 'get', now, None)

    def _pose_source_changed(self, _event=None):
        # A source selection is configuration, never an implicit restart.
        if self.active or self.pending is not None:
            self.stop()
        self.status.set('Pose source changed. Apply & Start when ready.')

    def _camera_pose(self):
        with self.node.lock:
            pose = self.node.tip_camera_pose
            received = self.node.tip_camera_received
        now = self.node.get_clock().now().nanoseconds * 1e-9
        if (pose is None or received is None or not 0.0 <= now - pose[2] <= 1.0
                or time.monotonic() - received > 1.0):
            return None
        return pose

    def _parameters(self):
        values = {key: display_to_si(key, float(var.get())) for key, var in self.vars.items()}
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError('All entries must be finite numbers.')
        result = {
            'tip.joystick_enabled': self.joystick_enabled.get(),
            'tip.position': [values[f'position_{c}'] for c in 'xyz'],
            'tip.dipole_local': [values[f'dipole_{c}'] for c in 'xyz'],
            'tip.input_mode': self.input_mode.get(),
            'tip.pose_source': self.pose_source.get(),
            'tip.camera_polarity_confirmed': self.polarity_confirmed.get(),
        }
        for key, value in values.items():
            if key.startswith(('position_', 'dipole_')):
                continue
            result[f'tip.{key}'] = value
        params = []
        for name, value in result.items():
            if isinstance(value, bool):
                pv = ParameterValue(type=ParameterType.PARAMETER_BOOL, bool_value=value)
            elif isinstance(value, list):
                pv = ParameterValue(type=ParameterType.PARAMETER_DOUBLE_ARRAY, double_array_value=value)
            elif isinstance(value, str):
                pv = ParameterValue(type=ParameterType.PARAMETER_STRING, string_value=value)
            else:
                pv = ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=value)
            params.append(Parameter(name=name, value=pv))
        return params, result

    def apply(self):
        """Apply all parameters atomically, then activate after acknowledgement."""
        if self.pending is not None:
            self.status.set('Waiting for the previous configuration request to finish.')
            return
        try:
            params, values = self._parameters()
            if values['tip.pose_source'] == 'camera':
                if not values['tip.camera_polarity_confirmed']:
                    raise ValueError('Set signed dipole polarity and confirm it before starting.')
                if self._camera_pose() is None:
                    raise ValueError('Camera pose missing/stale. Start tip tracking and check calibration.')
        except ValueError as exc:
            self._apply_error = str(exc)
            self.status.set(self._apply_error)
            return
        from rcl_interfaces.srv import SetParametersAtomically
        client = self.node.control_atomic_param_client
        if not client.service_is_ready():
            self._apply_error = 'Waiting for /control_mode parameter service.'
            self.status.set(self._apply_error)
            return
        with self.node.lock:
            self.node.mode = 'tip_control'  # silence the panel's manual actuator publisher
        self._generation += 1
        self._apply_error = None
        self.pending = (client.call_async(SetParametersAtomically.Request(parameters=params)),
                        values, self._generation)
        self.status.set('Applying tip-control configuration…')
        self.apply_button.config(state='disabled')

    def enter(self):
        """Suppress manual actuator publishing while this tab owns inputs."""
        self.visible = True
        with self.node.lock:
            self.node.mode = 'tip_control'

    def leave(self):
        """Stop the experiment when selecting another tab."""
        self.visible = False
        self.stop()

    def stop(self):
        """Stop dispatch and prevent a pending Apply from restarting the tab."""
        self._generation += 1
        self._apply_error = None
        self.node.set_mode('off')
        self.active = False
        self.status.set('Stopped. Actuator positions and coil command are held.')

    def refresh(self, angles, current):
        """Poll service completion and refresh diagnostic widgets on the GUI thread."""
        self._refresh_video()
        if self.pending is not None:
            future, values, generation = self.pending
            if future.done():
                self.pending = None
                self.apply_button.config(state='normal')
                try:
                    result = future.result().result
                    if not result.successful:
                        self._apply_error = f'Apply rejected: {result.reason}'
                        self.status.set(self._apply_error)
                    elif self.visible and generation == self._generation:
                        self._apply_error = None
                        self.applied = values
                        self.active = True
                        with self.node.lock:
                            self.node.target_position = list(values['tip.position'])
                            self.node.tip_pose_source = values['tip.pose_source']
                            self.node.tip_status = 'Starting tip control…'
                            self.node.tip_failed = False
                        # Activation follows the accepted configuration so Stop
                        # during an in-flight Apply cannot start the actuators.
                        self.node.set_mode('tip_control')
                        self.status.set(f"Running with {values['tip.pose_source']} device pose.")
                    # Cancelled configuration requests carry no mode change;
                    # completion must not stop a newly selected control mode.
                except Exception as exc:
                    self._apply_error = f'Apply failed: {exc}'
                    self.status.set(self._apply_error)
        with self.node.lock:
            requested = list(self.node.tip_requested_torque)
            torque = list(self.node.tip_modelled_torque)
            desired_field = list(self.node.tip_desired_field)
            field = list(self.node.tip_modelled_field)
            target_angle = self.node.tip_target_angle
            status = self.node.tip_status
            failed = self.node.tip_failed
        if self.active:
            self.status.set(self._apply_error or status)
            if failed:
                self.active = False

        # Poll pending requests above even while hidden, but skip widget rendering.
        if not self.visible:
            return

        pose = self._camera_pose()
        if pose is None:
            self.pose_readout.set('Camera: missing/stale — check black body + marker.')
        else:
            pos, angle, _stamp = pose
            applied_y = (f"{self.applied['tip.position'][1]*1000:+.1f} mm"
                         if self.applied is not None else 'not applied')
            self.pose_readout.set(
                f'Camera X/Z (mm): {pos[0]*1000:+.1f}, {pos[2]*1000:+.1f}'
                + f'\nManual Y: {self.vars["position_y"].get()} mm (applied: {applied_y})'
                + f'\nDirected angle: {math.degrees(angle):+.1f}°')

        def vec(v):
            return ' '.join(readable_value(x, 1000.0) for x in v)
        self.readout.set(
            f'Requested τy: {readable_value(requested[1], 1000.0)} N·mm\n'
            f'Modelled  τy: {readable_value(torque[1], 1000.0)} N·mm\n'
            f'Requested B (mT):\n{vec(desired_field)}\n'
            f'Modelled B (mT):\n{vec(field)}\n'
            f'Magnet commands (°):\n'
            + ' '.join(f'{math.degrees(a) % 360:.1f}' for a in angles)
            + f'\nCoil command: {readable_value(current)} A\n'
            'Torque model uses actuator angle feedback\nand commanded coil current.')
        display = self.applied
        if self.pose_source.get() == 'camera':
            if pose is None:
                display = None
            else:
                if display is None:
                    try:
                        _, display = self._parameters()
                    except ValueError:
                        display = None
                if display is not None:
                    position = [pose[0][0], display['tip.position'][1], pose[0][2]]
                    display = dict(display, **{'tip.position': position, 'tip.angle': pose[1]})
        if display is not None and self.active and target_angle is not None:
            display = dict(display, **{'tip.desired_angle': target_angle})
        self._draw(display, desired_field, field)

    def _draw(self, values, desired_field, field):
        c = self.canvas
        c.delete('all')
        ox, oy = 190, 140
        c.create_line(20, oy, 360, oy, fill='#ddd', arrow='last')
        c.create_line(ox, 245, ox, 25, fill='#ddd', arrow='last')
        c.create_text(355, oy + 12, text='+Z')
        c.create_text(ox + 15, 25, text='+X')
        if values is None:
            c.create_text(190, 70, text='Apply a pose to preview the result')
            return
        angle = values['tip.angle']
        ux, uy = math.cos(angle), -math.sin(angle)
        c.create_line(ox - ux * 45, oy - uy * 45, ox + ux * 65, oy + uy * 65,
                      fill='#333', width=6)
        tx, ty = ox + ux * 65, oy + uy * 65
        c.create_oval(tx - 6, ty - 6, tx + 6, ty + 6, fill='red', outline='red')
        if values['tip.input_mode'] == 'orientation':
            desired = values['tip.desired_angle']
            c.create_line(ox, oy, ox + math.cos(desired) * 95, oy - math.sin(desired) * 95,
                          fill='#198038', width=2, dash=(4, 3), arrow='last')
        for vector, color in ((desired_field, '#9333b8'), (field, '#1666cc')):
            scale = 100 / max(values['tip.field_max'], 1e-12)
            # Clip drawing length only, keeping out-of-plane field in the readout.
            dx, dy = vector[2] * scale, -vector[0] * scale
            factor = max(1.0, math.hypot(dx, dy) / 110)
            c.create_line(ox, oy, ox + dx / factor, oy + dy / factor,
                          fill=color, width=2, arrow='last')
        position = values['tip.position']
        c.create_text(190, 12, text='Magnet centre (mm): ' + ', '.join(f'{p * 1000:.1f}' for p in position))
