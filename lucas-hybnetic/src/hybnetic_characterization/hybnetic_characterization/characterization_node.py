#!/usr/bin/env python3
"""
HybNetic Field Characterization Node

Coordinates motor commands, sensor readings, and CSV recording.
GUI runs in the main thread; ROS spin runs in a background thread;
measurement sequences run in a separate worker thread.
"""

import math
import threading
import time
import tkinter as tk
from tkinter import ttk, scrolledtext

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64
from std_srvs.srv import Trigger

from hybnetic_interfaces.msg import MagneticInputs

from .sensor import Sensor
from .motor_control import FEEDBACK_NAME_TO_IDX
from .measurement import (run_magnet_sweep, run_current_sweep,
                          run_continuous_magnet_sweep,
                          CONTINUOUS_N_TURNS, CONTINUOUS_SPEED_DEG_S)


class CharacterizationNode(Node):

    def __init__(self):
        super().__init__('characterization')

        self.lock = threading.Lock()

        # Actual magnet angles from /joint_states feedback [m1, m2, m3, m4] degrees
        self._actual_angles_deg = [0.0, 0.0, 0.0, 0.0]

        # Measured coil current from coil_canopen_node
        self._actual_coil_current: float = 0.0

        # Publisher: motor position commands
        self._cmd_pub = self.create_publisher(JointState, '/el6_canopen/cmd', 1)

        # Publisher: coil current commands
        self._coil_pub = self.create_publisher(MagneticInputs, '/hybnetic/magnetic_inputs', 1)

        # Service clients: coil enable / disable
        self._coil_enable_cli  = self.create_client(Trigger, '/coil_canopen/enable')
        self._coil_disable_cli = self.create_client(Trigger, '/coil_canopen/disable')

        # Subscriber: actual joint positions
        self.create_subscription(JointState, '/joint_states', self._cb_joint_states, 10)

        # Subscriber: measured coil current
        self.create_subscription(Float64, '/hybnetic/actual_coil_current',
                                 self._cb_actual_coil_current, 10)

        self.get_logger().info('Characterization node ready.')

    # ── ROS callbacks ────────────────────────────────────────────────────────

    def _cb_actual_coil_current(self, msg: Float64):
        with self.lock:
            self._actual_coil_current = msg.data

    def _cb_joint_states(self, msg: JointState):
        positions = dict(zip(msg.name, msg.position))
        with self.lock:
            for name, idx in FEEDBACK_NAME_TO_IDX.items():
                if name in positions:
                    self._actual_angles_deg[idx] = math.degrees(positions[name]) % 360.0

    # ── Public API used by measurement threads ───────────────────────────────

    def publish_cmd(self, msg: JointState):
        msg.header.stamp = self.get_clock().now().to_msg()
        self._cmd_pub.publish(msg)

    def get_actual_angles_deg(self) -> list:
        with self.lock:
            return list(self._actual_angles_deg)

    def get_actual_coil_current(self) -> float:
        with self.lock:
            return self._actual_coil_current

    def send_coil_current(self, amps: float):
        msg = MagneticInputs()
        msg.coil_current = float(amps)
        msg.magnet_angles = [0.0, 0.0, 0.0, 0.0]
        self._coil_pub.publish(msg)

    def enable_coil(self, timeout: float = 5.0) -> tuple[bool, str]:
        """Call coil_canopen/enable service (blocking). Returns (success, message)."""
        if not self._coil_enable_cli.wait_for_service(timeout_sec=1.0):
            return False, '/coil_canopen/enable service not available'
        future = self._coil_enable_cli.call_async(Trigger.Request())
        deadline = time.monotonic() + timeout
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.05)
        if not future.done():
            return False, 'coil enable timed out'
        result = future.result()
        return result.success, result.message

    def disable_coil(self):
        """Call coil_canopen/disable service (fire-and-forget)."""
        if self._coil_disable_cli.service_is_ready():
            self._coil_disable_cli.call_async(Trigger.Request())


# ── GUI ──────────────────────────────────────────────────────────────────────

class CharacterizationGUI:

    def __init__(self, node: CharacterizationNode, sensor: Sensor):
        self._node = node
        self._sensor = sensor
        self._worker: threading.Thread | None = None
        self._stop_flag = threading.Event()

        # Latest live sensor reading — written by poll thread, read by GUI thread
        self._sensor_lock = threading.Lock()
        self._latest_sensor: tuple[float, float, float] | None = None

        self._root = tk.Tk()
        self._root.title('HybNetic Field Characterization')
        self._root.resizable(False, False)
        self._build()

        # Background sensor poll (only runs when no sweep is active)
        threading.Thread(target=self._sensor_poll_loop, daemon=True).start()

    def _build(self):
        pad = dict(padx=10, pady=6)

        # ── Label entry ───────────────────────────────────────────────────
        label_frame = ttk.LabelFrame(self._root, text='Measurement Label / Position', padding=8)
        label_frame.pack(fill='x', **pad)

        self._label_var = tk.StringVar(value='pos_01')
        ttk.Label(label_frame, text='Label:').pack(side='left')
        ttk.Entry(label_frame, textvariable=self._label_var, width=24).pack(side='left', padx=6)

        # ── Action buttons ────────────────────────────────────────────────
        btn_frame = ttk.Frame(self._root, padding=4)
        btn_frame.pack(fill='x', **pad)

        self._btn_sweep = tk.Button(
            btn_frame, text='▶  Start Magnet Sweep  (Part 1)',
            font=('', 11, 'bold'), bg='#1a6aad', fg='white',
            width=30, height=1,
            command=self._on_start_sweep)
        self._btn_sweep.pack(side='left', padx=4)

        self._btn_current = tk.Button(
            btn_frame, text='▶  Start Current Sweep  (Part 2)',
            font=('', 11, 'bold'), bg='#2e7d32', fg='white',
            width=30, height=1,
            command=self._on_start_current)
        self._btn_current.pack(side='left', padx=4)

        self._btn_continuous = tk.Button(
            btn_frame, text=f'▶  Continuous Sweep  ({CONTINUOUS_N_TURNS} turns)',
            font=('', 11, 'bold'), bg='#6a1aad', fg='white',
            width=30, height=1,
            command=self._on_start_continuous)
        self._btn_continuous.pack(side='left', padx=4)

        self._btn_stop = tk.Button(
            btn_frame, text='⛔ Abort',
            font=('', 11, 'bold'), bg='#cc0000', fg='white',
            width=10, height=1,
            state='disabled',
            command=self._on_abort)
        self._btn_stop.pack(side='left', padx=4)

        # ── Status / progress log ─────────────────────────────────────────
        log_frame = ttk.LabelFrame(self._root, text='Progress', padding=8)
        log_frame.pack(fill='both', expand=True, **pad)

        self._log = scrolledtext.ScrolledText(
            log_frame, width=80, height=20, state='disabled',
            font=('Courier', 9), wrap='word')
        self._log.pack(fill='both', expand=True)

        # ── Actual angles readback ────────────────────────────────────────
        angles_frame = ttk.LabelFrame(self._root, text='Actual Magnet Angles', padding=8)
        angles_frame.pack(fill='x', **pad)

        self._angle_vars = [tk.StringVar(value='—') for _ in range(4)]
        for i, var in enumerate(self._angle_vars):
            ttk.Label(angles_frame, text=f'M{i+1}:').grid(row=0, column=i*2, padx=(8, 2))
            ttk.Label(angles_frame, textvariable=var, width=8,
                      font=('Courier', 10)).grid(row=0, column=i*2+1)

        # ── Live sensor reading ───────────────────────────────────────────
        sensor_frame = ttk.LabelFrame(self._root, text='Live Sensor Reading', padding=8)
        sensor_frame.pack(fill='x', **pad)

        self._sensor_vars = {
            'Bx': tk.StringVar(value='—'),
            'By': tk.StringVar(value='—'),
            'Bz': tk.StringVar(value='—'),
            '|B|': tk.StringVar(value='—'),
        }
        for col, (label, var) in enumerate(self._sensor_vars.items()):
            ttk.Label(sensor_frame, text=f'{label}:').grid(row=0, column=col*2, padx=(8, 2))
            ttk.Label(sensor_frame, textvariable=var, width=10,
                      font=('Courier', 10)).grid(row=0, column=col*2+1)

        # Refresh angle display at 5 Hz, sensor display at 1 Hz
        self._refresh_angles()
        self._refresh_sensor_display()

    # ── Button callbacks ──────────────────────────────────────────────────────

    def _on_start_sweep(self):
        if self._busy():
            return
        self._stop_flag.clear()
        self._set_buttons_running()
        label = self._label_var.get()
        self._log_msg(f"═══ Starting magnet sweep  label='{label}' ═══")
        self._worker = threading.Thread(
            target=run_magnet_sweep,
            args=(self._node.publish_cmd,
                  self._node.get_actual_angles_deg,
                  self._sensor,
                  label,
                  self._on_progress,
                  self._on_done,
                  self._stop_flag),
            kwargs={'on_sensor': self._update_live_sensor},
            daemon=True)
        self._worker.start()

    def _on_start_current(self):
        if self._busy():
            return
        self._stop_flag.clear()
        self._set_buttons_running()
        label = self._label_var.get()
        self._log_msg(f"═══ Starting current sweep  label='{label}' ═══")
        self._worker = threading.Thread(
            target=self._run_current_sweep_with_coil,
            args=(label,),
            daemon=True)
        self._worker.start()

    def _run_current_sweep_with_coil(self, label: str):
        ok, msg = self._node.enable_coil()
        if not ok:
            self._on_done(False, f'Could not enable coil: {msg}')
            return
        self._on_progress(f'Coil enabled: {msg}')
        try:
            run_current_sweep(
                self._node.publish_cmd,
                self._node.get_actual_angles_deg,
                self._node.send_coil_current,
                self._node.get_actual_coil_current,
                self._sensor,
                label,
                self._on_progress,
                self._on_done,
                self._stop_flag,
                on_sensor=self._update_live_sensor)
        finally:
            self._node.disable_coil()

    def _on_start_continuous(self):
        if self._busy():
            return
        self._stop_flag.clear()
        self._set_buttons_running()
        label = self._label_var.get()
        self._log_msg(f"═══ Starting continuous sweep  label='{label}'  "
                      f"{CONTINUOUS_N_TURNS} turns @ {CONTINUOUS_SPEED_DEG_S:.0f}°/s ═══")
        self._worker = threading.Thread(
            target=run_continuous_magnet_sweep,
            args=(self._node.publish_cmd,
                  self._node.get_actual_angles_deg,
                  self._sensor,
                  label,
                  self._on_progress,
                  self._on_done,
                  self._stop_flag),
            kwargs={'on_sensor': self._update_live_sensor},
            daemon=True)
        self._worker.start()

    def _on_abort(self):
        self._stop_flag.set()
        self._log_msg('⛔ Abort requested …')

    # ── Callbacks from worker thread (schedule onto GUI thread) ──────────────

    def _on_progress(self, msg: str):
        self._root.after(0, self._log_msg, msg)

    def _on_done(self, success: bool, msg: str):
        self._root.after(0, self._handle_done, success, msg)

    def _handle_done(self, success: bool, msg: str):
        icon = '✅' if success else '❌'
        self._log_msg(f"{icon} {msg}")
        self._set_buttons_idle()

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _busy(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    def _set_buttons_running(self):
        self._btn_sweep.config(state='disabled')
        self._btn_current.config(state='disabled')
        self._btn_continuous.config(state='disabled')
        self._btn_stop.config(state='normal')

    def _set_buttons_idle(self):
        self._btn_sweep.config(state='normal')
        self._btn_current.config(state='normal')
        self._btn_continuous.config(state='normal')
        self._btn_stop.config(state='disabled')

    def _log_msg(self, msg: str):
        self._log.config(state='normal')
        self._log.insert('end', msg + '\n')
        self._log.see('end')
        self._log.config(state='disabled')

    def _update_live_sensor(self, reading: tuple[float, float, float]):
        """Called by sweep threads after each sensor read to update the display."""
        with self._sensor_lock:
            self._latest_sensor = reading

    def _sensor_poll_loop(self):
        """Background thread: read sensor at ~1 Hz when no sweep is running."""
        while True:
            time.sleep(1.0)
            if self._busy():
                continue  # sweep thread owns the sensor and updates via on_sensor

            try:
                result = self._sensor.read_one_reliable()
            except Exception:
                result = None

            if result is not None:
                self._update_live_sensor(result)

    def _refresh_sensor_display(self):
        """GUI thread: update sensor labels from latest poll result at 1 Hz."""
        with self._sensor_lock:
            reading = self._latest_sensor
        if reading is not None:
            bx, by, bz = reading
            mag = math.sqrt(bx**2 + by**2 + bz**2)
            self._sensor_vars['Bx'].set(f'{bx:+.2f} mT')
            self._sensor_vars['By'].set(f'{by:+.2f} mT')
            self._sensor_vars['Bz'].set(f'{bz:+.2f} mT')
            self._sensor_vars['|B|'].set(f'{mag:.2f} mT')
        self._root.after(1000, self._refresh_sensor_display)

    def _refresh_angles(self):
        angles = self._node.get_actual_angles_deg()
        for var, deg in zip(self._angle_vars, angles):
            var.set(f'{deg:.1f}°')
        self._root.after(200, self._refresh_angles)

    def run(self):
        self._root.mainloop()


# ── Entry point ───────────────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)
    node = CharacterizationNode()

    ros_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    ros_thread.start()

    sensor = Sensor()
    try:
        sensor.open()
    except Exception as e:
        node.get_logger().error(f'Could not open sensor: {e}')
        node.get_logger().warn('Continuing without sensor — readings will fail.')

    gui = CharacterizationGUI(node, sensor)
    gui.run()

    sensor.close()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
