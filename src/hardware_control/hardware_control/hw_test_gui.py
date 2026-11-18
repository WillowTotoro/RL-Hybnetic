#!/usr/bin/env python3
"""
hw_test_gui.py — Minimal hardware test GUI for EL6 CANopen motors.

Run with:
    python3 hw_test_gui.py
or after colcon build:
    ros2 run hardware_control hw_test_gui

Subscribes: /el6_canopen/joint_states  (sensor_msgs/JointState)
Publishes:  /el6_canopen/cmd           (sensor_msgs/JointState)
Services:   /el6_canopen/halt
            /el6_canopen/freeze_now
            /el6_canopen/go_safe
"""

import math
import threading
import tkinter as tk
from tkinter import ttk

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger

JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4"]
DEFAULT_SPEED = 0.2   # rad/s
STEP_DEG = 10.0       # degrees per CW/CCW press


def deg_to_rad(d: float) -> float:
    return d * math.pi / 180.0


def rad_to_deg(r: float) -> float:
    return r * 180.0 / math.pi


class HwTestNode(Node):
    def __init__(self):
        super().__init__("hw_test_gui")
        self.joint_state = {}  # name -> {pos_deg, vel_rad_s, effort}

        self.sub = self.create_subscription(
            JointState, "/el6_canopen/joint_states", self._on_js, 10
        )
        self.pub = self.create_publisher(JointState, "/el6_canopen/cmd", 10)

        self.cli_halt = self.create_client(Trigger, "/el6_canopen/halt")
        self.cli_freeze = self.create_client(Trigger, "/el6_canopen/freeze_now")
        self.cli_safe = self.create_client(Trigger, "/el6_canopen/go_safe")

    def _on_js(self, msg: JointState):
        for i, name in enumerate(msg.name):
            pos_rad = msg.position[i] if i < len(msg.position) else 0.0
            vel = msg.velocity[i] if i < len(msg.velocity) else 0.0
            eff = msg.effort[i] if i < len(msg.effort) else 0.0
            self.joint_state[name] = {
                "pos_deg": rad_to_deg(pos_rad),
                "vel_rad_s": vel,
                "effort": eff,
            }

    def send_velocity(self, name: str, vel_rad_s: float):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = [name]
        msg.velocity = [vel_rad_s]
        self.pub.publish(msg)

    def send_position(self, name: str, angle_deg: float):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = [name]
        msg.position = [deg_to_rad(angle_deg)]
        self.pub.publish(msg)

    def call_service(self, client):
        if not client.wait_for_service(timeout_sec=1.0):
            self.get_logger().warn(f"Service {client.srv_name} not available")
            return
        client.call_async(Trigger.Request())


class HwTestGUI:
    def __init__(self, node: HwTestNode):
        self.node = node
        self.root = tk.Tk()
        self.root.title("Hardware Test — EL6 Motors")
        self.root.resizable(False, False)

        self._build_state_table()
        self._build_joint_controls()
        self._build_safety_buttons()

        self._update_display()

    # ------------------------------------------------------------------ #
    #  State table
    # ------------------------------------------------------------------ #
    def _build_state_table(self):
        frame = ttk.LabelFrame(self.root, text="Joint States", padding=6)
        frame.grid(row=0, column=0, padx=10, pady=(10, 4), sticky="ew")

        headers = ["Joint", "Position (°)", "Velocity (rad/s)", "Effort (%)"]
        for col, h in enumerate(headers):
            ttk.Label(frame, text=h, font=("", 9, "bold")).grid(
                row=0, column=col, padx=8, pady=2
            )

        self.state_vars = {}
        for row, name in enumerate(JOINT_NAMES, start=1):
            pos_var = tk.StringVar(value="—")
            vel_var = tk.StringVar(value="—")
            eff_var = tk.StringVar(value="—")
            self.state_vars[name] = (pos_var, vel_var, eff_var)

            ttk.Label(frame, text=name).grid(row=row, column=0, padx=8)
            ttk.Label(frame, textvariable=pos_var, width=12, anchor="e").grid(row=row, column=1, padx=8)
            ttk.Label(frame, textvariable=vel_var, width=14, anchor="e").grid(row=row, column=2, padx=8)
            ttk.Label(frame, textvariable=eff_var, width=10, anchor="e").grid(row=row, column=3, padx=8)

    # ------------------------------------------------------------------ #
    #  Per-joint controls
    # ------------------------------------------------------------------ #
    def _build_joint_controls(self):
        frame = ttk.LabelFrame(self.root, text="Joint Controls", padding=6)
        frame.grid(row=1, column=0, padx=10, pady=4, sticky="ew")

        self.speed_vars = {}
        self.pos_vars = {}

        for row, name in enumerate(JOINT_NAMES):
            ttk.Label(frame, text=name, width=8).grid(row=row, column=0, padx=4, pady=3)

            # Speed slider
            speed_var = tk.DoubleVar(value=DEFAULT_SPEED)
            self.speed_vars[name] = speed_var
            ttk.Label(frame, text="Speed (rad/s):").grid(row=row, column=1, padx=(8, 0))
            ttk.Scale(frame, from_=0.01, to=1.0, variable=speed_var,
                      orient="horizontal", length=120).grid(row=row, column=2, padx=4)
            ttk.Label(frame, textvariable=speed_var, width=5).grid(row=row, column=3, padx=2)

            # Spin buttons
            ttk.Button(frame, text="◀ CCW", width=7,
                       command=lambda n=name: self._spin(n, -1)).grid(row=row, column=4, padx=2)
            ttk.Button(frame, text="CW ▶", width=7,
                       command=lambda n=name: self._spin(n, +1)).grid(row=row, column=5, padx=2)
            ttk.Button(frame, text="Stop", width=5,
                       command=lambda n=name: self._stop_joint(n)).grid(row=row, column=6, padx=4)

            # Position entry + Go button
            ttk.Label(frame, text="Go to (°):").grid(row=row, column=7, padx=(8, 0))
            pos_var = tk.StringVar(value="0")
            self.pos_vars[name] = pos_var
            ttk.Entry(frame, textvariable=pos_var, width=7).grid(row=row, column=8, padx=2)
            ttk.Button(frame, text="Go", width=4,
                       command=lambda n=name: self._go_to(n)).grid(row=row, column=9, padx=2)

    # ------------------------------------------------------------------ #
    #  Safety buttons
    # ------------------------------------------------------------------ #
    def _build_safety_buttons(self):
        frame = ttk.Frame(self.root, padding=8)
        frame.grid(row=2, column=0, padx=10, pady=(4, 10))

        tk.Button(
            frame, text="⛔  HALT ALL", font=("", 13, "bold"),
            bg="#cc0000", fg="white", width=16, height=2,
            command=self._halt
        ).grid(row=0, column=0, padx=10)

        ttk.Button(frame, text="Freeze Now", width=14,
                   command=self._freeze).grid(row=0, column=1, padx=10)

        ttk.Button(frame, text="Go Safe", width=14,
                   command=self._go_safe).grid(row=0, column=2, padx=10)

    # ------------------------------------------------------------------ #
    #  Callbacks
    # ------------------------------------------------------------------ #
    def _spin(self, name: str, direction: int):
        speed = round(self.speed_vars[name].get(), 3)
        self.node.send_velocity(name, direction * speed)

    def _stop_joint(self, name: str):
        self.node.send_velocity(name, 0.0)

    def _go_to(self, name: str):
        try:
            angle_deg = float(self.pos_vars[name].get())
        except ValueError:
            return
        self.node.send_position(name, angle_deg)

    def _halt(self):
        self.node.call_service(self.node.cli_halt)

    def _freeze(self):
        self.node.call_service(self.node.cli_freeze)

    def _go_safe(self):
        self.node.call_service(self.node.cli_safe)

    # ------------------------------------------------------------------ #
    #  Live display update
    # ------------------------------------------------------------------ #
    def _update_display(self):
        for name, (pos_var, vel_var, eff_var) in self.state_vars.items():
            st = self.node.joint_state.get(name)
            if st:
                pos_var.set(f"{st['pos_deg']:+.2f}")
                vel_var.set(f"{st['vel_rad_s']:+.4f}")
                eff_var.set(f"{st['effort']:+.2f}")
        self.root.after(100, self._update_display)  # 10 Hz refresh

    def run(self):
        self.root.mainloop()


def main():
    rclpy.init()
    node = HwTestNode()

    # Spin ROS2 in background thread
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    gui = HwTestGUI(node)
    gui.run()

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
