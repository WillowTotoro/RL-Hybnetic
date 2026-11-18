#!/usr/bin/env python3
"""
ROS2 node wrapping CanRuntime (EL6-CAN CANopen drives) for 4-joint control,
with a safe "ensure PDO mapping" step before CanRuntime starts background threads.

Commands:
  Sub:  ~/cmd  (sensor_msgs/JointState)
    - If msg.position provided => HOLD those angles (rad by default)
    - Else if msg.velocity provided => SPIN at those joint velocities (rad/s by default)

State:
  Pub: ~/joint_states (sensor_msgs/JointState)
    - position: rad (wrapped to [-pi, pi])
    - velocity: rad/s
    - effort: torque % rated (proxy)

Services:
  ~/halt         (std_srvs/Trigger)  : set all velocities to 0
  ~/go_safe      (std_srvs/Trigger)  : go to SAFE angles asynchronously
  ~/freeze_now   (std_srvs/Trigger)  : hold current angles now
  ~/set_zero_here(std_srvs/Trigger)  : set zero for all nodes at current position

CAN interface:
  Optionally attempts to bring up can0 via `ip link set ...` at startup if enabled.
  Recommended: use systemd can0.service so no sudo is needed at runtime.
"""

from __future__ import annotations

import math
import subprocess
import time
from typing import Dict, List

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger

from .can_runtime import CanRuntime
from .el6_can import mapping_is_ok, ensure_mapping, dump_tpdo_maps


def wrap_to_pi(x: float) -> float:
    return (x + math.pi) % (2.0 * math.pi) - math.pi


class EL6CanopenNode(Node):
    def __init__(self):
        super().__init__("el6_canopen_node")

        # ---------------- Parameters ----------------
        self.declare_parameter("channel", "can0")
        self.declare_parameter("node_ids", [0x02, 0x03, 0x04, 0x05])
        self.declare_parameter("joint_names", ["joint1", "joint2", "joint3", "joint4"])

        self.declare_parameter("gear_ratio", 15.0)
        self.declare_parameter("ctrl_hz", 100.0)
        self.declare_parameter("publish_hz", 50.0)

        # -------- Warn-only PDO check (no SDO mapping reads/writes) --------
        self.declare_parameter("pdo_warn_only_check", True)
        self.declare_parameter("pdo_check_seconds", 1.5)
        self.declare_parameter("pdo_require_tpdo2", True)
        self.declare_parameter("pdo_require_tpdo3", True)


        # Command units (ROS convention: rad and rad/s)
        self.declare_parameter("cmd_in_radians", True)
        self.declare_parameter("cmd_vel_in_rad_s", True)
        self.declare_parameter("position_priority", True)  # if both pos & vel are present

        # Safety
        self.declare_parameter("safe_on_shutdown", False)
        self.declare_parameter("safe_speed_scale", 0.25)
        self.declare_parameter("safe_tol_deg", 1.0)
        self.declare_parameter("safe_dwell_s", 0.5)

        # Direction sign override (+1 / -1), matches node_ids order
        self.declare_parameter("dir_signs", [1, 1, 1, 1])

        # -------- PDO mapping management (safe pre-thread step) --------
        self.declare_parameter("ensure_pdo_mapping", True)
        self.declare_parameter("allow_pdo_remap", True)
        self.declare_parameter("dump_pdo_maps", False)

        # -------- Drive motion limits (applied at bringup; changeable at runtime) --------
        self.declare_parameter("w_max_rev_s",       0.5)   # rev/s  max speed
        self.declare_parameter("a_max_rev_s2",      0.3)   # rev/s² acceleration
        self.declare_parameter("dec_max_rev_s2",    0.3)   # rev/s² deceleration
        self.declare_parameter("torque_limit_pct", 100.0)   # % of rated torque
        self.declare_parameter("sigmoid_ms",        200)   # jerk smoothing (0 = off)

        # -------- Optional: bring up CAN interface automatically --------
        self.declare_parameter("auto_up_can_interface", False)
        self.declare_parameter("can_bitrate", 500000)

        # ---------------- Read parameters ----------------
        self.channel = str(self.get_parameter("channel").value)
        self.node_ids = [int(x) for x in self.get_parameter("node_ids").value]
        self.joint_names = list(self.get_parameter("joint_names").value)

        self.pdo_warn_only_check = bool(self.get_parameter("pdo_warn_only_check").value)
        self.pdo_check_seconds = float(self.get_parameter("pdo_check_seconds").value)
        self.pdo_require_tpdo2 = bool(self.get_parameter("pdo_require_tpdo2").value)
        self.pdo_require_tpdo3 = bool(self.get_parameter("pdo_require_tpdo3").value)


        if len(self.joint_names) != len(self.node_ids):
            raise RuntimeError(
                f"joint_names (len={len(self.joint_names)}) must match node_ids (len={len(self.node_ids)})"
            )

        self.gear_ratio = float(self.get_parameter("gear_ratio").value)
        self.ctrl_hz = float(self.get_parameter("ctrl_hz").value)
        self.publish_hz = float(self.get_parameter("publish_hz").value)

        self.cmd_in_radians = bool(self.get_parameter("cmd_in_radians").value)
        self.cmd_vel_in_rad_s = bool(self.get_parameter("cmd_vel_in_rad_s").value)
        self.position_priority = bool(self.get_parameter("position_priority").value)

        self.safe_on_shutdown = bool(self.get_parameter("safe_on_shutdown").value)
        self.safe_speed_scale = float(self.get_parameter("safe_speed_scale").value)
        self.safe_tol_deg = float(self.get_parameter("safe_tol_deg").value)
        self.safe_dwell_s = float(self.get_parameter("safe_dwell_s").value)

        self.ensure_pdo_mapping = bool(self.get_parameter("ensure_pdo_mapping").value)
        self.allow_pdo_remap = bool(self.get_parameter("allow_pdo_remap").value)
        self.dump_pdo_maps = bool(self.get_parameter("dump_pdo_maps").value)

        self.auto_up_can_interface = bool(self.get_parameter("auto_up_can_interface").value)
        self.can_bitrate = int(self.get_parameter("can_bitrate").value)

        dir_signs = [int(x) for x in self.get_parameter("dir_signs").value]
        if len(dir_signs) != len(self.node_ids):
            raise RuntimeError(
                f"dir_signs (len={len(dir_signs)}) must match node_ids (len={len(self.node_ids)})"
            )

        self.joint_to_nid = {jn: nid for jn, nid in zip(self.joint_names, self.node_ids)}

        # ---------------- Optional: bring up CAN interface ----------------
        if self.auto_up_can_interface:
            self._try_bring_up_can(self.channel, self.can_bitrate)

        # ---------------- Create runtime (opens CAN bus) ----------------
        self.get_logger().info(
            f"Starting EL6 CANopen runtime on {self.channel} for nodes {[hex(n) for n in self.node_ids]}"
        )
        self.rt = CanRuntime(
            channel=self.channel,
            node_ids=self.node_ids,
            gear_ratio=self.gear_ratio,
            ctrl_hz=self.ctrl_hz,
        )

        # Apply direction signs BEFORE bringup (so scaling/control matches intent)
        for nid, s in zip(self.node_ids, dir_signs):
            self.rt.dir[nid] = 1 if s >= 0 else -1

        # ---------------- Ensure PDO mapping BEFORE threads start ----------------
        if self.ensure_pdo_mapping:
            if self.pdo_warn_only_check:
                # Passive mode: just listen for TPDO frames, no SDO reads/writes.
                # Use this when the mapping is already saved to NVM and you don't
                # want any SDO traffic during startup (e.g. other nodes on the bus).
                self._warn_only_pdo_check_prethreads()
            else:
                self._ensure_pdo_mapping_prethreads()

        # Read drive limit parameters
        self._w_max       = float(self.get_parameter("w_max_rev_s").value)
        self._a_max       = float(self.get_parameter("a_max_rev_s2").value)
        self._dec_max     = float(self.get_parameter("dec_max_rev_s2").value)
        self._torque_pct  = float(self.get_parameter("torque_limit_pct").value)
        self._sigmoid_ms  = int(self.get_parameter("sigmoid_ms").value)

        # ---------------- Bring up drives in PVM + start threads ----------------
        # Pass parameter values directly so all limits are written BEFORE enabling.
        # (Writing motion parameters while drives are enabled can disrupt tracking.)
        self.rt.bringup_pvm(
            w_max_rev_s    = self._w_max,
            a_max_rev_s2   = self._a_max,
            dec_max_rev_s2 = self._dec_max,
            torque_limit_pct = self._torque_pct,
            sigmoid_ms     = self._sigmoid_ms,
        )
        self.rt.debug_dump_calibration()

        # Register parameter callback so limits can be changed at runtime without restarting
        self.add_on_set_parameters_callback(self._on_drive_param_changed)

        # ---------------- ROS interfaces ----------------
        self.sub_cmd = self.create_subscription(JointState, "~/cmd", self._on_cmd, 10)
        self.pub_js = self.create_publisher(JointState, "~/joint_states", 10)

        self.srv_halt = self.create_service(Trigger, "~/halt", self._on_halt)
        self.srv_go_safe = self.create_service(Trigger, "~/go_safe", self._on_go_safe)
        self.srv_freeze_now = self.create_service(Trigger, "~/freeze_now", self._on_freeze_now)
        self.srv_set_zero_here = self.create_service(Trigger, "~/set_zero_here", self._on_set_zero_here)
        self.srv_disable_all = self.create_service(Trigger, "~/disable_all", self._on_disable_all)
        self.srv_verify_params = self.create_service(Trigger, "~/verify_drive_params",
                                                     self._on_verify_drive_params)

        # Per-joint zero services: ~/set_zero_here_<joint_name>
        # Lets you re-zero individual joints without touching the others.
        self._per_joint_zero_srvs = []
        for jn, nid in self.joint_to_nid.items():
            def _make_zero_handler(n, name):
                def _handler(_req, resp):
                    ok = bool(self.rt.set_zero_here(n))
                    resp.success = ok
                    resp.message = (f"{name} zeroed at current position."
                                    if ok else f"{name}: no position data yet.")
                    return resp
                return _handler
            self._per_joint_zero_srvs.append(
                self.create_service(Trigger, f"~/set_zero_here_{jn}",
                                    _make_zero_handler(nid, jn))
            )
        self.get_logger().info(
            "Per-joint zero services ready. Joint→node mapping:\n" +
            "\n".join(f"  ros2 service call ~/{self.get_name()}/set_zero_here_{jn} "
                      f"std_srvs/srv/Trigger {{}}   # node 0x{nid:02X}"
                      for jn, nid in self.joint_to_nid.items())
        )


        pub_dt = 1.0 / max(1.0, self.publish_hz)
        self.timer = self.create_timer(pub_dt, self._publish_joint_states)

        self.get_logger().info("EL6 CANopen ROS2 node running.")



    def _warn_only_pdo_check_prethreads(self) -> None:
        """
        Passively verify TPDO traffic WITHOUT reading/writing mapping via SDO.
        This avoids 0x1Axx SDO timeouts entirely.

        Expected:
        TPDO2: COB-ID 0x280 + nid, DLC 8
        TPDO3: COB-ID 0x380 + nid, DLC 4 or 6
        """
        secs = max(0.1, float(self.pdo_check_seconds))
        deadline = time.time() + secs

        expect_tpdo2 = {nid: 0x280 + nid for nid in self.node_ids}
        expect_tpdo3 = {nid: 0x380 + nid for nid in self.node_ids}

        seen2 = {nid: 0 for nid in self.node_ids}
        seen3 = {nid: 0 for nid in self.node_ids}
        bad2 = {nid: [] for nid in self.node_ids}  # list of (dlc, datahex)
        bad3 = {nid: [] for nid in self.node_ids}

        self.get_logger().info(
            f"PDO warn-only check: listening {secs:.1f}s for TPDO2/TPDO3 frames (no SDO mapping reads)."
        )

        # NOTE: We are the only recv() user at this time (before bringup threads).
        while time.time() < deadline:
            msg = self.rt.bus.recv(timeout=0.05)
            if msg is None:
                continue

            arb = msg.arbitration_id
            dlc = msg.dlc
            datahex = msg.data.hex()

            # TPDO2?
            for nid, cob in expect_tpdo2.items():
                if arb == cob:
                    if dlc == 8:
                        seen2[nid] += 1
                    else:
                        # keep a couple examples
                        if len(bad2[nid]) < 3:
                            bad2[nid].append((dlc, datahex))
                    break

            # TPDO3?
            for nid, cob in expect_tpdo3.items():
                if arb == cob:
                    if dlc in (4, 6):
                        seen3[nid] += 1
                    else:
                        if len(bad3[nid]) < 3:
                            bad3[nid].append((dlc, datahex))
                    break

        # Summarize per node
        for nid in self.node_ids:
            if self.pdo_require_tpdo2:
                if seen2[nid] == 0:
                    self.get_logger().warn(
                        f"Node 0x{nid:02X}: saw NO TPDO2 (0x{expect_tpdo2[nid]:03X}) frames in {secs:.1f}s. "
                        f"If your mapping differs, state feedback may be wrong."
                    )
                elif bad2[nid]:
                    self.get_logger().warn(
                        f"Node 0x{nid:02X}: TPDO2 seen, but some had unexpected DLCs: {bad2[nid]}"
                    )

            if self.pdo_require_tpdo3:
                if seen3[nid] == 0:
                    self.get_logger().warn(
                        f"Node 0x{nid:02X}: saw NO TPDO3 (0x{expect_tpdo3[nid]:03X}) frames in {secs:.1f}s. "
                        f"Position feedback may be missing/wrong."
                    )
                elif bad3[nid]:
                    self.get_logger().warn(
                        f"Node 0x{nid:02X}: TPDO3 seen, but some had unexpected DLCs: {bad3[nid]}"
                    )

        self.get_logger().info("PDO warn-only check complete.")


    # ---------------- CAN helpers ----------------
    def _try_bring_up_can(self, iface: str, bitrate: int) -> None:
        cmd = ["ip", "link", "set", iface, "up", "type", "can", "bitrate", str(bitrate), "restart-ms", "100"]
        try:
            self.get_logger().info(f"Attempting to bring up {iface} at {bitrate} via: {' '.join(cmd)}")
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            time.sleep(0.05)
        except Exception as e:
            self.get_logger().warn(
                f"Could not auto-bring-up {iface}. Recommend systemd can0.service. Error: {e}"
            )

    def _ensure_pdo_mapping_prethreads(self) -> None:
        self.get_logger().info(
            f"Ensuring PDO mapping (allow_remap={self.allow_pdo_remap}) BEFORE bringup threads..."
        )

        for nid in self.node_ids:
            # 1) Check current mapping
            try:
                ok = mapping_is_ok(self.rt.bus, nid)
            except Exception as e:
                self.get_logger().warn(f"Node 0x{nid:02X}: mapping_is_ok threw: {e}")
                ok = False

            if ok:
                self.get_logger().info(f"Node 0x{nid:02X}: PDO mapping OK")
                if self.dump_pdo_maps:
                    try:
                        dump_tpdo_maps(self.rt.bus, nid)
                    except Exception as e:
                        self.get_logger().warn(f"Node 0x{nid:02X}: dump_tpdo_maps failed: {e}")
                continue

            # 2) Not OK -> try remap
            if not self.allow_pdo_remap:
                if self.dump_pdo_maps:
                    try:
                        dump_tpdo_maps(self.rt.bus, nid)
                    except Exception as e:
                        self.get_logger().warn(f"Node 0x{nid:02X}: dump_tpdo_maps failed: {e}")
                raise RuntimeError(f"Node 0x{nid:02X}: PDO mapping NOT OK and allow_pdo_remap=false")

            self.get_logger().warn(f"Node 0x{nid:02X}: PDO mapping NOT OK; attempting remap...")

            try:
                ok2 = ensure_mapping(self.rt.bus, nid, allow_remap=True)
            except Exception as e:
                ok2 = False
                self.get_logger().error(f"Node 0x{nid:02X}: ensure_mapping exception: {e}")

            # 3) ALWAYS dump after attempt so we can see what the drive reports
            if self.dump_pdo_maps:
                try:
                    dump_tpdo_maps(self.rt.bus, nid)
                except Exception as e:
                    self.get_logger().warn(f"Node 0x{nid:02X}: dump_tpdo_maps failed: {e}")

            if not ok2:
                raise RuntimeError(f"Node 0x{nid:02X}: PDO remap failed")

            self.get_logger().info(f"Node 0x{nid:02X}: PDO remap successful")


    # ---------------- Command handling ----------------
    def _on_cmd(self, msg: JointState) -> None:
        names = list(msg.name) if msg.name else list(self.joint_names)

        pos = list(msg.position) if msg.position else []
        vel = list(msg.velocity) if msg.velocity else []

        have_pos = len(pos) >= len(names)
        have_vel = len(vel) >= len(names)

        if not have_pos and not have_vel:
            return

        angle_map_deg: Dict[int, float] = {}
        w_map_rev_s: Dict[int, float] = {}

        for i, jn in enumerate(names):
            if jn not in self.joint_to_nid:
                continue
            nid = self.joint_to_nid[jn]

            if have_pos and (self.position_priority or not have_vel):
                q = float(pos[i])
                deg = (q * 180.0 / math.pi) if self.cmd_in_radians else q
                angle_map_deg[nid] = deg % 360.0
            elif have_vel:
                w = float(vel[i])
                rev_s = (w / (2.0 * math.pi)) if self.cmd_vel_in_rad_s else w
                w_map_rev_s[nid] = rev_s

        if angle_map_deg:
            self.rt.set_mode_hold_bulk(angle_map_deg)
        elif w_map_rev_s:
            self.rt.set_mode_spin_bulk(w_map_rev_s)

    # ---------------- Publishing ----------------
    def _publish_joint_states(self) -> None:
        out = JointState()
        out.header.stamp = self.get_clock().now().to_msg()
        out.name = list(self.joint_names)

        pos_rad: List[float] = []
        vel_rad_s: List[float] = []
        eff: List[float] = []

        for jn in self.joint_names:
            nid = self.joint_to_nid[jn]
            st = self.rt.state.get(nid, {})

            ang_deg = float(st.get("angle_deg", 0.0))
            ang_rad = wrap_to_pi(ang_deg * math.pi / 180.0)

            rpm = float(st.get("rpm", 0.0))
            rad_s = (rpm / 60.0) * 2.0 * math.pi

            tq_pct = float(st.get("torque_pct", 0.0))

            pos_rad.append(ang_rad)
            vel_rad_s.append(rad_s)
            eff.append(tq_pct)  # proxy: % rated torque

        out.position = pos_rad
        out.velocity = vel_rad_s
        out.effort = eff

        self.pub_js.publish(out)

    # ---------------- Services ----------------
    def _on_halt(self, req, resp):
        self.rt.halt_all()
        resp.success = True
        resp.message = "halt_all issued (spin=0 for all)."
        return resp

    def _on_drive_param_changed(self, params):
        """Called when any node parameter is changed at runtime (e.g. via ros2 param set)."""
        from rcl_interfaces.msg import SetParametersResult
        drive_params = {'w_max_rev_s', 'a_max_rev_s2', 'dec_max_rev_s2',
                        'torque_limit_pct', 'sigmoid_ms'}
        changed = {p.name for p in params} & drive_params
        if changed:
            # Update cached values
            for p in params:
                if p.name == 'w_max_rev_s':       self._w_max      = float(p.value)
                elif p.name == 'a_max_rev_s2':    self._a_max      = float(p.value)
                elif p.name == 'dec_max_rev_s2':  self._dec_max    = float(p.value)
                elif p.name == 'torque_limit_pct':self._torque_pct = float(p.value)
                elif p.name == 'sigmoid_ms':      self._sigmoid_ms = int(p.value)
            # Write to drives
            try:
                self.rt.apply_drive_limits(
                    w_max_rev_s    = self._w_max,
                    a_max_rev_s2   = self._a_max,
                    dec_max_rev_s2 = self._dec_max,
                    torque_limit_pct = self._torque_pct,
                    sigmoid_ms     = self._sigmoid_ms,
                )
                self.get_logger().info(
                    f"Drive limits updated — torque={self._torque_pct:.1f}%  "
                    f"w_max={self._w_max:.3f} rev/s  "
                    f"acc={self._a_max:.3f} rev/s²  "
                    f"dec={self._dec_max:.3f} rev/s²  "
                    f"sigmoid={self._sigmoid_ms} ms"
                )
            except Exception as e:
                self.get_logger().error(f"apply_drive_limits failed: {e}")
                return SetParametersResult(successful=False, reason=str(e))
        return SetParametersResult(successful=True)

    def _startup_verify_drive_params(self):
        """Read drive registers at startup and log ✓/✗ per limit. No service call needed."""
        try:
            nid = self.node_ids[0]
            actual = self.rt.read_drive_params(nid)
            tol    = 0.02

            def check(name, expected, actual_val):
                ok   = abs(actual_val - expected) <= max(tol * abs(expected), 0.001)
                mark = '✓' if ok else '✗ MISMATCH'
                self.get_logger().info(
                    f'  {mark}  {name}: set={expected:.4g}  drive={actual_val:.4g}')
                return ok

            self.get_logger().info('── Drive limit verification ──────────────────')
            results = [
                check('torque_limit_pct', self._torque_pct, actual['torque_limit_pct']),
                check('w_max_rev_s',      self._w_max,      actual['w_max_rev_s']),
                check('a_max_rev_s2',     self._a_max,      actual['a_max_rev_s2']),
                check('dec_max_rev_s2',   self._dec_max,    actual['dec_max_rev_s2']),
                check('sigmoid_ms',       self._sigmoid_ms, actual['sigmoid_ms']),
            ]
            if all(results):
                self.get_logger().info('  All drive limits verified ✓')
            else:
                self.get_logger().warn('  Some drive limits did not match — check log above')
        except Exception as e:
            self.get_logger().warn(f'Drive limit verification failed: {e}')

    def _on_verify_drive_params(self, req, resp):
        """Read drive registers and compare against configured parameter values."""
        try:
            nid = self.node_ids[0]   # read from first node (all are set identically)
            actual = self.rt.read_drive_params(nid)
            tol = 0.02  # 2% tolerance for floating-point round-trip

            def check(name, expected, actual_val):
                ok = abs(actual_val - expected) <= max(tol * abs(expected), 0.001)
                mark = '✓' if ok else '✗'
                self.get_logger().info(
                    f"  {mark} {name}: expected={expected:.4g}  drive={actual_val:.4g}")
                return ok

            self.get_logger().info(f"── Drive param verification (node 0x{nid:02X}) ──")
            results = [
                check('torque_limit_pct', self._torque_pct, actual['torque_limit_pct']),
                check('w_max_rev_s',      self._w_max,      actual['w_max_rev_s']),
                check('a_max_rev_s2',     self._a_max,      actual['a_max_rev_s2']),
                check('dec_max_rev_s2',   self._dec_max,    actual['dec_max_rev_s2']),
                check('sigmoid_ms',       self._sigmoid_ms, actual['sigmoid_ms']),
            ]
            all_ok = all(results)
            resp.success = all_ok
            resp.message = 'All parameters verified ✓' if all_ok else 'Some parameters mismatch — see node log'
        except Exception as e:
            resp.success = False
            resp.message = str(e)
        return resp

    def _on_disable_all(self, req, resp):
        """Immediately disable all drives (CW=0). Emergency stop — no motion."""
        try:
            from hardware_control.el6_can import disable
            for nid in self.node_ids:
                disable(self.rt.bus, nid)
            resp.success = True
            resp.message = "All drives disabled (CW=0)."
        except Exception as e:
            resp.success = False
            resp.message = str(e)
        return resp

    def _on_go_safe(self, req, resp):
        self.rt.go_safe_all_async(speed_scale=self.safe_speed_scale, tol_deg=self.safe_tol_deg)
        resp.success = True
        resp.message = "go_safe_all_async issued."
        return resp

    def _on_freeze_now(self, req, resp):
        self.rt.freeze_all_now()
        resp.success = True
        resp.message = "freeze_all_now issued (hold current angles)."
        return resp

    def _on_set_zero_here(self, req, resp):
        ok_all = True
        for nid in self.node_ids:
            ok_all = ok_all and bool(self.rt.set_zero_here(nid))
        resp.success = bool(ok_all)
        resp.message = "set_zero_here attempted for all nodes." + ("" if ok_all else " (some nodes missing position)")
        return resp

    # ---------------- Shutdown ----------------
    def destroy_node(self):
        try:
            if getattr(self, "rt", None) is not None:
                try:
                    if self.safe_on_shutdown:
                        self.get_logger().info(
                            "Safe shutdown: going to safe position (max 10s) then disabling drives.")
                        self.rt.safe_shutdown_all_blocking(
                            speed_scale=self.safe_speed_scale,
                            tol_deg=self.safe_tol_deg,
                            dwell_s=self.safe_dwell_s,
                            timeout_s=10.0,
                        )
                finally:
                    # Always disable drives — runs even if Ctrl+C is pressed again
                    # during safe_shutdown, or if safe_shutdown times out or raises.
                    self.rt.stop()
        finally:
            super().destroy_node()


def main():
    rclpy.init()
    node = EL6CanopenNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass   # bringup Shutdown() may have already called this


if __name__ == "__main__":
    main()
