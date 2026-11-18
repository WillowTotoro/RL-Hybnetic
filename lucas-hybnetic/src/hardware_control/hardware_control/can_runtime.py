#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
can_runtime.py  —  EL6-CAN runtime (velocity-mode core) using CANopen

PURPOSE
-------
A compact runtime that:
  • Brings one or more EL6-CAN servo drives to CiA-402 Velocity Mode (PVM),
  • Programs safety & motion gates directly on the drive (no host shaping):
        - 0x6072  Max torque                 (0.1% of rated)
        - 0x6080  Max motor speed            (rpm)          [absolute ceiling]
        - 0x607F  Max profile velocity       (pulses/s)     [profile cap]
        - 0x6081  Profile velocity           (pulses/s)     [PPM-friendly; harmless in PVM]
        - 0x6083  Profile acceleration       (pulses/s^2)
        - 0x6084  Profile deceleration       (pulses/s^2)
        - 0x2314  Leadshine PR3.14 jerk/sigmoid time (ms)   [0 disables; >0 smooths edges]
  • Starts two background threads:
        - a TPDO listener that updates per-node live state and short history,
        - a 100 Hz control loop that sends 0x60FF (velocity target) *only when needed*.
  • Exposes a clean API used by the GUI:
        - bringup_pvm(), set_mode_hold/spin(), set_velocity_all(), halt_all(),
          go_safe_all_async(), safe_shutdown_all_blocking(), set_zero_here(),
          set_safe_angle()/get_safe_angle(), set_mode_hold_bulk(), set_mode_spin_bulk(),
          run_angle_sequence_async(), set_pid_params_all(), stop().

ARCHITECTURE & CONTROL
----------------------
We operate in Velocity Mode (PVM). The *drive* performs trajectory shaping:
  - Acc/dec magnitude: 0x6083/0x6084 (pulses/s^2, we compute from output rev/s^2 via ppr_out),
  - Jerk/sigmoid smoothing: 0x2314 (ms) > 0 enables internal S-curve on the drive.
We DO NOT implement host-side ramps to avoid "double smoothing." We clamp the reference ω_ref by
a logical w_max and send it. The drive ramps it with its own profile.

UNITS (EL6)
-----------
  - 0x60FF Target speed (and 0x606C Actual speed) are in **pulses/s**.
  - 0x6064 Position is **pulses**.
  - 0x6077 Actual torque is **0.1 % of rated torque** (signed).
  - We present user values at the **OUTPUT shaft** using ppr_out = pulses per output revolution.

PDO EXPECTATION
---------------
We expect the following TPDO maps (as configured):
  - TPDO2 (0x280 + nid): [status(16), velocity(32 pulses/s), torque(16, 0.1% rated)]
  - TPDO3 (0x380 + nid): [position(32)]  OR [status(16), position(32)]
Adjust _parse_tpdo2/_parse_tpdo3 if your mapping differs.
"""

from __future__ import annotations
import time, threading, json, os
import can
from typing import Dict, List, Optional

# Low-level helpers (your el6_can.py)
from .el6_can import (
    sdo_write, sdo_read_i32, sdo_read_u16, sdo_read_u32,
    nmt, enable_pvm, wait_op_enabled, disable,
    pulses_per_output_rev, set_velocity_target,
)

# ---------------- Configuration ----------------

# Store prefs in the user's home directory so they survive colcon builds.
PREFS_PATH = os.path.expanduser("~/.config/hybnetic/el6_prefs.json")

# Safety / profile caps (output-side, user units)
DEFAULT_W_MAX_REV_S    = 0.5    # rev/s  (== 60 rpm)
DEFAULT_A_MAX_REV_S2   = 0.5    # rev/s^2
DEFAULT_DEC_MAX_REV_S2 = 0.5    # rev/s^2
DEFAULT_SIGMOID_MS     = 200    # 0 disables, >0 smooths edges

# Torque cap (0.1 % of rated torque)
HARD_TORQUE_LIMIT_0P1PCT = 1000

# Control loop
DEFAULT_CTRL_HZ = 100.0

# Following-error near stop (optional; harmless if unsupported)
DEFAULT_FE_REV = 0.30   # rev
DEFAULT_FE_MS  = 600    # ms

# History window for GUI
HIST_WINDOW_S = 60.0

# Optional torque display (None => show % only)
RATED_TORQUE_NM: Optional[float] = None


# ---------------- Runtime ----------------

class CanRuntime:
    def __init__(self, channel: str = "can1", node_ids=(0x02,), gear_ratio: float = 15.0,
                 ctrl_hz: float = DEFAULT_CTRL_HZ):
        self.bus = can.interface.Bus(channel=channel, interface="socketcan")
        self.node_ids: List[int] = list(node_ids)
        self.gear_ratio = float(gear_ratio)
        self.ctrl_hz = float(ctrl_hz)

        # Per-node scaling/offsets
        self.ppr_out: Dict[int, int] = {}                  # pulses per OUTPUT rev
        self.zero    : Dict[int, int]   = {nid: 0 for nid in self.node_ids}   # pulses mod ppr
        self.safe_angle: Dict[int, float] = {nid: 0.0 for nid in self.node_ids}  # deg

        # Per-node direction: +1 normal, -1 mirrored (for mechanically mirrored axes)
        self.dir: Dict[int, int] = {nid: +1 for nid in self.node_ids}

        # Overflow tracking: warn once per threshold crossing, not every tick
        self._overflow_warned: Dict[int, bool] = {nid: False for nid in self.node_ids}

        # Live state shared with GUI
        self.lock = threading.Lock()
        self.state = {
            nid: dict(status=0, angle_deg=0.0, rpm=0.0,
                      torque_pct=0.0, torque_nm=None,
                      pos_pulses=None, seen=0.0)
            for nid in self.node_ids
        }

        # Short history for plots
        self.hist = {nid: dict(ta=[], a=[], tr=[], r=[], tq=[], q=[]) for nid in self.node_ids}

        # Mild outer PID (deg -> rev/s). Logical clamp by w_max.
        self.pid = {
            nid: _PID(kp=0.004, ki=0.0001, kd=0.0,
                      w_max=0.9*DEFAULT_W_MAX_REV_S, slew=0.9*DEFAULT_A_MAX_REV_S2, dead=0.25)
            for nid in self.node_ids
        }

        # Targets
        self.mode = {nid: "hold" for nid in self.node_ids}   # 'hold' | 'spin'
        self.hold_target = {nid: 0.0 for nid in self.node_ids}    # deg
        self.spin_target = {nid: 0.0 for nid in self.node_ids}    # rev/s

        # Threads
        self._stop = threading.Event()
        self.listener_thread = threading.Thread(target=self._listener, daemon=True)
        self.ctrl_thread     = threading.Thread(target=self._control_loop, daemon=True)

        # Load prefs (zeros, safes, pid, dir)
        self._load_prefs()

        for nid in self.node_ids:
            print(f"[prefs] nid={nid} zero={self.zero.get(nid)} "
                    f"safe={self.safe_angle.get(nid)} dir={self.dir.get(nid)}")

    # ------------- Bring-up --------------

    def bringup_pvm(self,
                    w_max_rev_s: float = DEFAULT_W_MAX_REV_S,
                    a_max_rev_s2: float = DEFAULT_A_MAX_REV_S2,
                    dec_max_rev_s2: float = DEFAULT_DEC_MAX_REV_S2,
                    sigmoid_ms: int = DEFAULT_SIGMOID_MS,
                    torque_limit_pct: float = 100.0) -> None:


        # --- Phase 1: NMT → Operational ---
        # EL6 drives only respond to SDO once they reach Operational state.
        # Send NMT 0x01 first, then wait until TPDO traffic is seen from every
        # node — that proves each drive has transitioned and SDO is ready.
        for nid in self.node_ids:
            nmt(self.bus, 0x01, nid)

        needed = set(self.node_ids)
        deadline = time.time() + 5.0
        print(f"[bringup] Waiting for TPDO traffic from {[hex(n) for n in needed]} ...")
        while needed and time.time() < deadline:
            msg = self.bus.recv(timeout=0.05)
            if not msg:
                continue
            base = msg.arbitration_id & 0xF80
            if base == 0x280:
                needed.discard(msg.arbitration_id - 0x280)
            elif base == 0x380:
                needed.discard(msg.arbitration_id - 0x380)
        if needed:
            print(f"[bringup] WARNING: no TPDO seen from nodes {[hex(n) for n in needed]} — SDO may not work")
        else:
            print("[bringup] All nodes Operational (TPDOs seen)")

        # --- Phase 2: SDO configuration ---
        for nid in self.node_ids:
            ppr = pulses_per_output_rev(self.bus, nid, self.gear_ratio)
            self.ppr_out[nid] = ppr

            try:
                _wr_i32(self.bus, nid, 0x60FF, 0x00, 0)   # target velocity = 0 pulses/s
            except Exception:
                pass

            try:
                fe_pulses = int(round(max(0.0, DEFAULT_FE_REV) * ppr))
                _wr_u32(self.bus, nid, 0x60F4, 0x00, max(1, fe_pulses))
            except Exception:
                pass
            try:
                _wr_u16(self.bus, nid, 0x60F5, 0x00, max(0, int(DEFAULT_FE_MS)))
            except Exception:
                pass

            _wr_u16(self.bus, nid, 0x6072, 0x00, int(round(torque_limit_pct * 10)))

            rpm_ceiling = int(round(max(1.0, w_max_rev_s * 60.0)))
            _wr_u16(self.bus, nid, 0x6080, 0x00, max(1, min(0xFFFF, rpm_ceiling)))

            max_ps  = int(round(ppr * w_max_rev_s))
            acc_ps2 = int(round(ppr * a_max_rev_s2))
            dec_ps2 = int(round(ppr * dec_max_rev_s2))

            _wr_u32(self.bus, nid, 0x607F, 0x00, max_ps)
            _wr_u32(self.bus, nid, 0x6081, 0x00, max_ps)
            _wr_u32(self.bus, nid, 0x6083, 0x00, max(1, acc_ps2))
            _wr_u32(self.bus, nid, 0x6084, 0x00, max(1, dec_ps2))
            _wr_u16(self.bus, nid, 0x2314, 0x00, int(max(0, sigmoid_ms)))

            raw = int(self.zero.get(nid, 0))
            self.zero[nid] = raw % max(1, ppr)
            print(f"[bringup] nid={nid}  ppr={ppr}  loaded_zero={raw}  normalized_zero={self.zero[nid]}")

            # Warn if encoder counter is dangerously close to INT32 overflow.
            # At ppr=9_600_000 each full revolution adds 9.6 M counts; INT32_MAX
            # is 2_147_483_647.  Overflow causes the drive to fault and stop TPDO.
            try:
                pos_now = sdo_read_i32(self.bus, nid, 0x6064, 0x00)
                headroom = min(2_147_483_647 - pos_now, pos_now - (-2_147_483_648))
                headroom_deg = headroom / max(1, ppr) * 360.0
                if headroom_deg < 720.0:   # less than 2 full rotations left
                    print(f"[bringup] *** WARNING nid={nid}: encoder counter near overflow! "
                          f"pos={pos_now}  headroom={headroom_deg:.1f}°  "
                          f"— power-cycle this drive and recalibrate set_zero_here ***")
            except Exception:
                pass

        # --- Phase 3: CiA-402 enable ---
        for nid in self.node_ids:
            enable_pvm(self.bus, nid)
            ok, sw = wait_op_enabled(self.bus, nid)
            if not ok:
                nmt(self.bus, 0x81, nid)   # Reset Node
                time.sleep(0.3)
                nmt(self.bus, 0x01, nid)   # Operational
                time.sleep(0.1)
                enable_pvm(self.bus, nid)
                ok, sw = wait_op_enabled(self.bus, nid)
            if not ok:
                raise RuntimeError(f"Node 0x{nid:02X} not op-enabled. SW=0x{sw:04X}")

            # Immediately reassert 0 target after enable to defeat any ramp from residuals
            try:
                _wr_i32(self.bus, nid, 0x60FF, 0x00, 0)
            except Exception:
                pass

        # Freeze current angles so NOTHING moves at start (host target only; drive still at 0)
        self.freeze_all_now()

        # Start threads (listener first so state fills, then control)
        if not self.listener_thread.is_alive():
            self.listener_thread = threading.Thread(target=self._listener, daemon=True)
            self.listener_thread.start()
        if not self.ctrl_thread.is_alive():
            self.ctrl_thread = threading.Thread(target=self._control_loop, daemon=True)
            self.ctrl_thread.start()

    def debug_dump_calibration(self):
        print("=== EL6 PVM calibration dump ===")
        for nid in self.node_ids:
            ppr = self.ppr_out.get(nid)
            z   = self.zero.get(nid)
            saf = self.safe_angle.get(nid)
            dire= self.dir.get(nid)
            st  = self.state.get(nid, {})
            pos = st.get("pos_pulses")
            try:
                if pos is None:
                    pos = sdo_read_i32(self.bus, nid, 0x6064, 0x00)
            except Exception:
                pass
            ang_from_pos = None
            if ppr and pos is not None:
                ang_from_pos = self._angle_from_pos(nid, pos)
            print(f"nid=0x{nid:02X}  ppr_out={ppr}  zero_pulses={z}  dir={dire}  safe={saf}  "
                f"pos={pos}  angle_now={st.get('angle_deg')}  recomputed_angle={ang_from_pos}")

    # ------------- Public API ------------

    def set_mode_hold(self, nid: int, target_deg: float) -> None:
        self.mode[nid] = "hold"
        self.hold_target[nid] = float(target_deg % 360.0)

    def set_mode_spin(self, nid: int, rev_per_s: float) -> None:
        self.mode[nid] = "spin"
        self.spin_target[nid] = float(rev_per_s)

    def set_velocity_all(self, rev_per_s: float) -> None:
        for nid in self.node_ids:
            self.set_mode_spin(nid, rev_per_s)

    def set_mode_hold_bulk(self, angle_map: Dict[int, float]) -> None:
        """Update hold targets for many nodes *atomically* before next control tick."""
        for nid, ang in angle_map.items():
            self.mode[nid] = 'hold'
            self.hold_target[nid] = float(ang) % 360.0

    def set_mode_spin_bulk(self, w_map: Dict[int, float]) -> None:
        """Update spin targets for many nodes *atomically* before next control tick."""
        for nid, w in w_map.items():
            self.mode[nid] = 'spin'
            self.spin_target[nid] = float(w)

    def halt_all(self) -> None:
        for nid in self.node_ids:
            self.mode[nid] = "spin"
            self.spin_target[nid] = 0.0

    def safe_shutdown_all(self, dwell_s: float = 0.5) -> None:
        """Simple safe: go to per-node SAFE angles, then stop and disable."""
        for nid in self.node_ids:
            self.set_mode_hold(nid, self.safe_angle.get(nid, 0.0))
        time.sleep(max(0.0, dwell_s))
        self.halt_all()
        time.sleep(0.2)
        for nid in self.node_ids:
            try:
                disable(self.bus, nid)
            except Exception:
                pass

    # --- SAFE move helpers (async worker + blocking wrapper) ---
    def _angle_err_deg(self, nid: int, target_deg: float) -> float:
        """Shortest signed error (deg) between current angle and target."""
        st = self.state.get(nid, {})
        cur = float(st.get("angle_deg", 0.0))
        e = (target_deg - cur) % 360.0
        return e - 360.0 if e > 180.0 else e

    def go_safe_all_async(self, speed_scale: float = 0.25, tol_deg: float = 1.0,
                          settle_s: float = 0.3, max_s: float = 15.0) -> None:
        """Non-blocking: temporarily cap w_max, hold() all nodes at their SAFE angles, wait, restore."""
        if getattr(self, "_safe_thr", None) and self._safe_thr.is_alive():
            return
        # snapshot & reduce w_max
        self._saved_wmax = {}
        for nid in self.node_ids:
            w0 = float(self.pid[nid].w_max)
            self._saved_wmax[nid] = w0
            self.pid[nid].w_max = max(0.05, w0 * float(speed_scale))
        # command targets
        for nid in self.node_ids:
            self.set_mode_hold(nid, float(self.get_safe_angle(nid)))
        # worker waits for convergence then restores w_max
        def _worker():
            t0 = time.time()
            settled_since = None
            while True:
                all_in = True
                for nid in self.node_ids:
                    tgt = float(self.get_safe_angle(nid))
                    if abs(self._angle_err_deg(nid, tgt)) > float(tol_deg):
                        all_in = False
                        break
                if all_in:
                    if settled_since is None:
                        settled_since = time.time()
                    if (time.time() - settled_since) >= float(settle_s):
                        break
                else:
                    settled_since = None
                if (time.time() - t0) > float(max_s) or self._stop.is_set():
                    break
                time.sleep(0.05)
            # restore caps
            try:
                for nid in self.node_ids:
                    self.pid[nid].w_max = self._saved_wmax.get(nid, self.pid[nid].w_max)
            except Exception:
                pass
        self._safe_thr = threading.Thread(target=_worker, name="go_safe_async", daemon=True)
        self._safe_thr.start()

    def safe_shutdown_all_blocking(self, speed_scale: float = 0.25, tol_deg: float = 1.0,
                                   dwell_s: float = 0.5, timeout_s: float = 15.0) -> None:
        """Blocking SAFE move: cap, go to SAFE, wait or timeout, halt, then restore caps."""
        self.go_safe_all_async(speed_scale=speed_scale, tol_deg=tol_deg, settle_s=0.3, max_s=timeout_s)
        # wait loop
        t0 = time.time()
        while (time.time() - t0) < float(timeout_s):
            all_ok = True
            for nid in self.node_ids:
                tgt = float(self.get_safe_angle(nid))
                if abs(self._angle_err_deg(nid, tgt)) > float(tol_deg):
                    all_ok = False
                    break
            if all_ok:
                break
            time.sleep(0.05)
        self.halt_all()
        if dwell_s > 0:
            time.sleep(dwell_s)

    def stop(self) -> None:
        """Stop threads, silence drives, disable, save prefs, close bus."""
        # 1. Signal all threads to exit
        self._stop.set()

        # 2. Join threads so no thread is using the bus when we do SDO/shutdown.
        #    listener exits within one recv timeout (0.05 s); ctrl_loop within one tick.
        for attr in ('ctrl_thread', 'listener_thread', '_safe_thr', '_seq_thread'):
            thr = getattr(self, attr, None)
            if thr is not None and thr.is_alive():
                thr.join(timeout=0.5)

        # 3. NMT Pre-Operational broadcast — single frame, no handshake, cannot be
        #    interrupted mid-protocol.  Silences all drives on the bus immediately
        #    before any SDO operations, preventing CAN protocol collisions.
        try:
            self.bus.send(can.Message(arbitration_id=0x000, is_extended_id=False,
                                      data=bytes([0x80, 0x00])))
            time.sleep(0.05)
        except Exception:
            pass

        # 4. SDO disable each drive (belt-and-suspenders; drives already silenced).
        try:
            for nid in self.node_ids:
                disable(self.bus, nid)
        except Exception:
            pass

        self._save_prefs()
        try:
            self.bus.shutdown()
        except Exception:
            pass
        
    
    # -------- ZERO / SAFE / PID ----------

    def set_zero_here(self, nid: int, target_deg: float | None = None) -> bool:
        """Set display zero using current absolute pos (pulses mod ppr). Keep motor still."""
        pos = self.state[nid]['pos_pulses']
        if pos is None:
            try:
                pos = sdo_read_i32(self.bus, nid, 0x6064, 0x00)
            except Exception:
                return False
        ppr = max(1, int(self.ppr_out.get(nid, 1)))
        if target_deg is None:
            self.zero[nid] = pos % ppr
        else:
            desired = int(round(((float(target_deg) % 360.0) / 360.0) * ppr))
            self.zero[nid] = ((pos % ppr) - desired) % ppr
        print(f"[zero] nid={nid}  pos={pos}  ppr={ppr}  new_zero={self.zero[nid]}  saved_to={PREFS_PATH}")
        self.set_mode_hold(nid, 0.0)
        self._save_prefs()
        return True

    def set_safe_angle(self, nid: int, deg: float) -> None:
        self.safe_angle[nid] = float(deg % 360.0)
        self._save_prefs()

    def get_safe_angle(self, nid: int) -> float:
        return float(self.safe_angle.get(nid, 0.0))

    def set_pid_params_all(self, kp: float, ki: float, kd: float,
                           w_max: float, slew: float, dead: float) -> None:
        for nid in self.node_ids:
            p = self.pid[nid]
            p.kp, p.ki, p.kd = float(kp), float(ki), float(kd)
            p.w_max, p.slew, p.dead = float(w_max), float(slew), float(dead)
        self._save_prefs()

    # --- Drive limit helpers (apply at runtime, read back for validation) ---

    def apply_drive_limits(self,
                           w_max_rev_s: float,
                           a_max_rev_s2: float,
                           dec_max_rev_s2: float,
                           torque_limit_pct: float,
                           sigmoid_ms: int) -> None:
        """Write motion limits to all drives via SDO and update PID logical w_max."""
        torque_01pct = int(round(torque_limit_pct * 10.0))  # % → 0.1% units
        for nid in self.node_ids:
            ppr     = max(1, self.ppr_out.get(nid, 1))
            max_ps  = max(1, int(round(ppr * w_max_rev_s)))
            acc_ps2 = max(1, int(round(ppr * a_max_rev_s2)))
            dec_ps2 = max(1, int(round(ppr * dec_max_rev_s2)))
            rpm_ceil = max(1, min(0xFFFF, int(round(w_max_rev_s * 60.0))))

            _wr_u16(self.bus, nid, 0x6072, 0x00, torque_01pct)
            _wr_u16(self.bus, nid, 0x6080, 0x00, rpm_ceil)
            _wr_u32(self.bus, nid, 0x607F, 0x00, max_ps)
            _wr_u32(self.bus, nid, 0x6081, 0x00, max_ps)
            _wr_u32(self.bus, nid, 0x6083, 0x00, acc_ps2)
            _wr_u32(self.bus, nid, 0x6084, 0x00, dec_ps2)
            _wr_u16(self.bus, nid, 0x2314, 0x00, int(max(0, sigmoid_ms)))
            # Also update PID logical cap so the control loop respects the new limit
            self.pid[nid].w_max = float(w_max_rev_s)

    def read_drive_params(self, nid: int) -> dict:
        """Read motion limits from one drive via SDO. Returns human-readable dict."""
        ppr = max(1, self.ppr_out.get(nid, 1))
        torque_01pct = sdo_read_u16(self.bus, nid, 0x6072, 0x00)
        max_rpm      = sdo_read_u16(self.bus, nid, 0x6080, 0x00)
        max_vel_ps   = sdo_read_u32(self.bus, nid, 0x607F, 0x00)
        acc_ps2      = sdo_read_u32(self.bus, nid, 0x6083, 0x00)
        dec_ps2      = sdo_read_u32(self.bus, nid, 0x6084, 0x00)
        sigmoid_ms   = sdo_read_u16(self.bus, nid, 0x2314, 0x00)
        return {
            'torque_limit_pct': round(torque_01pct * 0.1, 1),
            'w_max_rev_s':      round(max_vel_ps / ppr, 4),
            'w_max_rpm':        max_rpm,
            'a_max_rev_s2':     round(acc_ps2 / ppr, 4),
            'dec_max_rev_s2':   round(dec_ps2 / ppr, 4),
            'sigmoid_ms':       sigmoid_ms,
        }

    # --- Direction helpers (persisted) ---
    def set_dir(self, nid: int, mirrored: bool) -> None:
        """mirrored=False => +1 (normal); True => -1 (mirrored)."""
        self.dir[nid] = -1 if mirrored else +1
        self._save_prefs()

    def get_dir(self, nid: int) -> int:
        return int(self.dir.get(nid, +1))

    # ------------- Listener --------------

    def _listener(self) -> None:
        while not self._stop.is_set():
            msg = self.bus.recv(timeout=0.05)
            if not msg:
                continue
            base = msg.arbitration_id & 0xF80
            if base == 0x280:       # TPDO2
                nid = msg.arbitration_id - 0x280
                self._parse_tpdo2(nid, msg.data)
            elif base == 0x380:     # TPDO3
                nid = msg.arbitration_id - 0x380
                self._parse_tpdo3(nid, msg.data)

    def _parse_tpdo2(self, nid: int, data: bytes) -> None:
        """Decode TPDO2 payload into status/rpm/torque and push to state+history."""
        if nid not in self.state or len(data) < 8:
            return
        status = int.from_bytes(data[0:2], 'little', signed=False)
        vel_ps = int.from_bytes(data[2:6], 'little', signed=True)
        tq01   = int.from_bytes(data[6:8], 'little', signed=True)  # 0.1 % rated (signed)
        now = time.time()

        ppr = max(1, self.ppr_out.get(nid, 1))
        # Display rpm consistent across mirrored axes:
        rpm_drive = (vel_ps / ppr) * 60.0
        rpm_disp  = rpm_drive * self.get_dir(nid)

        tq_pct = tq01 * 0.1
        tq_nm = (RATED_TORQUE_NM * (tq_pct / 100.0)) if RATED_TORQUE_NM is not None else None

        with self.lock:
            st = self.state[nid]
            st['status'] = status
            st['rpm'] = rpm_disp
            st['torque_pct'] = tq_pct
            st['torque_nm'] = tq_nm
            st['seen'] = now

            H = self.hist[nid]
            H['tr'].append(now); H['r'].append(rpm_disp)
            H['tq'].append(now); H['q'].append(tq_pct)
            _trim_hist(H, now)

    def _parse_tpdo3(self, nid: int, data: bytes) -> None:
        """Decode TPDO3 payload into position (and optional status) and push to state+history."""
        if nid not in self.state or len(data) < 4:
            return
        if len(data) >= 6:
            status = int.from_bytes(data[0:2], 'little', signed=False); off = 2
        else:
            status = None; off = 0

        pos = int.from_bytes(data[off:off+4], 'little', signed=True)
        now = time.time()

        ppr = max(1, self.ppr_out.get(nid, 1))
        z   = self.zero.get(nid, 0)

        # Runtime overflow guard — warn while there is still time to react.
        # At ppr=9_600_000: 50 revolutions = 480_000_000 counts of headroom ≈ 8 min at max speed.
        headroom = min(2_147_483_647 - pos, pos - (-2_147_483_648))
        headroom_revs = headroom / max(1, ppr)
        if headroom_revs < 50.0:
            if not self._overflow_warned.get(nid, False):
                self._overflow_warned[nid] = True
                print(
                    f"\n*** ENCODER OVERFLOW WARNING  nid={nid} ***\n"
                    f"    pos={pos}  headroom={headroom_revs:.1f} output revolutions left\n"
                    f"    Power-cycle this drive soon to reset the counter.\n"
                    f"    At current speed: only minutes until drive faults!\n",
                    flush=True)
        else:
            self._overflow_warned[nid] = False   # reset once counter is safely clear
        disp = (pos % ppr - z) % ppr
        angle_raw = 360.0 * (disp / float(ppr))

        # Display angle same reference on mirrored axes
        if self.get_dir(nid) < 0:
            angle = (360.0 - angle_raw) % 360.0
        else:
            angle = angle_raw

        with self.lock:
            st = self.state[nid]
            if status is not None:
                st['status'] = status
            st['pos_pulses'] = pos
            st['angle_deg']  = angle
            st['seen'] = now

            H = self.hist[nid]
            H['ta'].append(now); H['a'].append(angle)
            _trim_hist(H, now)

    # ------------- Control loop -----------

    def _control_loop(self) -> None:
        dt = 1.0 / max(1.0, self.ctrl_hz)
        last_sent: Dict[int, tuple[Optional[int], float]] = {}  # nid -> (last_v_ps, last_ts)

        while not self._stop.is_set():
            tick = time.time()

            for nid in self.node_ids:
                p = self.pid[nid]
                ppr = max(1, self.ppr_out.get(nid, 1))

                # Staleness guard: if TPDO feedback is older than 500 ms the encoder
                # is silent (CAN glitch, drive fault).  Command zero and reset the PID
                # so the integrator does not wind up during the blackout.
                feedback_age = tick - self.state[nid].get('seen', 0.0)
                if feedback_age > 0.5:
                    import logging
                    logging.getLogger(__name__).warning(
                        'node 0x%02X: TPDO silent for %.2f s — holding velocity at 0',
                        nid, feedback_age)
                    p._ei = 0.0; p._prev_e = 0.0; p._prev_w = 0.0
                    w_ref = 0.0
                # Reference speed (rev/s)
                elif self.mode[nid] == 'spin':
                    w_ref = float(self.spin_target[nid])
                else:
                    cur = self.state[nid]['angle_deg']
                    e = _shortest_deg(self.hold_target[nid], cur)   # signed deg error
                    w_ref = p.step(e, dt)                           # deg -> rev/s (mild)
                # Logical clamp
                w_ref = max(-p.w_max, min(+p.w_max, w_ref))

                # flip command for mirrored axes
                w_cmd = w_ref * self.get_dir(nid)

                # Convert to pulses/s and send on meaningful change (or ≥50 ms)
                v_ps = int(round(w_cmd * ppr))
                last_v, last_t = last_sent.get(nid, (None, 0.0))
                if last_v is None or abs(v_ps - last_v) >= 1 or (tick - last_t) > 0.050:
                    # NOTE: send w_cmd (already flipped), not w_ref
                    set_velocity_target(self.bus, nid, ppr, w_cmd)
                    last_sent[nid] = (v_ps, tick)

            # keep loop rate
            rem = dt - (time.time() - tick)
            if rem > 0:
                time.sleep(rem)

    # ------------- Helpers ----------------

    def _angle_from_pos(self, nid: int, pos_pulses: int) -> float:
        ppr = max(1, self.ppr_out.get(nid, 1))
        z   = self.zero.get(nid, 0)
        disp = (pos_pulses % ppr - z) % ppr
        return 360.0 * (disp / float(ppr))
    
    def _angle_from_pos_display(self, nid: int, pos_pulses: int) -> float:
        """Angle in the same convention as state['angle_deg'] (i.e., mirroring applied)."""
        ppr = max(1, self.ppr_out.get(nid, 1))
        z   = self.zero.get(nid, 0)
        disp = (pos_pulses % ppr - z) % ppr
        angle_raw = 360.0 * (disp / float(ppr))
        return (360.0 - angle_raw) % 360.0 if self.get_dir(nid) < 0 else angle_raw


    def freeze_all_now(self) -> None:
        """Hold each node's **current** orientation to avoid any startup motion."""
        for nid in self.node_ids:
            try:
                pos = self.state[nid]['pos_pulses']
                if pos is None:
                    pos = sdo_read_i32(self.bus, nid, 0x6064, 0x00)
                ang_disp = self._angle_from_pos_display(nid, pos)
                self.set_mode_hold(nid, ang_disp)
            except Exception:
                self.set_mode_spin(nid, 0.0)

    def get_pos_pulses(self, nid: int, fresh_s: float = 0.5) -> Optional[int]:
        st = self.state.get(nid, {})
        now = time.time()
        if st and st.get("pos_pulses") is not None and (now - st.get("seen", 0)) <= float(fresh_s):
            return int(st["pos_pulses"])
        try:
            return sdo_read_i32(self.bus, nid, 0x6064, 0x00)
        except Exception:
            return None

    # ------------- Sequence runner ------------

    def run_angle_sequence_async(
        self,
        steps: List[Dict[int, float]],
        tol_deg: float = 1.0,
        settle_s: float = 0.2,
        step_timeout_s: float = 8.0,
        log_csv_path: Optional[str] = None,
        log_hz: float = 25.0,
    ) -> None:
        """
        steps: list of {nid: angle_deg} dicts. For each step we bulk-set hold targets,
               then wait until all nodes are within tol_deg (or timeout), then dwell.
        If log_csv_path is given, record time, and per-node angle/rpm/torque during the run.
        """
        if getattr(self, "_seq_thread", None) and self._seq_thread.is_alive():
            return

        def _worker():
            f = None
            if log_csv_path:
                f = open(log_csv_path, "w", buffering=1)
                # header
                cols = ["t"]
                for nid in self.node_ids:
                    cols += [f"a_{nid:02X}", f"rpm_{nid:02X}", f"q_{nid:02X}"]
                f.write(",".join(cols) + "\n")

            def _log_row(tnow: float):
                if not f:
                    return
                row = [f"{tnow:.3f}"]
                for nid in self.node_ids:
                    st = self.state[nid]
                    row += [f"{st.get('angle_deg', 0.0):.3f}",
                            f"{st.get('rpm', 0.0):.3f}",
                            f"{st.get('torque_pct', 0.0):.2f}"]
                f.write(",".join(row) + "\n")

            try:
                t_last = 0.0
                log_dt = 1.0 / max(1.0, float(log_hz))

                for step in steps:
                    # parallel apply
                    self.set_mode_hold_bulk(step)

                    # wait for in-tolerance or timeout
                    t0 = time.time()
                    settled_since = None
                    while True:
                        now = time.time()

                        # periodic logging
                        if f and (now - t_last) >= log_dt:
                            _log_row(now)
                            t_last = now

                        all_ok = True
                        for nid, tgt in step.items():
                            e = self._angle_err_deg(nid, tgt)
                            if abs(e) > tol_deg:
                                all_ok = False
                                break
                        if all_ok:
                            if settled_since is None:
                                settled_since = now
                            if (now - settled_since) >= settle_s:
                                break
                        else:
                            settled_since = None

                        if (now - t0) > step_timeout_s:
                            break
                        if self._stop.is_set():
                            return
                        time.sleep(0.02)

                # final dwell log
                if f:
                    for _ in range(int(0.3 / log_dt)):
                        _log_row(time.time())
                        time.sleep(log_dt)
            finally:
                if f:
                    f.close()

        self._seq_thread = threading.Thread(target=_worker, name="seq", daemon=True)
        self._seq_thread.start()

    # ------------- Persistence ------------

    def _load_prefs(self):
        try:
            with open(PREFS_PATH, "r") as f:
                d = json.load(f)
        except Exception:
            return

        zeros = d.get("zeros", {})
        for k, v in zeros.items():
            try:
                self.zero[int(k, 0) if isinstance(k, str) else int(k)] = int(v)
            except Exception:
                pass

        safes = d.get("safes", {})
        for k, v in safes.items():
            try:
                self.safe_angle[int(k, 0) if isinstance(k, str) else int(k)] = float(v) % 360.0
            except Exception:
                pass

        pid = d.get("pid", {})
        if pid:
            n0 = self.node_ids[0]
            kp   = float(pid.get("kp",   self.pid[n0].kp))
            ki   = float(pid.get("ki",   self.pid[n0].ki))
            kd   = float(pid.get("kd",   self.pid[n0].kd))
            wmax = float(pid.get("w_max",self.pid[n0].w_max))
            slew = float(pid.get("slew", self.pid[n0].slew))
            dead = float(pid.get("dead", self.pid[n0].dead))
            for nid in self.node_ids:
                p = self.pid[nid]
                p.kp, p.ki, p.kd = kp, ki, kd
                p.w_max, p.slew, p.dead = wmax, slew, dead

        # Direction map (accept both "dir" and legacy "dire")
        dirs = {}
        if isinstance(d.get("dir"), dict):
            dirs.update(d.get("dir", {}))
        if isinstance(d.get("dire"), dict):
            dirs.update(d.get("dire", {}))
        for k, v in dirs.items():
            try:
                self.dir[int(k, 0) if isinstance(k, str) else int(k)] = +1 if int(v) >= 0 else -1
            except Exception:
                pass

    def _save_prefs(self):
        """Merge-save: update only current nodes, preserve others."""
        tmp = PREFS_PATH + ".tmp"

        # Load existing file so we keep entries for nodes not in this session
        try:
            with open(PREFS_PATH, "r") as f:
                existing = json.load(f)
        except Exception:
            existing = {}

        zeros = dict(existing.get("zeros", {}))
        safes = dict(existing.get("safes", {}))
        dire = dict(existing.get("dire", {}))    # keep legacy
        dirn = dict(existing.get("dir",   {}))   # new key

        # Update/insert entries for the nodes managed by this runtime
        for nid in self.node_ids:
            zeros[str(nid)] = int(self.zero.get(nid, 0))
            safes[str(nid)] = float(self.safe_angle.get(nid, 0.0))
            val = int(self.dir.get(nid, +1))
            dire[str(nid)] = val
            dirn[str(nid)] = val

        n0 = self.node_ids[0]
        out = {
            "zeros": zeros,
            "safes": safes,
            "dire": dire,  # legacy for compatibility
            "dir":  dirn,  # new canonical key
            # PID is kept global for now (applied to all nodes on load)
            "pid": {
                "kp":   float(self.pid[n0].kp),
                "ki":   float(self.pid[n0].ki),
                "kd":   float(self.pid[n0].kd),
                "w_max":float(self.pid[n0].w_max),
                "slew": float(self.pid[n0].slew),
                "dead": float(self.pid[n0].dead),
            }
        }

        try:
            os.makedirs(os.path.dirname(PREFS_PATH), exist_ok=True)
            with open(tmp, "w") as f:
                json.dump(out, f, indent=2)
            os.replace(tmp, PREFS_PATH)
        except Exception as e:
            print(f"[prefs] ERROR: could not save to {PREFS_PATH}: {e}")


# ---------------- Utilities ----------------

def _wr_u16(bus, nid, idx, sub, val_u16):
    sdo_write(bus, nid, idx, sub, int(val_u16).to_bytes(2, 'little', signed=False))

def _wr_u32(bus, nid, idx, sub, val_u32):
    sdo_write(bus, nid, idx, sub, int(val_u32).to_bytes(4, 'little', signed=False))

def _wr_i32(bus, nid, idx, sub, val_i32):
    sdo_write(bus, nid, idx, sub, int(val_i32).to_bytes(4, 'little', signed=True))

def _trim_hist(H: dict, now: float, window_s: float = HIST_WINDOW_S):
    Ta, A = H['ta'], H['a']
    while Ta and (now - Ta[0]) > window_s:
        Ta.pop(0); A.pop(0)
    Tr, R = H['tr'], H['r']
    while Tr and (now - Tr[0]) > window_s:
        Tr.pop(0); R.pop(0)
    Tq, Q = H['tq'], H['q']
    while Tq and (now - Tq[0]) > window_s:
        Tq.pop(0); Q.pop(0)

def _shortest_deg(target_deg: float, current_deg: float) -> float:
    d = (target_deg - current_deg) % 360.0
    return d - 360.0 if d > 180.0 else d


class _PID:
    """Very mild outer PID for HOLD mode (deg -> rev/s). Drive shapes via 6083/6084/2314."""
    def __init__(self, kp: float, ki: float, kd: float,
                 w_max: float, slew: float, dead: float):
        self.kp = float(kp); self.ki = float(ki); self.kd = float(kd)
        self.w_max = float(w_max); self.slew = float(slew); self.dead = float(dead)
        self._ei = 0.0
        self._prev_e = 0.0
        self._prev_w = 0.0

    def step(self, err_deg: float, dt: float) -> float:
        # Deadband: zero output & reset integrator to avoid "push" at rest
        if abs(err_deg) <= self.dead:
            self._ei = 0.0
            self._prev_e = 0.0
            self._prev_w = 0.0
            return 0.0

        e = float(err_deg)
        self._ei += e * dt
        de = (e - self._prev_e) / max(1e-6, dt)
        self._prev_e = e

        w = self.kp * e + self.ki * self._ei + self.kd * de

        # Basic anti-windup: if saturating in direction of error, undo last I step
        if abs(w) >= self.w_max and (w * e) > 0:
            self._ei -= e * dt

        # Slew rate limit: cap how fast the velocity command can change per tick
        if self.slew > 0.0:
            max_delta = self.slew * dt
            w = max(self._prev_w - max_delta, min(self._prev_w + max_delta, w))
        self._prev_w = w

        return w
