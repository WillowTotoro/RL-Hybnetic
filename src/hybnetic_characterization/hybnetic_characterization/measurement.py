"""
Measurement sequences for field characterization.

Both sequences run in a background thread so the GUI and ROS spin stay responsive.
Progress is reported via a callback: on_progress(message: str).
Completion is reported via: on_done(success: bool, message: str).
"""

import csv
import math
import os
import time
import datetime
import numpy as np

from .motor_control import angles_deg_to_jointstate, velocity_jointstate

# ── Sweep parameters ─────────────────────────────────────────────────────────

STEP_DEG         = 30    # magnet rotation step size [deg]
SETTLE_TOL_DEG   = 0.5   # position tolerance to consider a move done [deg]
SETTLE_TIMEOUT_S =  8.0  # max wait per move (all steps are 30°; drive takes shortest path,
                         # so 30° × gear15 = 450° motor = ~2.5 s travel; 8 s is 3× margin)
SETTLE_DWELL_S   = 0.5   # extra hold after settled (vibration dies down before reading)
SAMPLES_PER_STEP = 10    # sensor readings to average per step

CURRENT_MIN_A    = -5.0
CURRENT_MAX_A    =  5.0
CURRENT_STEP_A   =  0.25
CURRENT_SETTLE_S =  0.2  # settle after each current change (no motor move needed)
STATIC_MAGNET_DEG = 0.0  # angle for all non-sweeping magnets

OUTPUT_DIR = os.path.expanduser("~/hybnetic_measurements")


def _make_output_dir(label: str) -> str:
    """One folder per label; CSV files are timestamped so they never overwrite."""
    safe_label = label.strip().replace(" ", "_") or "unlabelled"
    path = os.path.join(OUTPUT_DIR, safe_label)
    os.makedirs(path, exist_ok=True)
    return path


def _timestamped_csv(out_dir: str, label: str, prefix: str) -> str:
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_label = label.strip().replace(" ", "_") or "unlabelled"
    return os.path.join(out_dir, f"{safe_label}_{prefix}_{ts}.csv")


def _angle_diff_deg(a: float, b: float) -> float:
    """Smallest signed difference a - b on a circle [−180, 180]."""
    d = (a - b) % 360.0
    return d - 360.0 if d > 180.0 else d


def _wait_settled(get_actual_angles_deg, target_angles_deg: list[float],
                  stop_flag, on_progress,
                  tol_deg: float = SETTLE_TOL_DEG,
                  timeout_s: float = SETTLE_TIMEOUT_S,
                  dwell_s: float = SETTLE_DWELL_S) -> bool:
    """
    Poll actual magnet angles until all four are within tol_deg of their targets,
    then hold for dwell_s.  Returns True if settled in time, False on timeout or abort.

    Using angle feedback rather than a fixed sleep handles variable motor speed and
    load. All steps in the sweep are 30° (the drive takes the shortest angular path,
    so the 330°→0° inter-magnet return is also just 30° forward).
    """
    deadline = time.monotonic() + timeout_s
    last_log = 0.0

    while time.monotonic() < deadline:
        if stop_flag.is_set():
            return False

        actual = get_actual_angles_deg()
        errs = [abs(_angle_diff_deg(actual[i], target_angles_deg[i])) for i in range(4)]

        if all(e < tol_deg for e in errs):
            if dwell_s > 0:
                time.sleep(dwell_s)
            return True

        now = time.monotonic()
        if now - last_log > 3.0:
            err_str = "  ".join(f"M{i+1}:{errs[i]:.1f}°" for i in range(4))
            on_progress(f"  waiting for motors … {err_str}")
            last_log = now

        time.sleep(0.1)

    on_progress(f"  ⚠ settle timeout after {timeout_s:.0f} s — recording anyway")
    return False


# ── Magnet rotation sweep ─────────────────────────────────────────────────────

MAGNET_SWEEP_COLUMNS = [
    "magnet_id", "commanded_angle_deg",
    "actual_m1_deg", "actual_m2_deg", "actual_m3_deg", "actual_m4_deg",
    "sample_idx", "Bx_mT", "By_mT", "Bz_mT",
]


def run_magnet_sweep(publish_cmd, get_actual_angles_deg, sensor,
                     label: str, on_progress, on_done, stop_flag,
                     on_sensor=None):
    """
    For each of the 4 magnets: rotate it 0→360° in STEP_DEG increments,
    other magnets held at STATIC_MAGNET_DEG. Record SAMPLES_PER_STEP readings per step.

    publish_cmd(JointState)          — callable, sends motor command
    get_actual_angles_deg() -> list  — callable, returns [m1,m2,m3,m4] actual angles [deg]
    sensor                           — Sensor instance (already open)
    stop_flag                        — threading.Event; set to abort early
    on_sensor((Bx,By,Bz))           — optional callback for live display updates
    """
    out_dir = _make_output_dir(label)
    csv_path = _timestamped_csv(out_dir, label, "magnet_sweep")

    steps = list(range(0, 360, STEP_DEG))
    total_steps = len(steps) * 4
    step_count = 0

    try:
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(MAGNET_SWEEP_COLUMNS)

            for magnet_idx in range(4):
                if stop_flag.is_set():
                    on_done(False, "Aborted by user")
                    return

                on_progress(f"── Magnet {magnet_idx + 1} / 4 ──")

                for step_deg in steps:
                    if stop_flag.is_set():
                        on_done(False, "Aborted by user")
                        return

                    # Build command: sweeping magnet at step_deg, others at static
                    target = [STATIC_MAGNET_DEG] * 4
                    target[magnet_idx] = float(step_deg)
                    publish_cmd(angles_deg_to_jointstate(target))

                    # Wait until all motors reach their targets (feedback-based)
                    _wait_settled(get_actual_angles_deg, target,
                                  stop_flag, on_progress)
                    if stop_flag.is_set():
                        on_done(False, "Aborted by user")
                        return

                    actual = get_actual_angles_deg()

                    # Prime the sensor after settling: flush stale buffer and
                    # confirm the stream is live before taking samples.
                    try:
                        sensor.read_one_reliable()
                    except RuntimeError:
                        on_progress(f"  ⚠ M{magnet_idx+1} @ {step_deg}° "
                                    f"sensor not responding after settle")
                    for sample_idx in range(SAMPLES_PER_STEP):
                        if stop_flag.is_set():
                            on_done(False, "Aborted by user")
                            return
                        result = sensor.read_one()
                        if result is None:
                            on_progress(f"  ⚠ M{magnet_idx+1} @ {step_deg}° "
                                        f"sample {sample_idx} read failed, skipping")
                            continue
                        Bx, By, Bz = result
                        if on_sensor:
                            on_sensor((Bx, By, Bz))
                        writer.writerow([
                            magnet_idx + 1, step_deg,
                            f"{actual[0]:.3f}", f"{actual[1]:.3f}",
                            f"{actual[2]:.3f}", f"{actual[3]:.3f}",
                            sample_idx, f"{Bx:.6f}", f"{By:.6f}", f"{Bz:.6f}",
                        ])

                    step_count += 1
                    on_progress(
                        f"  M{magnet_idx+1} @ {step_deg}°  actual [{actual[0]:.1f} "
                        f"{actual[1]:.1f} {actual[2]:.1f} {actual[3]:.1f}]°  "
                        f"({step_count}/{total_steps})")

                f.flush()

        on_done(True, f"Magnet sweep saved to:\n{csv_path}")

    except Exception as e:
        on_done(False, f"Error during magnet sweep: {e}")


# ── Current sweep ─────────────────────────────────────────────────────────────

CURRENT_SWEEP_COLUMNS = [
    "current_A", "measured_current_A",
    "actual_m1_deg", "actual_m2_deg", "actual_m3_deg", "actual_m4_deg",
    "sample_idx", "Bx_mT", "By_mT", "Bz_mT",
]

# Sweep order: 0 → +max → 0 → -max → 0  (full symmetric loop)
# _half = [0, step, 2*step, ..., max]
_half = [round(v, 2)
         for v in np.arange(0, CURRENT_MAX_A + CURRENT_STEP_A / 2, CURRENT_STEP_A)]
CURRENT_STEPS = (
    _half +                      # 0 → +max
    _half[-2::-1] +              # +max-step → 0
    [-v for v in _half[1:]] +   # -step → -max
    [-v for v in _half[-2::-1]] # -max+step → 0
)


def run_current_sweep(publish_cmd, get_actual_angles_deg, send_coil_current,
                      get_actual_coil_current,
                      sensor, label: str, on_progress, on_done, stop_flag,
                      on_sensor=None):
    """
    Move all magnets to STATIC_MAGNET_DEG, then sweep coil current.

    send_coil_current(amps: float)      — callable, publishes to /hybnetic/magnetic_inputs
    get_actual_coil_current() -> float  — callable, returns measured current [A]
    on_sensor((Bx,By,Bz))              — optional callback for live display updates
    """
    out_dir = _make_output_dir(label)
    csv_path = _timestamped_csv(out_dir, label, "current_sweep")

    try:
        # Move all magnets to static position and wait for arrival
        on_progress("Moving all magnets to 0° …")
        target = [STATIC_MAGNET_DEG] * 4
        publish_cmd(angles_deg_to_jointstate(target))
        _wait_settled(get_actual_angles_deg, target, stop_flag, on_progress)
        if stop_flag.is_set():
            on_done(False, "Aborted by user")
            return

        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(CURRENT_SWEEP_COLUMNS)

            prev_result = None
            frozen_count = 0

            for i, current_A in enumerate(CURRENT_STEPS):
                if stop_flag.is_set():
                    on_done(False, "Aborted by user")
                    return

                send_coil_current(current_A)
                time.sleep(CURRENT_SETTLE_S)

                actual = get_actual_angles_deg()
                measured_A = get_actual_coil_current()
                result = sensor.read_one_fresh()  # flush buffer, read one value
                while result is None:
                    if stop_flag.is_set():
                        on_done(False, "Aborted by user")
                        return
                    on_progress(f"  {current_A:+.2f} A  → ⚠ sensor not ready, retrying …")
                    result = sensor.read_one_fresh()

                # Frozen-value backstop
                if result == prev_result:
                    frozen_count += 1
                    if frozen_count >= 5:
                        on_progress("  ⚠ sensor frozen — reconnecting ...")
                        try:
                            sensor.reconnect()
                            sensor.read_one_reliable()
                        except Exception:
                            pass
                        frozen_count = 0
                        result = sensor.read_one_fresh()
                        if result is None:
                            on_progress(f"  {current_A:+.2f} A  → ⚠ sensor read failed after reconnect, skipping")
                            prev_result = None
                            continue
                else:
                    frozen_count = 0
                prev_result = result

                Bx, By, Bz = result
                if on_sensor:
                    on_sensor((Bx, By, Bz))
                writer.writerow([
                    f"{current_A:.2f}", f"{measured_A:.4f}",
                    f"{actual[0]:.3f}", f"{actual[1]:.3f}",
                    f"{actual[2]:.3f}", f"{actual[3]:.3f}",
                    0, f"{Bx:.6f}", f"{By:.6f}", f"{Bz:.6f}",
                ])

                on_progress(f"  {current_A:+.2f} A  (meas {measured_A:+.3f} A)  →  "
                            f"Bx={Bx:+.3f}  By={By:+.3f}  Bz={Bz:+.3f} mT  "
                            f"({i+1}/{len(CURRENT_STEPS)})")

            f.flush()

        on_done(True, f"Current sweep saved to:\n{csv_path}")

    except Exception as e:
        on_done(False, f"Error during current sweep: {e}")


# ── Continuous rotation sweep ─────────────────────────────────────────────────

CONTINUOUS_N_TURNS     = 3
CONTINUOUS_SPEED_DEG_S = 36.0    # 0.1 rev/s output shaft  (≈ 6 rpm motor)

CONTINUOUS_SWEEP_COLUMNS = [
    "timestamp_s", "magnet_id", "cumulative_rotation_deg",
    "actual_m1_deg", "actual_m2_deg", "actual_m3_deg", "actual_m4_deg",
    "Bx_mT", "By_mT", "Bz_mT",
]


def run_continuous_magnet_sweep(publish_cmd, get_actual_angles_deg, sensor,
                                label: str, on_progress, on_done, stop_flag,
                                n_turns: float = CONTINUOUS_N_TURNS,
                                speed_deg_per_s: float = CONTINUOUS_SPEED_DEG_S,
                                on_sensor=None):
    """
    Continuous rotation sweep: each magnet rotates at constant velocity for
    n_turns, while (timestamp, angle, field) are sampled as fast as the sensor
    streams.  Other magnets are held at 0°.

    Unlike the stepped sweep there is no settling wait during recording —
    the magnet just keeps spinning and every sensor reading is saved with the
    angle at that instant.  The CSV column `cumulative_rotation_deg` is the
    unwrapped total rotation so data can be folded modulo 360° in analysis.
    """
    out_dir  = _make_output_dir(label)
    csv_path = _timestamped_csv(out_dir, label, "continuous_sweep")
    target_rotation = abs(n_turns) * 360.0

    try:
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(CONTINUOUS_SWEEP_COLUMNS)
            t0 = time.monotonic()   # session-relative timestamps

            for magnet_idx in range(4):
                if stop_flag.is_set():
                    on_done(False, "Aborted by user")
                    return

                on_progress(f"── Magnet {magnet_idx + 1} / 4  ({n_turns} turns @ "
                            f"{speed_deg_per_s:.0f}°/s) ──")

                # 1. Hold static magnets at 0° and settle before spinning
                static_target = [STATIC_MAGNET_DEG] * 4
                publish_cmd(angles_deg_to_jointstate(static_target))
                _wait_settled(get_actual_angles_deg, static_target, stop_flag, on_progress)
                if stop_flag.is_set():
                    on_done(False, "Aborted by user")
                    return

                # 2. Start constant-velocity rotation
                publish_cmd(velocity_jointstate(magnet_idx, speed_deg_per_s))

                # 3. Sample loop — read sensor and angle together
                # Flush once to discard samples buffered during the settle wait,
                # then stream with plain read_one() — no flushing in the loop so
                # every sample is captured without gaps.
                sensor.read_one_fresh()  # flush + discard one partial line

                actual        = get_actual_angles_deg()
                prev_angle    = actual[magnet_idx]
                total_rot     = 0.0
                sample_count  = 0

                while abs(total_rot) < target_rotation:
                    if stop_flag.is_set():
                        break

                    result = sensor.read_one()
                    if result is None:
                        continue   # sensor glitch — keep spinning, try next read

                    ts     = time.monotonic() - t0
                    actual = get_actual_angles_deg()

                    # Accumulate rotation (handles 0°/360° wrap via circular diff)
                    delta      = _angle_diff_deg(actual[magnet_idx], prev_angle)
                    # Reject large jumps from stale joint_states (> 90° per sample)
                    if abs(delta) < 90.0:
                        total_rot += delta
                    prev_angle = actual[magnet_idx]

                    Bx, By, Bz = result
                    if on_sensor:
                        on_sensor(result)
                    writer.writerow([
                        f"{ts:.4f}", magnet_idx + 1, f"{total_rot:.3f}",
                        f"{actual[0]:.3f}", f"{actual[1]:.3f}",
                        f"{actual[2]:.3f}", f"{actual[3]:.3f}",
                        f"{Bx:.6f}", f"{By:.6f}", f"{Bz:.6f}",
                    ])
                    sample_count += 1

                    if sample_count % 20 == 0:
                        on_progress(f"  M{magnet_idx+1}  {total_rot:.0f}° / "
                                    f"{target_rotation:.0f}°  "
                                    f"({sample_count} samples)")

                # 4. Stop the rotating magnet
                publish_cmd(velocity_jointstate(magnet_idx, 0.0))

                if stop_flag.is_set():
                    on_done(False, "Aborted by user")
                    return

                on_progress(f"  M{magnet_idx+1} done — {sample_count} samples, "
                            f"{total_rot:.1f}° total")

            f.flush()

        on_done(True, f"Continuous sweep saved to:\n{csv_path}")

    except Exception as e:
        # Stop any spinning magnet before propagating
        try:
            for idx in range(4):
                publish_cmd(velocity_jointstate(idx, 0.0))
        except Exception:
            pass
        on_done(False, f"Error during continuous sweep: {e}")
