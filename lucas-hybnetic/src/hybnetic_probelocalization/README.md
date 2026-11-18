# hybnetic_probelocalization

Incremental position tracking with a magnetic measurement, known sensor orientation,
and a nearby initial position. **Milestone 1 implements an offline estimator core.**
A standalone ROS/Arduino CSV recorder is also available. Live position estimation
is not wired to ROS yet.

## Record a lab session

`record_csv` reads the supplied eight-column Arduino stream and subscribes to
actuator feedback. It does not command actuators or estimate positions. Start
your existing hardware/feedback stack separately. Close any Arduino serial
monitor or characterization reader using the same port.

```bash
source /opt/ros/jazzy/setup.bash
colcon build --packages-select hybnetic_probelocalization --symlink-install
source install/setup.bash
ros2 run hybnetic_probelocalization record_csv \
  --port /dev/ttyACM0 --output probe_session.csv \
  --initial-position 0.01 0.00 0.00 \
  --orientation-xyzw 0 0 0 1
```

Replace the example initial position (metres) and orientation with your measured
values. A fixed quaternion is appropriate only while sensor orientation stays
fixed. For changing orientation, replace `--orientation-xyzw ...` with
`--orientation-topic /hybnetic/probe/orientation`. This topic must publish
`geometry_msgs/QuaternionStamped`, with `header.frame_id=rego_link` (or the
configured `--model-frame`) and a sensor-to-model quaternion in xyzw order.
No TF transform is performed. The quaternion must refer to the Hall sensor axes,
including any mounting rotation between orientation and magnetic sensors.

The output file must not already exist, and its parent directory must exist.
Ctrl-C closes the file; each row is flushed through Python's line buffering.
Serial failures trigger reconnection attempts. No hardware is required to run
`ros2 run hybnetic_probelocalization record_csv --help`.

Default ROS inputs (all topic names are configurable via `--help`):

| Input | Type | Purpose |
|---|---|---|
| `/joint_states` | `sensor_msgs/JointState` | Measured angles, matched by magnet_1_joint through magnet_4_joint; already remapped by hardware_bridge |
| `/hybnetic/actual_coil_current` | `std_msgs/Float64` | Measured coil current, A |
| `/hybnetic/magnetic_inputs` | `hybnetic_interfaces/MagneticInputs` | Commanded current, recorded separately |
| Configured orientation topic | `geometry_msgs/QuaternionStamped` | Optional alternative to the required fixed quaternion |

One row per valid Arduino sample includes:

- Schema version, sample index, serial epoch, Arduino milliseconds, error counter
  and error-counter-change flag. Reconnects, firmware headers after data, and
  decreasing Arduino timestamps (reset or rollover) create a new epoch.
- Unmodified magnetic/acceleration axes with SI unit conversion: `bx_t` through
  `bz_t`, and `ax_m_s2` through `az_m_s2`. No bias or sensor calibration is applied.
- Host Unix, ROS and monotonic receipt timestamps in nanoseconds.
- Each measured magnet angle in radians, its ROS source stamp and receipt age.
- Measured and commanded current with separate receipt ages; selected current and
  its source. Command fallback is disabled unless `--allow-command-current` is set.
- Normalized orientation, source, frame, source stamp and receipt age (blank time
  fields for constant orientation), initial position, and sensor/model frame names.
- `inputs_ready` and `invalid_reasons`. Missing/stale rows are retained; unknown
  values are blank rather than zero. Default receipt-age limit is 0.5 s (`--max-age`).

**Timing limitation:** these are latest-received snapshots, not synchronized
acquisition-time samples. Arduino time has no assumed offset to ROS time. Receipt
ages use the host monotonic clock; source stamps are preserved but not used for
freshness gating. Queued ROS messages or serial backlog can therefore look fresh.
Several serial samples drained together can share actuator snapshots. Use static
or slowly changing actuators for initial validation; exact dynamic alignment needs
independent timestamped stream recording/interpolation later. `inputs_ready=1`
means the required inputs passed receipt-age/frame checks, not that the measurement
is calibrated, synchronized, or suitable for localization. Check sensor errors too.

The initial position repeats in each row for a self-contained recording; it is not
ground truth for later samples. A reset epoch does not supply a new initial position:
offline estimation must decide whether to retain its previous estimate or reseed.
Malformed/nonfinite Arduino rows are skipped and counted in console status output.

## Implementation stages

1. **Implemented:** package, quaternion transform, full numerical spatial Jacobian,
   bounded damped least-squares update, rejection diagnostics, synthetic tests.
2. **Recorder implemented:** parse the supplied eight-column CSV at 115200 baud
   and write field/acceleration with ROS input snapshots. A future topic bridge can
   publish stamped magnetic field and acceleration, handle headers/reconnection,
   detect clock resets and error-counter changes. Convert mT to T and g to m/s².
3. ROS tracker: receive magnetic field, known orientation and initial position;
   capture measured actuator state; publish position and diagnostics. Reject stale
   inputs and define timestamp alignment before enabling live tracking.
4. Validate fixed-position measurements, then slow known trajectories; tune gates
   and damping from measured noise/model error. Add RViz and recording.
5. Add a separate orientation provider/fusion stage when additional sensing is ready.

## Coordinate and input contract

- Positions: metres in the field model's T-frame (`rego_link` in existing code).
- Magnetic field: Tesla. Arduino `Bx_mT,By_mT,Bz_mT` values need multiplication by 1e-3.
- Quaternion: ROS order **(x, y, z, w)**, actively rotating sensor vectors into the
  model frame: `B_model = R_model_from_sensor @ B_sensor`. Identity means aligned
  axes. The MATLAB `O` that maps model vectors into sensor axes is the inverse
  rotation; do not pass that rotation unchanged.
- The tracked point is the Hall sensor location. A distinct physical tip requires
  a known rigid offset applied using the supplied orientation.
- Magnet angles: radians, ordered magnet_1_joint through magnet_4_joint.
- Coil current: amperes. `hybnetic_predictor` snapshots angles/current for one update.
- Measurements should be calibrated into physical sensor axes before estimation.
  Sensor bias, ambient field, orientation error and model error otherwise appear
  as position error; this core does not estimate them.

The live predictor calls `field_model.field_models.calculate_total_field`.
This package reuses that function directly, without moving `/hybnetic/field_position`
or relying on the field topic evaluated at another point. The existing
`calculate_field_jacobian` differentiates **actuator inputs**, not position.
Here all nine spatial derivatives are computed, rather than reconstructing a
matrix from the existing five-component gradient message.

## Local update

For each new measurement, rotate the field and evaluate the residual at the
previous estimate. Compute the spatial Jacobian with finite differences (default
0.1 mm; clipped to the box at its boundary). With `J = U diag(s) V.T`, use

```text
dx = V diag(s / (s² + damping²)) U.T (B_measured - B_predicted)
```

Clamp the total Euclidean displacement to 2.5 mm by default, project into the
workspace box, then backtrack until the residual decreases. There is one local
correction per sample; repeated updates warm-start from the last accepted point.
The limit is per sample, not a velocity limit. A future ROS wrapper should also
limit displacement using elapsed measurement time and expected probe speed.

Hold position on `large_residual`, `poor_conditioning` or `no_improvement`.
`updated` and `converged` are accepted results. Singular values are in T/m;
both an absolute minimum singular value and a condition-number gate are needed
(a tiny isotropic gradient can have condition number 1). A low residual alone
does not establish observability or correct localization. Invalid/nonfinite
inputs or model outputs raise `ValueError` without committing a new position.
Other predictor exceptions propagate; a future ROS wrapper must report failures.

All thresholds are initial tuning values, not hardware-validated settings. The
default ±250 mm box follows the previous prototype; it is **not** the Ø520 mm
cylinder, nor a verified model-validity region. Configure bounds for the experiment.
The model's absolute magnet angle convention is still marked unvalidated in
`multipole_model.py`; synthetic recovery cannot establish hardware accuracy.

## Minimal example

```python
import numpy as np
from hybnetic_probelocalization.estimator import PositionTracker, hybnetic_predictor

tracker = PositionTracker(initial_position_m=[0.0, 0.0, 0.0])
predict = hybnetic_predictor(magnet_angles_rad=[0.2, 1.1, -0.7, 2.0], coil_current_a=0.4)
measurement_t = predict(np.array([0.001, 0.0, 0.0]))  # synthetic aligned sensor
result = tracker.update(measurement_t, [0.0, 0.0, 0.0, 1.0], predict)
print(result.status, result.position_m, result.residual_after_t)
```

Run offline tests from the workspace root:

```bash
PYTHONPATH=src/hybnetic_probelocalization:src/field_model python3 -m pytest -q src/hybnetic_probelocalization/test
```

Build with ROS 2 sourced:

```bash
colcon build --packages-select hybnetic_probelocalization --symlink-install
source install/setup.bash
```

The supplied Arduino firmware targets 50 Hz and emits
`t_ms,Bx_mT,By_mT,Bz_mT,Ax_g,Ay_g,Az_g,errors`. It provides no quaternion;
orientation remains a separate input. Preserve acceleration for a future orientation
provider instead of coupling that sensing choice to position estimation.

## Live data monitor (start here for live integration)

Start the existing hardware feedback stack, then run:

```bash
source /opt/ros/jazzy/setup.bash
colcon build --packages-select hybnetic_probelocalization --symlink-install
source install/setup.bash
ros2 run hybnetic_probelocalization live_monitor --port /dev/ttyACM0
```

Only one program should read the Arduino serial port: stop `record_csv`, the
Arduino serial monitor, or characterization reader first. This monitor does not
require a position or quaternion and does not estimate a pose. It reads magnetic
field/acceleration from the supplied eight-column firmware, `/joint_states`
(measured magnet_1_joint through magnet_4_joint) and
`/hybnetic/actual_coil_current` (shared actuator feedback).

Simulation and hardware share `/hybnetic/actual_coil_current` (`std_msgs/Float64`),
just as both share `/joint_states`. The simulation launch starts `sim_coil`, which
holds the last finite command from `/hybnetic/magnetic_inputs` and publishes its
ideal current at 20 Hz, starting at 0 A. No monitor mode or command fallback is
needed. Simulation feedback continues even when commands are infrequent.
The Arduino field remains a physical measurement, independent of simulated actuators.

After rebuilding `hybnetic_bringup`, restart the simulation launch to start this
publisher. The monitor itself does not create simulated actuator feedback.

The terminal prints at 5 Hz while acquisition continues at the incoming rates:
field in mT, acceleration in m/s², continuous magnet angles in radians, and current
in amperes. Each actuator value shows its matching mode and distances before/after
the estimated probe timestamp. `MATCHED (approx)` indicates all five values are
within the configured matching tolerance, not validated acquisition synchronization.
Missing inputs, stale probe data, malformed lines, queue overflow, sensor error
counts and clock epochs are displayed. Ctrl-C closes the serial port.

Receipt diagnostics remain visible while the probe is stale: publisher counts
(refreshed once per second), per-magnet/current receipt counts and latest receipt
ages. `never received` differs from a valid value that cannot match the selected
probe timestamp. Nonfinite feedback is identified and clears that value's history.
Discovery can take time at startup; a publisher count alone does not establish
that messages are arriving or contain fresh hardware readings.

For missing current, inspect `ros2 topic info /hybnetic/actual_coil_current --verbose`.
Zero publishers means there is no discovered current feedback source; increasing
the matching tolerance cannot fix that. The current driver only reads/publishes
current while enabled, so even an existing publisher may be silent. The monitor
does not enable the coil or substitute commands or zero for missing feedback.
Check `ros2 topic info /joint_states --verbose` as well: the documented hardware
path is `hardware_bridge`; simulation uses `joint_state_broadcaster`.

Timing implementation:

- Map Arduino milliseconds to host monotonic time using the minimum observed
  arrival-time offset within each serial epoch. This preserves device sample
  spacing during later USB bursts. Rows in one read share its completion time,
  excluding per-row parsing time from transport delay.
  The first samples have an uncalibrated offset;
  startup backlog can bias it until a lower-latency sample arrives. Already queued
  timestamps are not revised when the offset improves.
- Buffer actuator feedback by host receipt time and wait `--holdback-ms 100`
  after each probe receipt. Interpolate between surrounding feedback samples when
  both are within `--max-gap-ms 100`; otherwise use a nearby sample explicitly
  marked `nearest`. Never extrapolate beyond that tolerance.
- Interpolate joint positions as continuous encoder angles, matching the hardware
  driver. Wrapped angles from another publisher must be unwrapped upstream.
- Firmware headers, decreasing device time (including rollover), or reconnects
  start a fresh clock epoch and clear pending probe samples. Serial inactivity
  triggers reconnection. A single malformed line is skipped.
  Epoch changes report headers or decreasing device time; a header also clears
  the previous epoch's last-valid-sample age.
- `--probe-latency-ms` optionally subtracts a **measured** minimum probe delay
  relative to feedback receipt timing. Leave at zero unless calibrated. The shown
  excess serial delay includes this configured correction.

Current feedback is an unstamped Float64, and hardware_bridge timestamps joint
messages at republishing time. The latest joint source stamp is printed only for
inspection. Sensor conversion times (Hall and acceleration are read sequentially),
CAN latency, USB latency, and oscillator drift are not corrected. The clock mapping
assumes the Arduino clock rate is sufficiently close to the host rate for a short
session. For long sessions or fast actuation, upgrade source timestamps/clock
synchronization before interpreting matching as physical simultaneity. Publishing
old cached hardware feedback repeatedly cannot be detected by receipt-age checks.

Use `--print-hz`, `--holdback-ms`, `--max-gap-ms`, `--joint-topic` and
`--current-topic` to tune display/alignment. The bounded history/matching classes
are independent of ROS so they can be reused by the later estimator node.

With the default 100 ms holdback, roughly 100–120 ms estimated sample age is
expected for a steady 50 Hz stream; it is not by itself evidence of USB delay.
A device-time decrease after a startup pause is consistent with a board reset,
but epoch numbers also count headers and reconnects, not just physical resets.
