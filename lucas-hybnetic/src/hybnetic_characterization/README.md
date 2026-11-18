# Field control response sequences

## Plot a recording

From the workspace root (Python with NumPy, Matplotlib and PyYAML; no ROS needed):

```bash
# Open the latest recording with zoom/pan controls.
python3 src/hybnetic_characterization/plot_field_sequence.py
# Select a recording and/or save an image instead of opening a window.
python3 src/hybnetic_characterization/plot_field_sequence.py measurements/field_sequences/YOUR_RUN.csv --save /tmp/field_response.png
# Replot raw samples with the current axis mapping and calibration (requires PyYAML).
python3 src/hybnetic_characterization/plot_field_sequence.py --sensor-config src/hybnetic_characterization/config/field_sequence.yaml
```

The three panels show X/Y/Z in mT: the sent command, the field model evaluated
from measured actuator feedback, and actual probe readings as points. The script
automatically reads the matching `.sensor.csv` to retain individual probe samples;
if absent, it uses unique valid probe readings from the main CSV. Probe points
use host receipt times and the current YAML sensor calibration applied to raw
samples, without smoothing or time alignment. Use `--recorded-sensor` to show
the original recorded transform, or `--sensor-config PATH` for another YAML.
Vertical lines mark sequence segment transitions.

A second figure compares commanded and measured angles for all four magnets
and commanded/measured coil current. Measured angles are unwrapped and commands
are placed on the nearest measured revolution to avoid artificial 360-degree
differences. With `--save /tmp/field_response.png`, both figures are saved:
`/tmp/field_response.png` and `/tmp/field_response_actuators.png`.

## Run an experiment

The Arduino sketch in `tlv493d_arduino/tlv493d_arduino.ino` targets 20 Hz in
master-controlled mode. Upload it separately with the Arduino IDE; a ROS build
does not update firmware. It skips invalid frames and recovers after three
consecutive errors rather than resetting on identical field readings. Serial
lines beginning with `# recovery=` show cumulative bus/frame errors and resets;
they are visible in Serial Monitor but ignored by the Python sample parser.
Close Serial Monitor before starting the recorder. A valid-but-frozen sensor
cannot be diagnosed from repeated field values alone; the former identical-value
reset heuristic has been removed. Verify sample gaps and response to field
changes after uploading.

Field mode currently enables experimental measured-angle coil compensation via
`field.coil_feedback_compensation`. It leaves the angle solver in place, then
adds a current-only Jacobian compensator around the hybrid solver's planned current:

```
B_predicted = B_model(theta_measured, I_planned)
error = B_desired - B_predicted
delta_I = dot(J_I, error) / dot(J_I, J_I)
I_out = clip(I_planned + delta_I, -10, 10)
```

`J_I = dB/dI` is exactly the modeled XYZ coil field per ampere because the
coil model is linear in current. The compensator holds measured angles fixed;
it corrects the field-error component along the coil direction, including
residual error in the hybrid plan. The correction vanishes when the predicted
field error has no component along the coil direction. This undamped formulation
is algebraically equivalent to the earlier direct current allocation: the
planned-current dependence cancels in the final value before clipping. It does
not independently retain the hybrid current as a preferred allocation.
It retains the existing ±10 A solver bounds and preserves
the planner's original current seed, independently of the outgoing current.
This is model-based compensation, not feedback from the probe. It requires angle
feedback no older than 100 ms and a finite, nonzero coil field model;
otherwise it uses the original solver current.
The controller status reports active, limited, or fallback operation.

After restarting bringup to load the rebuilt controller, compare the same
sequence with compensation enabled and disabled:

```bash
ros2 param set /control_mode field.coil_feedback_compensation false
ros2 param set /control_mode field.coil_feedback_compensation true
```

Setting it to `false` restores the original field-mode calculation without
changing any other mode. Existing recordings and probe calibration are unchanged.
Checkpoint `ead0d60` preserves the earlier direct-allocation implementation.
Setting the switch to `false` disables compensation entirely and sends the
hybrid Jacobian's planned current directly.

`field_sequence` runs a standalone field-control experiment through the existing
`/control_mode` node. It updates `field.desired_field`; it does not publish motor
or coil commands itself. No control-panel integration is required.

The two sequences use vector targets **0 → level 1 → level 2 → 0**:

- `step`: initial zero hold, level 1 hold, level 2 hold, final zero hold.
- `ramp`: initial zero hold, three linear transitions with holds at both levels,
  final zero hold.
- `both` (default): step followed by ramp, 27 seconds total with node defaults
  (74 seconds with the supplied YAML configuration).

Levels, position, timing, repetitions, sampling rates and sensor settings live in
[config/field_sequence.yaml](config/field_sequence.yaml). Field levels use **mT**
and the fixed field-sensor position uses **mm** in the workspace/T-frame
(`rego_link`). The defaults are 5 and 10 mT along X; full XYZ vectors are supported.
Each ramp leg has its own `ramp_duration_s`. After reaching level 1 and level 2,
the ramp holds that vector for `ramp_hold_s` (default 2 seconds; 0 disables these
holds). These segments are logged as `level_1_hold` and `level_2_hold`.
The return to zero still uses `final_hold_s`.
All parameters are set at launch. Restart the experiment to change them.

Sensor calibration is applied as
`B_workspace = sensor_rotation @ (sensor_scale * (B_raw - sensor_offset_mT))`.
The three positive `sensor_scale` gains refer to the sensor's X/Y/Z axes, before
rotation; defaults are `[1.0, 1.0, 1.0]`. The offset is also in sensor axes (mT).
Use `sensor_rotation` for the orthonormal axis mapping, including signed axis
conventions that change handedness. The supplied YAML maps workspace
`[Bx, By, Bz] = [-sensor Bz, sensor Bx, sensor By]`; this is a signed mapping,
not a pure physical rotation. Raw samples remain unchanged,
and the JSON metadata records the calibration used. Changing these settings
affects new recordings only; existing workspace columns retain their original
transform. The plotting option `--sensor-config` explicitly recomputes probe
values from raw samples without modifying the CSV or applying calibration twice.

## Build and start

```bash
colcon build --packages-select hybnetic_characterization --symlink-install
source install/setup.bash
```

Start bringup in one terminal, with the panel and position controller disabled.
For simulation:

```bash
ros2 launch hybnetic_bringup bringup.launch.py hardware:=false coil:=false control_panel:=false position_control:=false
```

In another sourced terminal, run without a physical sensor:

```bash
ros2 run hybnetic_characterization field_sequence --ros-args \
  --params-file src/hybnetic_characterization/config/field_sequence.yaml \
  -p sensor_source:=none
```

For hardware, start the motor and coil drivers:

```bash
ros2 launch hybnetic_bringup bringup.launch.py hardware:=true coil:=true control_panel:=false position_control:=false
```

Place the sensor at the configured `position_mm` and run:

```bash
ros2 run hybnetic_characterization field_sequence --ros-args \
  --params-file src/hybnetic_characterization/config/field_sequence.yaml \
  -p sensor_port:=/dev/ttyACM0
```

The YAML also installs under the package's `share/hybnetic_characterization/config`
directory. To run only ramps, add `-p sequence:=ramp`. To change field vectors:

```bash
ros2 run hybnetic_characterization field_sequence --ros-args \
  -p sequence:=step -p sensor_source:=none \
  -p 'level_1_mT:=[5.0, 0.0, 0.0]' \
  -p 'level_2_mT:=[0.0, 0.0, 5.0]' \
  -p 'position_mm:=[0.0, 0.0, 50.0]'
```

The runner requires `/control_mode` to start `off`, fresh feedback for all four
magnet angles and actual coil current, and a fresh sensor reading unless
`sensor_source=none`. It checks for competing command/position publishers.
In hardware mode, `manage_coil=true` enables the coil before the test and
disables it afterward. With `manage_coil=false`, enable it externally before
running. Simulated joints plus a real coil also require external coil enable.

At completion, the program has returned the requested field to zero and held
it for `final_hold_s`. It then switches control mode to `off`, holding motor
positions, and disables a coil it enabled. **Disabling the coil does not imply
zero total field from the permanent magnets.** Ctrl+C interrupts the experiment
and performs the same controller/coil cleanup; it does not execute the remaining
field sequence. Stale actuator feedback or controller status aborts the test.
Sensor dropouts are recorded as invalid samples while the sequence continues.

## Sensor sampling and coordinates

- `serial` reuses `Sensor` and the TLV493D Arduino CSV bridge at 115200 baud.
  A worker thread reads fresh samples independently of sequence scheduling.
- `topic` reads `geometry_msgs/Vector3` from `sensor_topic`, with units selected
  by `sensor_topic_units` (`mT` or `T`). This also supports a synthetic sensor.
- `none` records missing sensor data as NaN for simulation-only testing.

The Arduino sketch now uses `delay(100)` for approximately 10 Hz; the previous
`delay(1000)` produced approximately 1 Hz despite its comment. **Upload the
updated sketch** to obtain the higher rate. If keeping the older firmware,
increase `sensor_timeout_s` to exceed one second; transient measurements will
still have the lower sampling rate.

Sensor axes must match the model frame. The default `sensor_rotation` is identity
and `sensor_offset_mT` is zero. Configure the row-major sensor-to-workspace
rotation and offset as appropriate for the fixture:

```text
B_workspace_mT = R @ (B_sensor_raw_mT - sensor_offset_mT)
```

Offsets should describe sensor calibration, rather than subtracting the
experiment's initial physical field. Both raw and transformed values are saved.

## Recorded data

The output directory defaults to `measurements/field_sequences` relative to the
working directory. Each run creates a uniquely named CSV, `.sensor.csv`, and
JSON metadata file. The main CSV records nominally at 50 Hz:

| Columns | Meaning |
|---|---|
| `elapsed_s`, `monotonic_s`, `ros_time_s`, `utc_time` | Time since field-mode activation, host monotonic time, ROS time and UTC time |
| `sequence`, `cycle`, `segment`, `segment_elapsed_s` | Program position |
| `sequence_B*_mT` | Ideal scheduled vector; ramps interpolate in elapsed time |
| `sent_B*_mT`, `accepted_B*_mT` | Latest submitted and acknowledged controller targets |
| `controller_B*_mT` | Desired field echoed by the running field controller |
| `commanded_m*_deg`, `commanded_current_A` | Commands observed on `/hybnetic/magnetic_inputs`, in solver magnet order |
| `actual_m*_deg`, `actual_current_A` | Measured actuator angles and coil current |
| `model_command_B*_mT` | Field model evaluated at commanded angles/current |
| `model_actual_B*_mT` | Field model evaluated at measured angles/current |
| `sensor_raw_B*_mT`, `sensor_workspace_B*_mT` | Sensor measurements before and after the frame/calibration transform |
| `*_age_s`, `*_valid`, `sensor_sample_index` | Source age, validity and sensor sample identity |

The actual model field is NaN when measured angles or current are stale/missing;
it never silently falls back to commanded current. Actual angles are unwrapped
degrees in the same logical order used by the field solver.

ROS parameter updates are asynchronous and limited to one pending request.
The default command rate is 20 Hz, so a ramp is sampled at that rate. Main CSV
samples use the latest received telemetry; they are not hardware-synchronized
measurements. Sensor timestamps are **host receipt times**, because the Arduino
stream has no acquisition timestamp. Repeated sensor sample indices identify
reused readings. The separate `.sensor.csv` retains every received sensor sample
and its receipt time, including samples received during preflight (negative
elapsed times relative to experiment start).

Monitor progress with:

```bash
ros2 topic echo /hybnetic/field_sequence/status
```
