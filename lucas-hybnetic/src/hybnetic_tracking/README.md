# FLIR tracking and camera pose for Tip Control

The tip mode tracks a dark elongated body and a coloured marker over the axial
ring magnet at one end. It reports the marker centre as the magnet centre and
signs the body's long axis toward that marker. The angle is fitted from the
filled black region's principal axis; red pixels do not participate in that fit. The magnet's hole axis must be
aligned with the body. This is planar X–Z tracking with a fixed Y coordinate.

## Start with a red tip

Stop other camera trackers/viewers, then run:

```bash
cd ~/hybnetic_ros2_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 run hybnetic_tracking flir_tracker --ros-args -p target_color:=tip -p threshold:=80 -p roi_w:=0 -p roi_h:=0
```

Tip mode defaults to a full-frame ROI; the older red/black modes retain their
previous ROI defaults. `target_color:=black` and `target_color:=red` still work,
but neither publishes a directed tip pose.

In the live image, green is the smoothed tracked axis and cyan is the live desired
axis from `/hybnetic/tip/desired_angle`. Both arrows start at the calibrated magnet
centre. There is no detection box. The red tip only chooses which end is forward;
an off-centre marker cannot tilt the tracked axis.
Press **B** for the mask: the body is white, the marker gray, and background
black. `BODY ONLY (red age …ms)` means the red marker is briefly missing but
the same black body is still measured. `TIP LOST / AMBIGUOUS` means no reliable
continuation was found; no new tip pose is published in this state.

Tune the threshold and body Min/Max area, then Marker H low/high, S min and V
min. Defaults use the wrapped HSV hue range 170–179 plus 0–10, saturation ≥60
and brightness ≥25 for red.
Keep the ROI around the intended workspace and exclude unrelated coloured
objects. Tip poses use exponential smoothing and short-term body association as
described below. Nearby candidates are matched to the previous body; a distant
object cannot replace an active track. After a tracking reset, acquisition
requires one unambiguous body/marker pair again.

Additional ROS parameters:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `marker_min_area`, `marker_max_area` | 5.0, 2000.0 | Marker contour area in pixels squared |
| `body_open_size` | 5 | Odd morphology kernel width; removes thin tether connections |
| `marker_gap` | 30.0 | Maximum distance beyond the body's end, in pixels, for a marker centroid |
| `marker_offset_mm` | 0.0 | Signed distance from visible marker centre to magnet centre, along the arrow |

If the tether remains joined to the body, try an odd `body_open_size` of 7 or
9; too large a value can erase a small body. If tape hides most of the black
body, expose enough black material to determine its long axis.

For blue tape, override the marker hue range:

```bash
ros2 run hybnetic_tracking flir_tracker --ros-args -p target_color:=tip -p marker_h_low:=90 -p marker_h_high:=140
```

## Calibrate before using the pose

The old camera calibration is preserved, not automatically recalibrated:
`px_per_mm=5.29`, `origin_u=504.0`, `origin_v=620.0`, `flip_x=false`,
`flip_z=true`, `y_mm=0.0`. Verify these for the current camera placement.

Image vertical motion maps to X, horizontal motion to Z, with the selected
axis flips. `origin_u/v` must represent X=Z=0 in the field model's T frame.
Use a known distance in the device plane to measure pixels per millimetre.
Confirm that moving toward physical +X/+Z increases the matching coordinate.
The displayed angle is 0° along +Z and +90° along +X.

Centre the tape on the magnet. If the visible tape centroid has a known axial
offset, set `marker_offset_mm`; this cannot correct an arbitrary asymmetric
patch or out-of-plane motion. The known 6 mm outer diameter / 2 mm thickness /
1.5 mm bore do not establish the magnet's polarity or dipole moment magnitude.

## Tip Control

Restart the control panel and `control_mode` node after rebuilding these
packages. Tip Control supports both simulation and hardware launches. Hardware
commands use the shared motor position mapping and require fresh feedback for
all four magnets on `/joint_states` and coil current on
`/hybnetic/actual_coil_current` (default `tip.feedback_timeout=0.5` seconds).
The existing coil enable and hardware stop controls still apply; Apply does not
automatically enable the coil. In simulation, no tether dynamics are simulated,
and simulated actuator commands will not move the physical tip.

1. In **Tip Control**, select **camera** as the pose source.
2. Check the live magnet centre/angle against the tracker overlay. Manual
   X/Z and angle entries are ignored in camera mode. Set the panel's Y
   position entry in millimetres; Apply sends this manual depth to the controller.
   The tracker's `y_mm` still applies to its published pose and other consumers,
   but Tip Control overrides it with the applied manual Y value.
3. Enter the signed axial dipole moment. Positive local X means the magnetic
   moment points toward the marker; negative means away. Confirm its polarity
   with **Signed dipole polarity verified**. Tape colour cannot establish this.
4. Set desired angle/torque and limits, then **Apply & Start / Update**.

On missing, invalid, or stale camera pose, or missing/stale hardware feedback,
Tip Control switches off and holds
the last actuator commands (including coil command); it does not ramp the coil
to zero. The default timeout is 1.0 s. Restoring tracking does not restart
control: press Apply & Start again. Changing source while active also stops
control pending an explicit Apply.

## Pose interface

`/hybnetic/tracker/tip_pose` is a `geometry_msgs/PoseStamped`:

- `header.frame_id = T`, position in metres, fixed Y from camera calibration. Tip Control replaces
  this Y with the panel's applied manual depth; other consumers retain tracker Y.
- Orientation is a rotation about +Y. It rotates the reference +Z axis toward
  the marked end: quaternion `(0, sin(angle/2), 0, cos(angle/2))`.
- The stamp is host ROS time immediately after frame retrieval, before image
  processing. It is not a hardware exposure timestamp. Tracker and controller
  must use the same clock. The receiver checks both message age and elapsed
  time since receipt and rejects replayed stamps.
- Missing/ambiguous bodies publish no pose; the receiver's timeout handles
  loss. Brief missing-marker intervals can use measured-body continuation,
  as described below. The controller consumes this topic directly, without sending pose as
  repeated parameter updates (which would reset its PI state).

The existing `/hybnetic/tracker/position_mm` and `/hybnetic/tracker/pose` are also
published for a valid tip detection. In tip mode their position refers to the
marker/magnet rather than the black-body centre. The legacy Pose2D position is
in full-frame pixels and theta is the directed image angle. With a nonzero
marker offset, Pose2D still marks the visible tape while `position_mm` and the
stamped pose refer to the corrected magnet centre.

Tests cover synthetic rotations, a thin attached tether, coloured marker
association, multiple-target rejection, ROI offsets, calibration flips,
controller pose consumption, stale data, and restart behavior. Detection on the
physical camera and GUI rendering still require live validation.

## Motor response and limits

Tip Control's `tip.motor_speed_max` (the panel's **Motor target slew** entry,
rad/s) limits the change from the previous commanded motor positions. It does
not repeatedly restrict the target to one tiny step beyond measured feedback;
that would keep the driver's position error small and cause very slow motion.
The inverse field solver still evaluates the field and Jacobian at measured
angles. Angle changes use the shortest rotation across 0°/360°.

Physical driver caps are separate ROS parameters on `/el6_canopen`:
`w_max_rev_s`, `a_max_rev_s2`, and `dec_max_rev_s2` (output-shaft rev/s and
rev/s²). Source defaults are 0.5 for each, with `sigmoid_ms=200`. Running values
can differ after parameter changes. These caps affect every hardware control
mode. Changing the Tip Control target slew does not modify them.

Tip Control also runs at 100 Hz with a default current slew of 5 A/s, while
inverse field control is scheduled at 500 Hz without these tip-specific slew
limits. Equal field response times are therefore not guaranteed. Lowering
physical speed/acceleration caps can reduce motion speed without reintroducing
the feedback-anchored command-ramp problem.

## Exponential pose smoothing

Tip mode uses a time-based exponential moving average (EMA) on the marker pixel
centre and directed image angle before calibration. Every valid frame uses
`alpha = 1 - exp(-dt / tau)`, so irregular capture intervals do not change the
time constant. Angle differences take the shortest path across ±180°.
All tip pose outputs (`tip_pose`, `position_mm`, and pixel `pose`) use the same
filtered estimate. The tracked arrow and angle text reflect that estimate; binary masks remain
available for tuning segmentation.
Red-only and black-only tracking modes are unchanged.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `position_smoothing_tau` | 0.08 | Position time constant in seconds; 0 disables |
| `angle_smoothing_tau` | 0.05 | Angle time constant in seconds; 0 disables |
| `smoothing_reset_gap` | 0.2 | Reset on a longer gap between valid detections |

Change settings without restarting:

```bash
ros2 param set /flir_tracker position_smoothing_tau 0.08
ros2 param set /flir_tracker angle_smoothing_tau 0.05
```

Higher time constants reduce jitter more but add response lag. A position time
constant of 0.08 s reaches about 63% of a step in 80 ms and 95% in 240 ms. For
less lag try 0.04 s. Setting both time constants to 0.0 restores raw pose output.
Changes to smoothing settings or calibration parameters reset filter history.

Camera/body gaps retain filter history but publish no held or extrapolated pose. Gaps longer
than `smoothing_reset_gap`, or a clock discontinuity, initialize directly from
the next valid detection. Message stamps remain the current frame retrieval
time; the controller's existing tracking timeout remains active. This reduces
measurement jitter; it does not repair USB capture faults or false detections.

## Brief red-marker loss and body association

The EMA reduces jitter but cannot recover missing detections. Tip mode also
associates the same black body across frames. Initially it requires a unique
black-body/red-marker pair. Thereafter it checks position continuity, box area
(within a factor of two), and axis continuity (within 45° per accepted frame).
Unrelated distant marked objects no longer invalidate an existing unique local
match. Multiple nearby matches or a marker contradicting the previous end
direction are rejected rather than guessed.

If red disappears briefly, tracking can continue from a **newly detected black
body**. The body axis comes from the current frame; its sign follows the last
red-confirmed direction. Magnet position is estimated using the last measured
marker offset in the moving body's coordinates. The overlay says `BODY ONLY`
and shows the age of the last actual marker detection. Published timestamps are from the current observed-body
frame, not a held or invented camera sample.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `marker_grace_s` | 0.15 | Maximum time to continue without red; 0 disables |
| `association_max_jump_px` | 40.0 | Maximum body-centre shift per accepted frame |
| `association_reset_gap` | 0.2 | Reset identity after this long without an accepted body |

The marker grace period is measured from the last **actual marker detection**;
continued body detections cannot extend it. Missing camera frames or missing
black bodies produce no pose at all. With defaults, prolonged marker loss can
stop Tip Control after up to approximately 0.15 s of body continuation plus
its existing 1.0 s pose timeout. Complete body/camera loss uses the existing
1.0 s timeout. Control still requires explicit Apply after a timeout stop.

For stronger smoothing while trying this association:

```bash
ros2 run hybnetic_tracking flir_tracker --ros-args -p target_color:=tip -p position_smoothing_tau:=0.12 -p angle_smoothing_tau:=0.08
```

Stronger smoothing adds lag. Body continuity bridges small marker dropouts; it
does not fix persistent segmentation errors, occlusions, or USB frame loss.


## Recording tracked and desired axes

Restart the tracker after rebuilding `hybnetic_tracking`. Use `target_color:=tip`
and run Tip Control so it publishes its live target (including joystick changes).
The live preview and recorded video show green **Tracked** and cyan **Desired**
arrows at the magnet centre, without the green detection box or ROI rectangle.
Arrow lengths are visual aids, not field magnitudes. They use the same axis flips
and calibration as the published tip pose.

Use **Start video / Stop video** in the Tip Control tab (above the axis preview),
or the Force tab's Video button. Tip Control enables axis overlays when starting
and checks the tracker response and recording state. Recording continues across
control stops or tab changes until explicitly stopped. From a sourced terminal:

```bash
ros2 param set /flir_tracker record_raw true
# Finish and finalize the MP4:
ros2 param set /flir_tracker record_raw false
```

Files are saved in `~/hybnetic_recordings/force_vid_<timestamp>.mp4`.
The legacy `record_raw` parameter remains the recording on/off switch;
`record_overlay` defaults to **true**, so the annotated colour video is saved.
For unannotated footage set `record_overlay` to false before recording.
The `/raw_image` topic remains raw, and selecting the binary preview does not
change the recording. Missing detections show **TIP LOST / AMBIGUOUS** with no
axes. Desired target input older than one second is marked unavailable/stale.
This is the latest received target at frame processing time, not hardware-clock
synchronization. The existing recorder corrects overall duration when stopped;
it does not preserve per-frame acquisition timestamps through capture gaps.

Encoding runs in a background worker with a three-frame queue. If the encoder
cannot keep up, recording frames are dropped rather than blocking camera pose
publication. Stopping recording finalizes the file in the background. FFmpeg
errors are reported in the tracker terminal and saved beside the video in a
`.log` file; encoder failure does not terminate tracking. Frames with odd image
dimensions are padded to even dimensions for H.264. This protects the camera
callback from pipe backpressure, but encoder CPU load can still affect system
performance. Frame drops are reported on completion; overall-duration correction
is not per-frame timing preservation.

# Magnet in an open colon channel

`hybnetic_tracking/open_channel.py` tracks a bare magnet from above in one open half of the silicone
colon and gives its position in the simulator's frame (`hybnetic_sim.colon`, one piece): X and Z in the
plane of the cast, Y up from its flat face, in mm. No ROS needed. It has been tried on one phone photo
and on drawn pictures, not yet on a bench video, and it is not yet connected to a camera node.

```bash
python -m hybnetic_tracking.open_channel photo.jpg --holes 'd:1355,892 e:1332,1476 f:912,1981' \
    --save-camera cam.json --out marked.png
python -m hybnetic_tracking.open_channel video.mp4 --camera cam.json --csv track.csv --out marked.mp4
```

**Holes.** Click the rim centre of at least two of the six 4 mm pin holes, better all six. Names and (X, Z) in mm
with the gutter half (smooth floor, folds up both sides; `half1_up = false`, the sim's default) channel up:
a (-6.5, -86.1), b (48.6, -79.8), c (47.9, -24.0), d (-7.3, -18.3), e (-11.8, 37.0), f (-50.2, 76.9).
Use `--half ridged` for the other half, where X changes sign. The outline of the cast does the rest of the fit,
so check the red and blue lines in the marked picture before using the numbers.

**Focal length.** Give `--focal` in pixels if you know it. Without it the fit estimates it, assuming an
uncropped picture. Camera and cast must not move after the fit; repeat it if they do.

**Height is assumed, not measured.** The magnet is taken to lie on the bore wall. If it rides up on a 4 mm
fold, X and Z shift by `lift_shift_mm`; tilt up or down is not seen at all.

**Nose.** The arrow points away from the string, using the small crimp behind the magnet. If the crimp is
hidden `directed` is false and the sign follows the previous frame.

When the magnet is not seen the tracker returns nothing; it never holds or extrapolates a position.
