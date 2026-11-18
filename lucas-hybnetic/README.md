# README #

This README would normally document whatever steps are necessary to get your application up and running.

### What is this repository for? ###

Development is the current working version. Only more or less tested code should be commited to this branch.

### How do I get set up? ###

-- Bring up can connection:

-- Source ros:

-- Source project:

-- Start Simulation:
ros2 launch hybnetic_bringup bringup.launch.py hardware:=false
-- Start Hardware:
ros2 launch hybnetic_bringup bringup.launch.py hardware:=true

### Contribution guidelines ###
Please work on your own branch first and talk with Lukas before commiting to development

### Who do I talk to? ###
Lukas

### RViz simulation with an external controller (no control panel)

Build and source the workspace after changing launch files:

```bash
colcon build --packages-select hybnetic_bringup --symlink-install
source install/setup.bash
ros2 launch hybnetic_bringup bringup.launch.py hardware:=false coil:=false control_panel:=false position_control:=false
```

RViz, simulated joints, field visualization, and `/control_mode` still run.
The control mode starts `off`. No panel or built-in position controller publishes
competing commands. In another sourced terminal, publish the field evaluation
position continuously (metres in the workspace/T-frame, `rego_link`):

```bash
ros2 topic pub --rate 10 /hybnetic/field_position geometry_msgs/msg/Point "{x: 0.0, y: 0.135, z: 0.0}"
```

Replace the example position with the robot's actual position. Repeated messages
let rotating mode's position smoothing converge. In another sourced terminal,
set the axis, speed (rad/s), and magnitude (tesla), then activate:

```bash
ros2 topic pub --once /hybnetic/rotation_axis geometry_msgs/msg/Vector3 "{x: 0.0, y: 0.0, z: 1.0}"
ros2 topic pub --once /hybnetic/omega std_msgs/msg/Float64 "{data: 1.0}"
ros2 topic pub --once /hybnetic/B_mag std_msgs/msg/Float64 "{data: 0.005}"
ros2 param set /control_mode mode rotating
ros2 topic echo /hybnetic/control_status
```

An external controller can replace these topic publishers. Use a finite nonzero
axis and positive omega for initial alignment. Commands persist when a publisher
exits; there is no command timeout. Stop this simulation's rotating controller
with `ros2 param set /control_mode mode off`, and terminate bringup with Ctrl+C.
This visualizes magnet motion and the modeled field, not microrobot rolling physics.
The usual control panel remains enabled by default.

### Field control step and ramp experiments

The standalone `hybnetic_characterization field_sequence` node commands
0 → level 1 → level 2 → 0 as steps or linear ramps, and records controller
commands, actuator feedback, modelled fields, and TLV493D sensor measurements.
See [the experiment instructions](src/hybnetic_characterization/README.md)
for simulation/hardware launch commands, configuration and CSV columns.

### Manual-pose tip control in simulation

Build the new mode and panel, then launch simulation:

```bash
colcon build --packages-select field_model hybnetic_control_panel --symlink-install
source install/setup.bash
ros2 launch hybnetic_bringup bringup.launch.py hardware:=false coil:=false position_control:=false
```

Open **Tip Control**. Set the magnet centre in millimetres in the workspace/T-frame
(`rego_link`), the device angle, and the desired angle or direct torque. Press
**Apply & Start / Update**; edit entries and apply again, or press Enter, to
update the experiment. **Stop** holds the last actuator and coil commands.
Changing tabs stops tip control. This manual-pose mode is simulation-only.

Angles are in degrees in the panel: 0° points along +Z, +90° along +X;
positive torque is about +Y. The dipole is the ROS parameter
`tip.dipole_local`, in A·m². Local +X points along the tether toward the red tip.
Use `[m, 0.0, 0.0]`, with negative `m` for magnetization away from the red tip.
The default `[0.01, 0.0, 0.0]` is an example, not a calibrated magnet value.
The panel displays the dipole in mA·m² (default `[10, 0, 0]`), fields in mT,
and torque in N·mm. Positions use mm and angles use degrees. Entries and
readouts are converted automatically; ROS parameters and vector topics retain
SI units (m, rad, T, N·m, A·m²).

**Orientation** input runs a PI controller with wrapped angular error;
**torque** input bypasses PI and directly requests torque about +Y. Gains have
panel units N·mm/rad and N·mm/(rad·s), converted to SI controller gains.
Start with Ki=0. The manual device pose remains
fixed: this test shows actuator magnet motion, requested/modelled fields, and
modelled torque, without integrating tether dynamics or using camera feedback.

Torque is allocated using `B = (tau × m) / |m|² + B_parallel m_hat`, with
torque and field limits. **Holding field** (`tip.parallel_field`) defaults to
0.005 T (5 mT). It stays aligned with the device's magnetic moment even when
the requested torque is zero, so reaching the desired angle does not remove
the field. During motion it follows the manually supplied device axis; at
alignment that axis is the desired axis. Negative dipole polarity reverses
the holding field relative to the red-tip direction. The transverse field
produces the PI/direct torque, with the total field bounded by the field limit.
Set holding field to zero to test pure transverse torque allocation.
The inverse field solver is reused at 100 Hz; PI
updates at 30 Hz. Integral action is bounded and freezes when the field
residual exceeds the PI field tolerance or integration would increase
saturation. Applying parameters resets the integral. Motor step and coil slew
limits bound commands, while the inner inverse solver clips current to ±10 A.

The panel diagram projects directions and fields into X–Z. Its readouts include
all three field components, requested/allocated torque, field residual,
actuator angles, and coil current. Modelled torque uses actuator angle feedback
and commanded coil current; it is not a measured torque or a mechanical
simulation. The existing RViz field arrows also remain available.

For external experiments, `/control_mode` exposes `tip.position`, `tip.angle`,
`tip.desired_angle` (angles in radians), `tip.input_mode`, `tip.desired_torque`
(N·m), `tip.dipole_local`, and the tuning/limit parameters shown in the tab.
Select `mode=tip_control`. Diagnostics are published on
`/hybnetic/control_status`, `/hybnetic/desired_field_vector`,
`/hybnetic/tip/requested_torque`, and `/hybnetic/tip/modelled_torque`.
External callers should also publish the same position to
`/hybnetic/field_position` to position the existing RViz arrows.

### Joystick twist → tip target angular rate

The optional ROS `joy` driver publishes `/joy`. Tip Control integrates one axis
into a target angle only while Tip Control is running in **orientation** mode
and its **Joystick twist controls target rate** checkbox has been applied.
Centre holds the target; full twist changes it at 30 degrees/second by default.
The 10% deadband is rescaled continuously to full rate. Other axes and buttons
are ignored. The driver is already installed on the development machine; on a
fresh Jazzy installation install `ros-jazzy-joy`.

First verify the USB input independently (this does not start actuator control):

```bash
source /opt/ros/jazzy/setup.bash
ros2 run joy joy_enumerate_devices
ros2 run joy joy_node --ros-args -p device_id:=0 -p deadzone:=0.0 -p autorepeat_rate:=30.0
```

In another sourced terminal:

```bash
ros2 topic echo /joy
```

Twist only the handle and identify the changing element of `axes`, counting
from zero. The default is axis **2**, but verify this on your device: the driver
mapping is device-dependent. Centre should be near zero; full left/right should
approach opposite signs. If several devices are connected, use the Logitech's
ID from `joy_enumerate_devices` instead of 0.

After verification, stop this standalone driver before using bringup's driver:

```bash
source ~/hybnetic_ros2_ws/install/setup.bash
ros2 launch hybnetic_bringup bringup.launch.py hardware:=true joystick:=true
```

Keep your usual bringup options (such as `coil:=true`) as appropriate. Alternatively,
keep the standalone driver with your selected device ID and omit `joystick:=true`.
Do not run both drivers. The joystick launch option alone does not enable tip control.

Before Apply, configure the axis if necessary; reverse sign if left twist reports
negative values but should increase the desired angle:

```bash
ros2 param set /control_mode tip.joystick_axis 2
ros2 param set /control_mode tip.joystick_sign -1.0
# Optional: maximum rate 15 degrees/s, expressed in rad/s:
ros2 param set /control_mode tip.joystick_max_rate 0.2617993878
```

In Tip Control select **orientation**, set the initial desired angle and your
usual pose/calibration/limits, enable the joystick checkbox, then **Apply & Start**.
Centre the handle to arm it, then twist. Camera pose selection, polarity confirmation
and fresh hardware feedback are still required as usual. The live target appears
in the status and green preview arrow; `/hybnetic/tip/desired_angle` publishes it in
radians. The angle entry and `tip.desired_angle` parameter remain the initial/manual
setpoint: pressing Apply again resets the target to that entry.

Missing or invalid input holds the target; the watchdog expires after 0.25 s
without fresh joystick messages. Centre again after a timeout, mode activation,
or joystick-configuration change. Camera/actuator watchdogs remain independent.
Joystick loss does not turn off the tip controller or coil: it stops changing the
target. Joystick targets are bounded by the tab's minimum/maximum angles (defaults
30° and 330°, centred on the tether's 180° neutral). They pass continuously through
180° without wrapping. Holding twist at a limit cannot accumulate overshoot;
reversing moves away immediately. Use tighter bounds such as 135°–225° if needed.
The corresponding ROS parameters `tip.joystick_angle_min` and
`tip.joystick_angle_max` are in radians; limits must increase and span less than
360°. Equivalent initial angles such as −180° map to 180°; initial targets outside
the interval are clamped, including before joystick input arrives. Limits apply
only to joystick orientation mode, not manual-only or direct torque control.
These are target bounds, not a physical tether-motion or field-direction limit;
tracking errors and mechanical response still matter. Continuous joystick updates
do not reset the PI integral.
