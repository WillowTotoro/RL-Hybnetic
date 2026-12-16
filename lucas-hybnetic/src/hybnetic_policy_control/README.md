# hybnetic_policy_control

`policy_controller` closes the loop from tracker pose + target to
`control_mode` commands, with a **swappable policy**, a **watchdog**, and
**human takeover** from the control panel or a joystick. It is a drop-in
replacement for `position_controller`: the default policy reproduces its
P law exactly, so switching costs nothing until you plug in something else
(a tuned controller, an RL network, an LLM planner).

```
 tracker pose ─┐                         ┌──────────── Supervisor ─────────────┐
 target ───────┼─► Observation ─► Policy ─► validate + clamp ─► arbitration ──┼─► control_mode
 /joy, panel ──┘                         │  watchdog: pose / target / mode /    │   (rotating or
                                         │  compute time; human takeover        │    tip_control)
                                         └──────────────────────────────────────┘
```

## Tasks

| `task` | control_mode mode | Inputs | Output |
|---|---|---|---|
| `rotating` (default) | `rotating` | `/hybnetic/tracker/pose` (Pose2D px), `/hybnetic/position_target` (Pose2D px), `/hybnetic/position_enabled` (Bool) | `/hybnetic/field_position`, `/hybnetic/rotation_axis`, `/hybnetic/omega`, optionally `/hybnetic/B_mag` |
| `tip` | `tip_control` | `/hybnetic/tracker/tip_pose` (PoseStamped, frame `T`), `/hybnetic/policy/tip_target` (Float64 rad), `/hybnetic/policy/enabled` (Bool) | `tip.input_mode` + `tip.desired_angle` or `tip.desired_torque` on `/control_mode`, written only when they change |

The rotating task uses the same topics as `position_controller`, so the
panel's **Position Control** tab drives it unchanged (click a target, Start /
Pause). Run one controller or the other, never both.

For the tip task, set up and start Tip Control from the panel as usual, then
publish a target and enable the policy:

```bash
ros2 topic pub --once /hybnetic/policy/tip_target std_msgs/msg/Float64 "{data: 0.8}"
ros2 topic pub --once /hybnetic/policy/enabled std_msgs/msg/Bool "{data: true}"
```

The node never changes `control_mode`'s `mode` itself. It acts only while
`mode` matches its task.

## Running

```bash
colcon build --packages-select hybnetic_policy_control hybnetic_control_panel hybnetic_bringup --symlink-install
source install/setup.bash

# Rotating task inside the usual bringup, replacing position_controller
ros2 launch hybnetic_bringup bringup.launch.py position_control:=true controller:=policy

# Standalone (e.g. tip task); start bringup with position_control:=false
ros2 launch hybnetic_policy_control policy_controller.launch.py task:=tip
```

Watch it with `ros2 topic echo /hybnetic/policy/status`. The panel also shows
the status on a new **Policy** row under the safety buttons.

## Swapping the policy

A policy is a class with a `task` and an `act(observation)` method:

```python
# my_pkg/rl_policy.py
from hybnetic_policy_control.policy import Policy, RollAction

class OnnxRollPolicy(Policy):
    task = 'rotating'

    def __init__(self, model):
        import onnxruntime
        self.session = onnxruntime.InferenceSession(model)

    def reset(self):          # called on every (re)start: enable, hand-back, after a stop
        pass

    def act(self, obs):       # obs.position / obs.target_position in metres (x, z)
        ex = obs.target_position[0] - obs.position[0]
        ez = obs.target_position[1] - obs.position[1]
        ax, az, omega = self.session.run(None, {'obs': [[ex, ez, obs.heading]]})[0][0]
        return RollAction(axis=(ax, 0.0, az), omega=omega)   # None = stop and hold
```

```bash
ros2 launch hybnetic_bringup bringup.launch.py position_control:=true controller:=policy \
    policy:=my_pkg.rl_policy:OnnxRollPolicy policy_params:='{"model": "/path/model.onnx"}'
```

Built-in policies (`hybnetic_policy_control.policies`):

| Policy | Task | Behaviour |
|---|---|---|
| `ProportionalRollPolicy` (default) | rotating | `omega = min(k_omega·d, omega_max)`, axis ⟂ error, deadzone. Params `k_omega`, `omega_max`, `deadzone_m`. |
| `TipSetpointPolicy` (default) | tip | Passes the target to control_mode's built-in orientation PI (today's behaviour). |
| `TipPIPolicy` | tip | External PI that outputs torque (`tip.input_mode=torque`), as an example for torque-output policies. Params `kp`, `ki`, `integral_limit`, `torque_max`. |

An LLM planner fits the same way: either as a policy (keep `act()` fast, since
it runs on the control tick and the watchdog faults after
`max_overruns` × `max_compute_time`), or, better for slow models, as a
separate node that publishes waypoints to the target topic while the default
P/PI policy tracks them. Set `target_timeout` so the robot stops if the
planner goes quiet.

## Watchdog

Every action is checked (finite, right type, nonzero axis) and clamped
(`omega_max`, `B_mag_max`, `torque_max`) before it is sent.

| Condition | Result |
|---|---|
| Not enabled | `DISABLED`, nothing sent |
| control_mode not (yet) in the task's mode | `WAITING` |
| Tracker pose older than `pose_timeout` | `WAITING`, stop sent once, resumes when the pose returns |
| No target, or older than `target_timeout` (if > 0) | `WAITING`, stop sent once |
| Policy raises, returns an invalid action, or overruns `max_compute_time` `max_overruns` times in a row | `FAULT` (latched), stop sent |
| control_mode leaves the mode while the policy was driving (HALT, E-stop, tab change, tip solve failure) | `FAULT` (latched) |
| control_mode rejects a tip parameter write | `FAULT` (latched) |

A latched fault clears only on a new enable (False → True; for rotating, Pause
then Start in the Position Control tab). "Stop" means `omega = 0` for the
rotating task. For the tip task it means "hold where the tip is now" when a
torque policy was driving; an angle setpoint is simply left in place for the
built-in PI to hold.

## Human takeover

- **Panel:** the Policy row's **Take over** button publishes
  `/hybnetic/policy/override = true`; the policy stops at once and the panel
  owns the robot. **Hand back to policy** returns control (the policy is
  `reset()` first). **HALT** and **Emergency Stop** also take over, so a policy
  never resumes by itself after a stop.
- **Joystick (`/joy`, bringup `joystick:=true`):** moving a takeover axis past
  `joy_takeover_threshold` (default sticks 0/1 for rotating, axis 2 for tip)
  or pressing `joy_takeover_button` latches takeover. In the rotating task the
  stick then steers the capsule directly (direction = image direction, speed
  up to `teleop_omega_max`); releasing it stops the capsule. In the tip task,
  enable the joystick in the Tip Control tab as usual. Hand back from the
  panel or by re-enabling.

All parameters with their defaults are listed in
[`config/policy_controller.yaml`](config/policy_controller.yaml).

## Tests

ROS-free unit tests for the policies and the supervisor state machine:

```bash
colcon test --packages-select hybnetic_policy_control && colcon test-result --verbose
# or, without building:
cd src/hybnetic_policy_control && python3 -m pytest test
```
