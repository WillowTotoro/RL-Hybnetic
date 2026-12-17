# HybNetic Y-tube simulator (MuJoCo)

A quick simulation of the 4-permanent-magnet HybNetic setup with the coil switched off. A
tethered tip carrying a small ring magnet is steered into the left or right branch of a
plastic Y-tube. The magnets alone both turn the tip and pull it in. There is no ROS
dependency. The simulator reuses the repository's own pieces:

| Piece | Reused from |
|---|---|
| Permanent-magnet field | `src/field_model/field_model/multipole_model.py`. The fitted multipole model with the per-magnet calibration factors, evaluated once on a grid and cached. |
| Tip detection | `src/hybnetic_tracking/hybnetic_tracking/tip_tracking.py`. Uses `detect_tip`, `calibrated_tip_pose` and `TipPoseSmoother`, run on rendered frames. |
| Tip conventions | Same as the tip controller: angle measured from +Z toward +X, image rows map to X, columns map to −Z. |

## Run

```bash
pip install -r requirements.txt
cd lucas-hybnetic/sim
MUJOCO_GL=egl python -m hybnetic_sim.demo --command "go left" --out left.mp4
python -m hybnetic_sim.demo --command "take the right branch" --pose truth
python -m pytest -q test
```

- The first run builds the field grid: about 68k points, roughly 30 s on 4 cores. The
  grid is cached in `hybnetic_sim/.cache/`.
- The `--command` text goes through a keyword parser standing in for the language
  interface: "left", "right" or "stop".
- `--pose camera` is the default. It closes the loop on the tip pose that the tracker
  finds in the rendered image.
- `--pose truth` uses the simulator's own tip state instead of the tracker.
- On a desktop with a display, leave out `MUJOCO_GL=egl`.

## What is modelled

- **Phantom.** A rigid Y-tube built from box tiles: an 8 mm bore with 2 mm walls, an
  80–90 mm trunk, and two 60 mm branches at ±30°. Tiles that would block the junction
  are cut away.
- **Tether.** A chain of capsules joined by ball joints. Joint stiffness is set to E·I/l,
  which gives a discrete elastic rod. The tip is a dark 10 mm body followed by a
  6 mm × 2 mm ring magnet wrapped in red tape, which is what the tracker expects.
- **Magnetics.** The torque on the tip is m × B and the force is (m·∇)B. Both are
  computed from the 4 magnet angles at the magnet centre on every physics step. Each
  servo turns at no more than 220°/s.
- **Insertion.** In `feeder.mode = "magnet"` nothing pushes the tether. It slides freely
  through the entry against drag and friction, and only the field gradient pulls it
  in. Setting `mode = "stage"` adds a servoed slider instead.
- **Controller.** In `controller.py`, `allocate()` picks the 4 magnet angles. It aims the
  field along a heading and asks the gradient to pull along that same heading.
  `BranchSteering` follows the trunk, then turns into the commanded branch at the
  junction. It takes a pose of (x, z, angle), so a camera pose and a ground-truth pose
  are interchangeable.

## Changing the setup

All physical numbers live in `config.toml`. The ones marked PLACEHOLDER should be
replaced with bench measurements. To try other phantoms without editing the file:

```bash
python -m hybnetic_sim.demo --preset wide_45
python -m hybnetic_sim.demo --set tube.inner_radius=0.0035 --set tube.branch_angle_deg=40
```

## First results

These runs use the default placeholders, camera-guided control and magnets only.

| Run | Result |
|---|---|
| "go left", default tube | Reaches the left branch in 11.1 s of simulated time. The tracker loses the tip in 2 of about 280 frames. |
| "go right", default tube | Reaches the right branch in 11.0 s. |
| `long_trunk`, `dry_plastic` (friction 0.3) | Reaches the branch in 18–19 s. |
| `wide_45`, `narrow_7mm`, `upright` | Stalls at the junction mouth. This is the next thing to work on. Likely causes are the tiled junction geometry, too little pull near the workspace centre, and turn timing. |

What this tells us about the real hardware:

- Gradient pull available at the tip is only about 2–5 mN.
- That is comparable to the friction under a magnet of about 0.4 g on a dry plastic floor.
- Magnet-only insertion is therefore plausible, but it is sensitive to friction and to
  the magnet's dipole moment.
- Starting the magnets from an arbitrary angle can snap the tip sideways and jam it in
  the bore. `BranchSteering.reset_sim()` first aligns the field with the trunk.

## Status of the silicone phantom (2026-12-17)

The default config models Willow's bench phantom:
- two Y-junctions in series, traced from a photo;
- a 5 mm bore and 8 mm outer diameter;
- a wet tube, with friction 0.2;
- a 4×5 mm magnet on a string.

The plate is shifted 45 mm toward +Z. That placement is a PLACEHOLDER until the robot
log gives the real one. When centred, junction 1 sits too close to the −Z magnets, and
the field can't push the magnet toward the +X branch there.

With the true pose and magnets only, all three outlets are reached. Each run counts as
reached at 5 mm into the outlet tube.

| Command | Result |
|---|---|
| "take the left branch" | Reaches the left tube in 1.4 s. Needs `--set steering.pull_turn=0.004`. With the default 0.008 it stalls at junction 1. |
| "right then left" (middle) | Takes the correct branch at both junctions in 11.5 s, then stalls about 7 mm into the outlet tube because the pull fades. |
| "right then right" | Takes the correct branch at both junctions in 11.5 s, then stalls about 5 mm into the outlet tube. |

**This is not robust yet.**
- Small changes flip outcomes: friction ±25%, the magnet moment ±5%, or the pull settings.
- The bare-magnet camera tracker gives slightly different positions, which can be enough to fail.
- A 5 mm magnet in a 5 mm bore is at the edge of what the field can do. Before
  building on this, measure the plate position, friction and the magnet moment, then
  re-check.

The rigid single Y from the first version is kept as the `simple_y` preset. Commit
`462e9dc` is the reference for that demo.

## Open items before trusting it against hardware

- `ANGLE_SIGN` / `ANGLE_OFFSET_DEG` in `multipole_model.py` are still placeholders. The
  simulator is self-consistent, but it may turn the opposite way to the real head.
- The tip magnet's polarity and dipole moment need measuring. The placeholder is N42,
  about 0.055 A·m².
- Still to measure or confirm:
  - Tube dimensions and where the tube sits relative to the head.
  - Tether stiffness and friction.
  - Gravity direction. The default assumes the phantom lies flat with the camera above it.
- Speed is about 3× slower than real time with camera rendering. RL needs a faster
  path: no rendering in the loop, a larger time step, or MJX/Warp.
