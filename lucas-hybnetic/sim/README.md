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

## Language-guided tracking

An operator sentence tells the tracker what the tip looks like and, optionally,
where it is. The language model only fills a two-field cue; per-frame tracking stays
classical, so the loop rate does not depend on the model.

```bash
python -m hybnetic_sim.demo --preset green_led --command "go left" \
    --cue "the red tip" \
    --recue "1.0:no, the robot is shining with a green LED" \
    --occlude 2.0:3.0 --recue "3.6:the green light, it is near the entry" \
    --wait-for-operator --out cue_demo.mp4
```

| Step | Where | What it does |
|---|---|---|
| Sentence to cue | `language_cue.py` | Claude (`claude-opus-5-5`, structured output) fills `{colour, region}`. Colour is red, green, blue, yellow or dark (an unmarked magnet). Region is `anywhere`, a route or a tube name. Without API credentials, or with `--no-llm`, a keyword parser fills the same cue. One call per sentence, outside the loop. |
| Find | `vision.ColourCueFinder` | Divides the frame by the empty-phantom frame, which cancels the tube's tint and the backlight colour. Then keeps foreground pixels that lean toward the cue colour, inside the cue's region. About 5 ms per frame at 720×540, and only runs while searching. |
| Track | `vision.LanguageGuidedTracker` | Seeds the existing `MagnetBlobTracker` (background subtraction) at the found position. If a sleeve or string makes the blob drift more than 3 px off the coloured feature, it reports the feature instead. If there's no usable blob, it follows the colour near the last fix. |
| Recover | same | After 5 frames without a fix, it searches again with the same cue. With `--wait-for-operator` it waits for the next sentence instead. A new sentence restarts the search at any time. |

Presets `green_led` and `red_tip` put a green LED or red paint on the bare magnet.
Set up credentials with `ant auth login` (or set `ANTHROPIC_API_KEY`). The demo prints
`(llm)` or `(rules)` next to each cue so you can see which parser ran.

Sim results on the silicone phantom with the green LED, steering on, camera in the loop:

- A wrong sentence ("the red tip") finds nothing, and the magnets hold.
- The corrected sentence acquires the tip on the first frame.
- The tip is hidden for 1 s, and the tracker reports the loss after 5 frames.
- The operator's next sentence re-acquires it on the first frame.
- Tracking error against ground truth is 0.10 mm median and 0.23 mm p95.
- With the simple-Y tip, which has a 10 mm dark sleeve and a dark string, error is
  0.25 mm median. That's because the tracker follows the LED and not the centre of
  the whole blob. Where the blob merges with the string, it follows the LED colour
  near the last fix.
- Steering still stalls at junction 1 in these runs. Branch control is covered in the
  junction notes above; it doesn't come from the tracking.

Unit tests cover the parsers, colour and region selection, correction, loss and
re-acquisition (`test/test_language_cue.py`). The Claude path is tested with a stub
client only; it has not been called live from here.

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

## Status of the silicone phantom (2026-12-16)

The default config now models Willow's bench phantom. It has two Y-junctions in series,
traced from a photo, with a 5 mm bore and 8 mm outer diameter. The tip is a 4×5 mm
magnet on a string. The rigid single Y from the first version is kept as the
`simple_y` preset.

**What works**
- The magnets alone pull the magnet down the trunk to junction 1.
- The background-subtraction tracker follows the bare magnet to within about 0.5 mm.

**What does not work yet**
- Branch choice at junction 1 is not controlled. The magnet sometimes enters the
  commanded branch, sometimes the other one, and sometimes stalls at the crotch.
- Small changes flip the outcome, including a different lighting level seen by the
  tracker. A 5 mm magnet in a 5 mm bore has almost no room to turn, so the junction
  sits at the edge of what the field can do at this plate position.
- Measuring the plate position under the head is the next input needed.
- The `simple_y` preset no longer reproduces the earlier run since the controller
  changed. The first PR commit (`462e9dc`) is the reference for that demo.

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
