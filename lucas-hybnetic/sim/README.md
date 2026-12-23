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

## Tip-camera search: "find the red one" (2026-12-18)

A planner-level task on the silicone phantom. One coloured bead sits in each outlet tube and
exactly one of them is red. The robot sees only a forward camera on the tip magnet and has
to steer to the red bead and declare it found. This is the lesion-search loop from
`figures/lesion_search_overview.png`, with a colour bead standing in for the lesion.

```bash
MUJOCO_GL=egl python -m hybnetic_sim.search_demo --policy dfs --seed 150 --video search.mp4
MUJOCO_GL=egl python -m hybnetic_sim.search_demo --policy dfs --episodes 12 --out runs/search
python -m pytest -q test/test_search_env.py
```

| File | What it adds |
|---|---|
| `fluid.py` | Viscous drag in a narrow bore: annular shear, the piston effect of a magnet that nearly fills the bore, pulsatile background flow, buoyancy. |
| `tip_camera.py` | Endoscope-style render from the tip: an LED spotlight only, tissue-coloured walls, and fog standing in for turbidity. |
| `search_env.py` | `TipCameraSearchEnv`, a Gymnasium env with Dict obs (`image` 64×64×3 uint8, `state`) and Discrete(4) actions: left/advance, right/advance, back, stop. |
| `search_demo.py` | Baselines: a camera-only exhaustive DFS, an oracle and random. Also evaluation and a video with the top view and tip view side by side. |
| `config.toml` | `[fluid]`, `[tip_camera]` and `[targets]` sections, `magnets.latency`, and preset `search`: the 3 mm magnet from PPO run 5, with fluid, camera and beads switched on. |

**How an episode runs.** The agent picks sub-goals and the existing `RouteSteering`
controller carries them out in full physics at 10 Hz.
- `--low-level-run runs/ppo5_3mm_90s` swaps in the PPO residual policy instead.
- **Decision points** sit 5 mm before each junction, where the camera looks into both
  branch mouths.
- **Inside an outlet**, "advance" moves 5 mm deeper.
- **"back"** is done by hand by default (`manual_retract`): the operator pulls the tether
  out, and the tip restarts at the decision point before the previous junction, charged
  10 s. With `manual_retract=False` it is simulated instead: the winch pulls the thread back with a force cap of 30 mN. It applies a gentle reverse
  magnetic pull and wiggles forward when the magnet catches on the junction lip.
- **Success** means stopping with the red bead between 3 mm behind and 14 mm ahead of the
  magnet.

**Domain randomisation.** Every episode redraws the following:
- **Fluid:**
  - viscosity, log-uniform over 1.3–12 mPa·s, around whole blood at about 4 mPa·s;
  - density;
  - piston fraction, from 0 to 1;
  - flow, from −1 to 2 cm/s;
  - pulsatility.
- **Contact:** wall friction ±30% and tip dipole moment ±15%.
- **Drives:** magnet speed cap of 60–220°/s and command latency of 0–120 ms.
- **Vision:**
  - wall colour and translucency;
  - LED brightness;
  - fog range of 80–200 mm (clear fluid; use 20–90 mm with reddish fog for turbid fluid);
  - bead size, depth (8–18 mm into the outlet), wall angle and colour jitter;
  - sensor noise.
- **Distractors:** each one has a 35% chance of being a hard negative (orange or magenta)
  and a 15% chance of being missing altogether.

**First results** (base controller, randomised):

| Policy | Episodes | Found red | Mean sim time when found | Notes |
|---|---|---|---|---|
| Oracle (knows the outlet) | 6 | 6 | 12 s | Tests the low level and the stop rule. |
| Random | 5 | 0 | – | Every episode ends in an early wrong "stop". |
| DFS, camera only, manual pull-back, clear fluid | 12 | 10 | 34 s | Both misses: the magnet stalls deep in `mid_right` before the bead is in range. |
| DFS, camera only, simulated winch, turbid fluid | 12 | 11 | 25 s | Left 2/2, middle 5/5, right 4/5. The miss was a stall in `mid_right` before the bead was in range. |

**What the physics says.**
- **Drag is small next to friction.** With the 3 mm magnet in the 5 mm bore at 10 mm/s and
  4 mPa·s, shear drag is about 0.004 mN and full piston drag about 0.03 mN. The magnetic
  pull is 1–3 mN. Viscosity starts to matter at the top of the range, with a near-occlusive
  magnet, or against flow.
- **The real limits are elsewhere:**
  - field authority near the outlet ends, where the magnet stalls deep in `mid_right`;
  - backing out across a junction, where the magnet catches on the crotch.

**Caveats.**
- **Roll is free.** The magnet is axially magnetised, so the camera image rolls freely about
  the tube axis. "Left in the image" is not "left branch". Policies have to work out
  direction from the scene, for example from where the lumens are, or the hardware needs a
  roll reference.
- **Camera size.** A 5.5–8 mm USB endoscope does not fit a 5 mm bore. The sim assumes a
  ~1 mm chip-on-tip camera (200×200 px, ~100° FOV), or a wider phantom.
- **Opacity.** Real whole blood is opaque within about 1 mm. The fog model assumes a saline
  flush or a clear blood-mimicking fluid.
- **Simplified beads.** Beads have no collision, and the tube walls are faceted tiles.
- **Speed.** One episode costs about 20–90 s of wall time on one core, which is too slow to
  train PPO on images directly. Two ways to train the planner: collect the decision-point
  images once and train offline, or drop a VLM in as the planner.

## Training plan for the search task (2026-12-21)

**Step 1: retrain the low-level PPO.** Train on your own machine, starting from PPO run 5.

```bash
cd lucas-hybnetic/sim
pip install -r requirements.txt          # plus torch (the CPU build is enough)
./train_step1.sh        # resumes models/ppo5_3mm_90s (PPO run 5), 400k steps into runs/ppo7_search
```

What the script does:
- **Randomises the fluid:** viscosity is log-uniform over 1.3–12 mPa·s, plus the piston fraction, flow and pulse (`--randomise-fluid`).
- **Randomises the drives:** a magnet speed cap of 60–220°/s and a command lag of 0–120 ms (`--randomise-drives`).
- **Counts success at 5 mm into the outlet** (`--success-depth-mm 5`). Run 6 used 30 mm and failed on the far-right outlet: the pull there is only 1.6–2.0 mN, so the magnet stalls 5–8 mm in. With all randomisation on, PPO run 5 reached 5 mm on the right 16/16 times. The beads now sit 8–18 mm deep, within the camera's stop window (up to 14 mm ahead) from there.
- **Evaluates at the end:** it writes `eval.json` and `learning_curves.png` into the run folder.

The observation and action spaces are unchanged, so `--resume` continues run 5's network. It
uses all CPU cores but one; pass the env count as the 4th argument to change that.

**Watch** `episodes.csv` while it trains. Target: success on the right outlet ≥ 90%. Both search misses were stalls there.

**Step 2: collect labelled tip-camera frames.** This runs alongside step 1.

```bash
for w in 0 1 2 3; do python -m hybnetic_sim.collect_frames --episodes 50 --worker $w --out data/frames & done
```

How it collects:
- Each worker runs the fully randomised search env with the camera-only DFS policy.
- 15% of decisions are random, so wrong branches and early stops show up too.
- It saves the 64×64 tip image the planner sees, and skips frames where the tip has not moved.

The labels come for free from the sim:
- the tube the tip is in, and where the red bead is;
- whether STOP would count as success here;
- the distance to the bead ahead;
- the pixels of each bead colour in view, from a segmentation render;
- the camera roll;
- the episode's fluid and lighting.

The output is `data/frames/frames_w<k>.npz`, which holds the images and the label arrays, plus a `.csv` of the labels.

## Lesion task (shape and texture, not colour)

`SearchConfig(task='lesion')` swaps the coloured beads for findings painted the same colour as the
wall, so a colour filter cannot pick them out:

- `bump`: a raised dome on the wall (1.0 to 1.6 mm radius)
- `rough`: a 3 to 5 mm patch of small nodules
- `narrowing`: a band that closes 30 to 50 % of the bore radius (visual only, it has no collision)
- `decoy`: a flat red disc painted on the wall; never the target

Each episode asks for one of bump / rough / narrowing (one-hot in `obs['state']`, `info['target']`).
The LED colour temperature is randomised 2700 to 6500 K, and `visual.murky_prob` (default 0) adds a
murky medium. Try it:

    python -m hybnetic_sim.search_demo --task lesion --policy oracle --episodes 6
    python -m hybnetic_sim.search_demo --task lesion --policy dfs   --episodes 6   # colour-filter baseline
    python -m hybnetic_sim.collect_frames --task lesion --episodes 200 --worker 0 --out data/frames_lesion

The frame collector adds `target`, `px_target`, `px_decoy`, `px_other`, `led_kelvin` and `murky`.

### Zero-shot VLM test on lesion frames

    pip install transformers accelerate pillow opencv-python-headless torchvision   # torchvision: Qwen processor needs it
    python -m hybnetic_sim.vlm_eval --frames data/frames_lesion --n 400 --out runs/vlm_zero_shot

Asks Qwen2.5-VL-7B "is there a <bump / rough patch / narrowing> in view?" under five context
conditions (none, generic, correct domain card, wrong domain card, card + 4 labelled examples) and
compares it with the colour filter. Writes `answers.csv` and `summary.json`. `--backend dummy` tests
the pipeline without a model.

Then fit the yes/no cutoff per condition from the saved scores (no GPU; episode-grouped
cross-fitting, so no frame is judged with a cutoff fitted on its own episode; 95 % CIs by
bootstrap over episodes):

    python -m hybnetic_sim.vlm_threshold --run runs/vlm_zero_shot

### LoRA fine-tune (Qwen2.5-VL-7B, one 24 GB GPU)

    pip install peft
    python -m hybnetic_sim.vlm_lora --frames data/frames_lesion data/frames_narrowing --out runs/vlm_lora

Splits by episode, holds out an LED band (4500-5000 K) and the top 10 % of wall hues for testing,
trains on balanced positives / hard negatives / easy negatives (narrowings drawn twice as often),
and compares the base model (bare question and 4 labelled examples) with the LoRA model on the same
test frames, cutoffs fitted on a validation split. `--dry-run` prints the split only.
Narrowing frames taken from inside the band (closer than 4 mm, or over 1500 target pixels) are
left out: the image shows flat wall there, not a ring.

### Baseline and new-lesion test

    python -m hybnetic_sim.cnn_baseline --frames data/frames_lesion data/frames_narrowing   # same test frames as vlm_lora
    for h in narrowing bump rough; do
      python -m hybnetic_sim.vlm_holdout --hide $h --frames data/frames_lesion data/frames_narrowing
    done

`vlm_holdout` removes one lesion type from training, then asks Qwen about it with only its name,
a correct description, a wrong description, a few labelled examples, or description plus examples,
and gives a CNN trained on the other types the same examples. Cutoffs come from known-type
validation frames only; AUROC is reported alongside.

## Colon phantom (2026-12-22)

Willow's folded, S-shaped silicone tube, rebuilt from the two mould STLs (`hybnetic_sim/colon.py`,
preset `colon`). The mould core is the negative of the channel, so its grooves are folds in the cast.

| Measured on the STLs (read as mm) | |
|---|---|
| Bore | 24 mm |
| Centreline | y = 38 sin(2 pi x / 210), 224 mm end to end, 288 mm along the curve |
| Tightest bend radius (centreline) | 29.4 mm |
| Folds | 40, each 3 mm thick and 3.95 mm tall, spanning 100 deg |
| Fold layout | three rows 120 deg apart, staggered; each row repeats every 20 mm |
| Straight clear channel past the fold tips | 16 mm |
| Ends | cut 48 deg off square; pieces chain end to end by translation (`phantom.pieces`) |

With **half 1 underneath** the gap between two rows of folds is on the floor (default). With half 1
on top, a row of folds crosses the floor every 20 mm.

    MUJOCO_GL=egl python -m hybnetic_sim.colon_demo --out colon.mp4        # 10 x 20 mm tip, 6 x 10 mm N52
    python -m hybnetic_sim.colon_demo --shell 12 20 --magnet 5 10 --cable 1.5 --head fixed
    python -m hybnetic_sim.colon_demo --pieces 2
    python -m hybnetic_sim.colon_sweep --out runs/colon_sweep.csv          # the tables below

### What fits and what can be moved

Water-filled, friction 0.2, 10 x 20 mm capsule, 6 x 10 mm N52 magnet, 1 mm cable, head carried
along by the arm, unless the row says otherwise. Three runs per design: nominal; friction +25 % and
magnet -10 %; friction -25 % and magnet +10 %. "Through" is out of 3.

| Changed | Through |
|---|---|
| Tip 8x18, 10x20, 10x30, 12x20, 12x30, 12x40, 14x24, 14x32, 16x24 mm | 3 each (16x24 takes about 3 times as long) |
| Tip 18x24 mm | 0 |
| Magnet 3x6, 4x6, 4x10, 5x10, 6x6, 6x10, 8x10 mm | 3 each |
| Magnet 3x3 mm (the sim's earlier one) in the same capsule | 1 |
| Magnet 3x3 mm bare, 0.6 mm cable | 3 |
| Cable 1.0, 1.5, 2.0 mm (effective modulus 2e8 Pa) | 3 each |
| Cable 0.7 mm | 2 |
| Cable 3.0 mm, same modulus / ten times limper | 0 / 3 |
| Friction 0.4 and 0.6, magnets 4x10, 5x10, 6x10 | 17 of 18 |
| Head fixed, magnets 4x10, 5x10, 6x10 | 9 of 9 |
| Half 1 on top; no water | 3 each |
| 10x20 or 10x25 tip, cable up to 1.5 mm, friction 0.4 | 9 of 9 |
| 10x30 tip, 2.0 mm cable, friction 0.4 | 1 |
| Two pieces, 10x20 tip, cable 1.0 / 1.5 mm | 2 / 3 |

- **Every potted tip sinks**: the 10 x 20 mm one weighs 3.65 g, 23 mN in water.
- **Pull.** Per 0.1 A m2 of magnet the four magnets give 2.5-19 mN along the tube with the head fixed
  over the piece (weakest 50-75 mm past the head centre) and about 15 mN or more if the arm keeps
  the head in the best spot. 6 x 10 mm N52 is 0.33 A m2.

### Limits of these numbers

- Rigid walls. Real folds bend, which should make passing easier.
- Friction, cable stiffness and cable weight are guesses. Bending stiffness decides whether a thick
  cable works, so measure it before choosing one.
- The controller sees the true tip position, not a camera estimate.
- The tip stalls behind a fold and then jumps: it typically averages 25-40 mm/s against a 10 mm/s target.
  The steering is hand-written (`ColonSteering`); no trained policy has been tried here.
- Three runs per design show large differences, not small ones. In five failed runs (all three with
  the 18x24 tip, one 5x10 at friction 0.6, one two-piece run) the cable slipped through the wall,
  which is a simulation fault. Those failures do not count as evidence about the design.
- MuJoCo's cable needed help: overlapping wall boxes, joint armature and form drag in the water.

## Driving by the tip camera, colon shape unknown (2026-12-22)

`hybnetic_sim/opening.py` finds the way ahead in one picture: the LED is next to the camera, so near is
bright and far is dark. No training. `hybnetic_sim/camera_nav.py` steers the magnets towards it and
recovers when a wall or fold hides it: pull back a little, look around with the nose, go further back, and
after five tries stop and ask a person.

    MUJOCO_GL=egl python -m hybnetic_sim.camera_nav --seed 110 --video runs/nav.mp4
    MUJOCO_GL=egl python -m hybnetic_sim.camera_nav --runs 20 --seed 200 --driver camera   # or map, blind
    MUJOCO_GL=egl python -m hybnetic_sim.opening --frames 600                              # the finder alone

It does not use the centreline, the walls or the length (a test blocks access to them while it drives).
It does use the simulator's tip position, tip direction and camera roll, which stand in for ultrasound
and a roll sensor.

Runs that reached the end, seeds 200-219, not used while tuning. Friction, string, magnet, fluid, drives, lighting and
lesions vary; **the colon is the same S-shaped piece every time**:

| Driver | Reached the end | Median time |
|---|---|---|
| Tip camera, clear or tinted fluid (sight 8-20 cm) | 20 of 20 | 19.2 s |
| Tip camera, cloudy fluid (sight 3-6 cm) | 18 of 20; 2 stopped and asked | 18.7 s |
| Known centreline (the loop's current driver) | 19 of 20 | 20.5 s |
| No camera: on in the direction it was moving | 4 of 20 | 43.2 s |

20 runs cannot separate the first three rows. An earlier batch (seeds 100-119) gave 18 of 20: one false
"I see daylight, this is the end" stop, a rule since removed, and one that gave up 2 mm before the end.
Finder alone, 600 random tip poses: 3.7 deg median (10.7 deg at the 90th percentile) from the direction
of the tube 25 mm ahead; 5.2 and 14.9 deg in cloudy fluid.

`CameraColonScene` can replace `ColonScene` in `inspect_loop.Inspector`. Only `explore` is by camera:
`approach` and `locate` still place lesions with the known tube; `UnknownColonScene` (below) does without it.

Limits: one colon shape here (random shapes: next section); rigid, clean walls; lesions do not block the tip; no blood on the lens, bubbles,
debris or collapsed tube. The robot cannot tell that it has reached the end. When the nose touches a wall
the renderer can look through it, which a real camera cannot.

**Fog was never drawn before this.** MuJoCo copies fog settings when a renderer is made, and `TipCamera` set
them afterwards, so the coloured or cloudy medium of `TipView` had no effect on any earlier picture.
`TipCamera(fog=True)` draws it. The default is unchanged, so earlier datasets and detectors still match.

## Colon shapes the driver has never seen, and fog (2026-12-23)

`hybnetic_sim/colon_shapes.py` makes a new colon per seed: 25-42 cm long, 22-28 mm bore, bends of 30-60 mm radius
and 30-130 deg, folds 16-26 mm apart and 2.5-4.5 mm high. These ranges are guesses, not anatomy. The tubes are flat,
because the magnet head only moves in one plane.

    MUJOCO_GL=egl python -m hybnetic_sim.colon_shapes                                      # draws a sheet of shapes
    MUJOCO_GL=egl python -m hybnetic_sim.camera_nav --runs 20 --seed 500 --unseen --fluid milky --sight 25   # or --winding

Fluids (`--fluid`): `clear`; `dark` sends no light back; `milky` and `bloody` glow in the LED light, so the way ahead
is bright instead of dark. The first finder looked only for dark and failed 12 of 12 milky runs. It now has three cues
(darker, paler, or tinted like the fluid) and uses the clearest one, without training. The table is for that finder.

Runs that reached the end, 20 shapes per column, not used while tuning (seeds 500-519, and 700-719 with `--winding`, a
harder set with only sharp bends to and fro: 28-36 mm radius, 100-180 deg each after the first). Every row of a column has
the same shapes. Magnet, string, friction and lighting vary too. No run left the tube or crashed the simulation.

| Driver, fluid, sight | Random shapes | Winding shapes |
|---|---|---|
| Tip camera, clear, 8-20 cm | 20 of 20 | 19 of 20 |
| Tip camera, dark, 25 mm | 20 of 20 | not run |
| Tip camera, milky, 40 mm | 20 of 20 | not run |
| Tip camera, milky, 25 mm | 20 of 20 | 20 of 20 |
| Tip camera, milky, 15 mm | 20 of 20 | not run |
| Tip camera, bloody, 25 mm | 16 of 20; 4 stopped and asked | 17 of 20; 2 asked, 1 stuck |
| No camera | 17 of 20 | 12 of 20 |
| Known centreline | 20 of 20 | not run |

**The first set is too easy to show what the camera adds**: pulled on in the direction it was moving, the tip follows
the walls through most of it (17 of 20). The winding set was made after seeing that. On its 20 shapes the camera in clear
fluid got through 7 where driving without it got stuck, and never the other way round (sign test p = 0.016).
Bloody fluid at 25 mm is not solved. In the four failures of the first set the fluid was often close to the wall in
colour, so the opening does not stand out. That is a likely cause, not a proven one. 20 of 20 still allows a true
failure rate of up to 14% (95%, one-sided).

Limits, on top of those above: flat shapes in guessed ranges, fog of one even colour (no clots, flow or lens smears),
tip position, direction and roll from the simulator.

`_settle` in `colon_scene.py`: in a new shape the magnet field is ramped up over 0.6 s while the string is held.
Switching it on at once threw the tip out of the entry in some shapes.

### Full loop in unknown colons, and a trained finder

`--driver camera` runs the inspection loop below without the tube: no centreline, walls, bore or length
(`camera_scene.py`). A lesion is placed by crossing the lines of sight of several pictures; the camera drives closer
and holds still by its own path. The known tube is used only to score the run and draw the video.

    MUJOCO_GL=egl python -m hybnetic_sim.inspect_loop --driver camera --shape random --medium milky --seed 848 --video
    MUJOCO_GL=egl python -m hybnetic_sim.inspect_sweep --driver camera --shape winding --medium clear --first-seed 870 --runs 10

- **Way ahead**: `opening_net.py`, a small network trained on 13,500 pictures, is now the default finder. The colour cues
  above (`camera_nav --finder cues`) got lost in 2 of 9 clear loop runs, where a wall right at the lens was overexposed.
- **Lesion finder**: `models/colon_spotter_any`, retrained on random shapes, all fluids and pictures from drives.

Final test, shapes, fluids and robots not used before (random: seeds 860-869, winding: 870-879):

| | Clear, random | Clear, winding | Milky, random | Milky, winding |
|---|---|---|---|---|
| Reached the end | 10 of 10 | 7 of 10 | 10 of 10 | 4 of 10 |
| Broke off, tip thrown out of the entry | 0 | 1 | 0 | 4 |
| Lesions reported | 18 of 20 | 17 of 21 | 18 of 18 | 7 of 20 |
| Needless questions | 17 | 24 | 9 | 10 |
| Position error, median | 6 mm | 4 mm | 4 mm | 7 mm |

The remaining runs hit the 240 s limit. Driving alone in bloody fluid (25 mm sight, 20 random shapes, seeds 920-939):
20 of 20 reached the end.

**The broken-off runs** are reported as "the cable went through the wall", but the tip had left the entry first. It got
caught at a sharp bend 4 to 6 cm in, the magnets pulled it back at full strength to try again, it came loose suddenly, and
the magnets could not turn in time to stop it. Two changes in `InspectSteering`: the hand stops a string that runs out by
itself (`GRIP`), and with a hand on the string the magnets never pull backwards; the hand does that. New winding shapes:

| Winding shapes | Clear: reached the end | Clear: lesions | Milky: reached the end | Milky: lesions |
|---|---|---|---|---|
| Before (seeds 870-879) | 7 of 10 | 17 of 21 | 4 of 10 | 7 of 20 |
| Grip only (880-889; clear: 9 runs) | 5 of 9 | 11 of 21 | 8 of 10 | 16 of 21 |
| Grip, and the hand pulls back (890-899) | 9 of 10 | 21 of 24 | 10 of 10 | 18 of 21 |

The rows have different shapes. Of the six runs of the second row that broke off, five no longer do when replayed. In the sixth, with
a very weak magnet, the tip turned round in the tube. The one new broken-off run was at a lesion 2 cm behind the entry.

**Real motor speed** (`--motors real`, on the branch of PR 12, merged for the test only): driving alone 24 of 24 random colons, clear (seeds
1400-1407 and 1420-1435), with and without the hand change. Seeds 1400-1407 were 5 of 8 with the colour cues. The
whole loop in milky fluid, random shapes, seeds 890-899: 10 of 10 reached the end, 18 of 20 lesions.

**Tracking errors** (`--track-error MM DEG`, `tracking.py`): the robot gets the position and direction of its tip 20 times a second,
50 ms late, smoothed, and wrong by this much (root mean square). Half of the variance drifts over 5 s. The size to compare with is 1.8 mm and 3.5 deg,
published for ultrasound tracking of a capsule in a pig stomach. Milky fluid; the same colons in each row:

| Error of position, direction | Driving, 12 winding shapes (seeds 940-951) | Loop, 10 random shapes (900-909): reached the end | Lesions |
|---|---|---|---|
| None (delay and smoothing only) | 12 of 12 | 9 | 19 of 23 |
| 2 mm, 4 deg | 12 of 12 | 8 | 18 of 23 |
| 4 mm, 8 deg | 12 of 12 | 9 | 19 of 23 |

No loss shows at these sizes, but ten colons can only show a large one. The runs that did not reach the end hit the 240 s limit, except
one at 4 mm that broke off. Not tested: tracking that drops out or jumps, errors together with real motor speed, larger errors.

**Main weakness**: normal folds close to the lens are taken for narrowings, which causes most needless questions.
The open far end of the simulated tube is sometimes asked about too. Tip position, direction and roll still come from the
simulator, and the motors are ideal here.

## Full inspection loop in the colon (2026-12-22)

One run does everything: drive through the folded colon in liquid, spot a possible lesion
from a distance, stop and look, move closer, hold still and look again, ask the doctor in words, carry on, and
write a report of what was found and where.

    python -m hybnetic_sim.inspect_loop --seed 3 --video                 # simulated doctor
    python -m hybnetic_sim.inspect_loop --seed 3 --doctor ask            # you type the doctor's answers
    python -m hybnetic_sim.inspect_loop --look-for "only look for polyps"
    python -m hybnetic_sim.inspect_sweep --runs 40 --out runs/inspect_sweep
    python -m pytest -q test/test_inspect.py

(`MUJOCO_GL=egl` in front on a machine without a display.) Each run folder gets `report.md`,
`report.json`, the pictures shown to the doctor, `run.mp4` with `--video`, and `flight.npz`: every
camera frame at 10 Hz with the time, tip pose, magnet angles and commands, the cue to the hand,
the phase, the detection and the instruction. That is the data a learned policy would need later.

| File | What it does |
|---|---|
| `inspect_loop.py` | The loop, the report, the log. Knows nothing about tubes: another organ needs its own scene class. |
| `colon_scene.py` | The colon as a scene: physics, steering, the hand on the string, what varies between runs. |
| `colon_lesions.py` | Bumps, rough patches, narrowings and red-stain decoys; pixel to wall position. |
| `spotter.py` | Small network that finds lesions and says where in the image they are. Makes its own training frames. |
| `qwen_check.py` | Optional: Qwen decides the second look, and screens for findings the spotter never learned (`--checker qwen`, needs a GPU). |
| `loop_timing.py` | Computing time of one control step and one look. |
| `doctor.py` | Understands the doctor's reply (yes, no, "that's a rough patch", closer, further, stop). Asks again if unclear. |

**The robot** is a soft silicone string (about 1 mm) with a tip that carries an N52 magnet and a
camera. The string cannot be pushed. The four magnets pull the tip in, and a person lets the string
slide, holds it, or pulls it back when the loop says so. The simulated hand reacts 0.2 to 0.7 s late
and at an uneven speed.

**Why the string must be held.** With the magnets alone the tip does not stay in front of a lesion.
It weighs a few grams or less, the drives need up to a second to change the pull, and in that time
it moves several centimetres. With the string held it stops.

**Losing a lesion again.** In the first 24 runs (seeds 200-223, clear pictures) 41 of 49 lesions were
reported, and in 6 of the 8 misses the robot went to the right place but its second look showed nothing.
Now, when a look is empty, the robot goes back to where it saw the lesion best, turns the nose a little
each way, and tries closer and further. If the lesion was seen often and clearly on the way (4 frames,
mean score 0.8) and still cannot be seen, the doctor gets the best picture from the way, with that said.
Doubtful places get fewer looks, and no place more than about 35 s.

**Fog** (`--medium clear | haze | fog | mix`). `fog` hides everything beyond 30-60 mm, `haze` beyond
80-200 mm, in grey, brown or red. It stands for cloudy liquid in the intestine, not for blood, which is
far more opaque. MuJoCo fog is linear with distance. In training labels, a lesion that has lost 3/4 of its contrast counts as neither there nor absent.

**Results before the slowdown** (seeds 300-319, new to both versions; the same colon, lesions and robot in each column pair)

| 20 runs each, 45 lesions | Fog, before | Fog, now | Clear, before | Clear, now |
|---|---|---|---|---|
| Lesions found and reported | 32 | 41 | 37 | 39 |
| Bumps, of 13 | 7 | 12 | 8 | 9 |
| Rough patches, of 18 | 11 | 15 | 15 | 16 |
| Narrowings, of 14 | 14 | 14 | 14 | 14 |
| Questions about nothing | 10 | 1 | 3 | 1 |
| Reported twice | 5 | 3 | 4 | 0 |
| Runs lost to a simulation fault | 2 | 1 | 1 | 0 |
| Median time per run, s | 75 | 49 | 65 | 53 |

"Before" is the first spotter without the extra looks. Counting only runs where neither version had a
simulation fault: fog 32 to 37 of 39 (17 runs), clear 37 to 37 of 43 (19 runs). So the gain in fog is
clear, and in clear fluid there is none beyond fewer needless questions and shorter runs. The two changes
were not tested separately. The extra looks settled 9 of the 41 finds in fog and 5 of the 39 in clear fluid.
What is still missed is mostly bumps and rough patches seen in only one to three frames.

    python -m hybnetic_sim.inspect_sweep --first-seed 300 --runs 20 --medium fog      # add --no-return for the old looks

**Stopping to look** (`--no-stop` to compare). Many of the lesions still missed slid past at 20-50 mm/s
within one to three frames. Now the first sighting stops the robot: the hand holds the string and the
camera looks for up to 1.2 s with the nose where it is. If the lesion shows again the robot goes closer,
otherwise it drives on. It stops at most twice at one place.

**Results** (seeds 400-419, new to all versions, 42 lesions, 20 runs each; commit 18852ec against 9d4a631)

| | Cloudy, previous | Cloudy, no stop | Cloudy, stop | Clear, previous | Clear, no stop | Clear, stop |
|---|---|---|---|---|---|---|
| Lesions found and reported | 40 | 42 | 42 | 36 | 41 | 41 |
| Reached the end | 20 | 20 | 20 | 18 | 20 | 19 |
| Questions about nothing | 0 | 1 | 4 | 2 | 2 | 3 |
| Reported twice | 0 | 1 | 1 | 2 | 4 | 4 |
| Median time per run, s | 40 | 42 | 55 | 46 | 57 | 68 |

"No stop" is the same code with only the stop switched off. **On these runs the stop itself found nothing
extra** and cost 11-12 s per run. The gain over the previous version comes from the fixes made with it: every
frame that shows the lesion counts, a lost place is also viewed with the nose straight ahead, and a dismissed
place is reopened when it is seen clearly. Three of the six lesions the previous version missed in clear fluid
were in one run that ran out of time. The only lesion missed with the stop is also in a run that ran out of time
(418), stuck at the bend near 138 mm. There it asked about one lesion five times; since then a look that ends on
a settled lesion does not lead to a new question (3 questions instead of 8 there, still stuck). That fix came
after the test, and only that run was repeated.

    python -m hybnetic_sim.inspect_sweep --first-seed 400 --runs 20 --medium fog      # add --no-stop to compare

**Computing time** (`loop_timing.py`, one 2.1 GHz Xeon core, no GPU, physics and rendering left out): a control
step takes 2.2 ms (slowest 5 % above 7.0 ms) of the 25 ms available, and a look with the spotter 6.8 ms (8.7 ms)
of the 100 ms available. Camera, tracker, network and magnet drives add their own delays.

**Varied in every run** (`World.sample`): friction 0.1-0.4, string 0.7-1.5 mm and 1-10 MPa, magnet
cylinder / ring / sphere of 3-6 mm diameter and 3-10 mm length, fluid 1.3-12 mPa s, 1000-1130 kg/m3
and piston effect 0-1, magnet strength +-15 %, drive speed 60-220 deg/s, command delay 0-0.12 s, the
hand, LED, wall colour and camera noise.

**What it still takes from the simulator**
- The tip's true position and direction, standing in for ultrasound tracking.
- The colon's shape. Steering follows the known centreline, and a lesion's position is where the
  camera ray meets the known wall. Driving in a colon of unknown shape is the next step.
- The driver is hand-written (`InspectSteering`). The trained policy ppo8 is not used: it learned the
  branching tube with another magnet.
- **Mild fog only.** Cloudy intestinal liquid, not blood; no foam. The fluid in the pictures and the fluid that slows the tip are set separately.
- Lesions are painted shapes without contact. Walls are rigid.
