#!/usr/bin/env bash
# Step 1: retrain the low-level PPO residual for the tip-camera search setup.
# Continues from PPO run 5 (3 mm magnet), now with fluid drag (viscosity around blood),
# random magnet speed cap and command lag, and success counted 30 mm into the outlet,
# which is past where the search beads sit (12-28 mm).
#
#   ./train_step1.sh                      # resumes models/ppo5_3mm_90s, writes runs/ppo6_search
#   ./train_step1.sh MODEL.zip OUT_DIR [STEPS] [ENVS]
#
# ENVS defaults to (CPU cores - 1). On Linux without a display, MUJOCO_GL=egl is set.
set -euo pipefail
cd "$(dirname "$0")"
RESUME=${1:-models/ppo5_3mm_90s/final_model.zip}
OUT=${2:-runs/ppo6_search}
STEPS=${3:-400000}
CORES=$(python -c 'import os; print(os.cpu_count() or 2)')
ENVS=${4:-$(( CORES > 2 ? CORES - 1 : 1 ))}
if [[ "$(uname)" == "Linux" && -z "${DISPLAY:-}" ]]; then export MUJOCO_GL=${MUJOCO_GL:-egl}; fi

python -m hybnetic_sim.train_ppo \
  --resume "$RESUME" --out "$OUT" --steps "$STEPS" --envs "$ENVS" \
  --set tip.magnet_radius=0.0015 --set tip.magnet_length=0.003 --set tip.dipole_moment=0.0219 \
  --set steering.field=0.005 --set steering.pull=0.00135 --set steering.pull_turn=0.0027 \
  --max-heading-offset-deg 20 --field-scale-min 0.3 --max-seconds 90 \
  --randomise-fluid --randomise-drives --success-depth-mm 30

# Evaluate against the base controller and plot learning curves (writes into $OUT).
python -m hybnetic_sim.eval_ppo --run "$OUT" --episodes 10
