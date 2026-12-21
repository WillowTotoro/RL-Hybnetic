#!/usr/bin/env bash
# Fine-tune the ppo7 navigation policy for murky, blood-like fluid.
# The PPO policy does not see the camera, so "murky" matters to it only through the physics:
# blood is thicker and denser than a clear phantom fluid. This shifts the fluid randomisation to
# 3-15 mPa s (blood at high to low shear) and 1040-1070 kg/m^3; everything else is as in step 1.
# Murky *visuals* (short visibility, tinted medium) are for the camera/VLM side:
# collect_frames --murky 0.5.
#
#   ./train_blood.sh                      # resumes runs/ppo7_search, writes runs/ppo8_blood
#   ./train_blood.sh MODEL.zip OUT_DIR [STEPS] [ENVS]
set -euo pipefail
cd "$(dirname "$0")"
RESUME=${1:-runs/ppo7_search/final_model.zip}
OUT=${2:-runs/ppo8_blood}
STEPS=${3:-300000}
CORES=$(python -c 'import os; print(os.cpu_count() or 2)')
ENVS=${4:-$(( CORES > 2 ? CORES - 1 : 1 ))}
if [[ "$(uname)" == "Linux" && -z "${DISPLAY:-}" ]]; then export MUJOCO_GL=${MUJOCO_GL:-egl}; fi

python -m hybnetic_sim.train_ppo \
  --resume "$RESUME" --out "$OUT" --steps "$STEPS" --envs "$ENVS" \
  --set tip.magnet_radius=0.0015 --set tip.magnet_length=0.003 --set tip.dipole_moment=0.0219 \
  --set steering.field=0.005 --set steering.pull=0.00135 --set steering.pull_turn=0.0027 \
  --max-heading-offset-deg 20 --field-scale-min 0.3 --max-seconds 90 \
  --randomise-fluid --fluid-viscosity 3 15 --fluid-density 1040 1070 \
  --randomise-drives --success-depth-mm 5

python -m hybnetic_sim.eval_ppo --run "$OUT" --episodes 10
