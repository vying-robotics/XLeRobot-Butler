#!/usr/bin/env bash
# Evaluate a trained policy in MuJoCo twin on a task (TASK_NAME, default bucket_tray) and append its success rate to summary file
# Policy type is read from checkpoint: SmolVLA and pi0.5 get their camera renaming, GR00T runs in lerobot-groot env
#
#   ./training/eval_sim.sh act_real_v8                       # run name under $RUNS (last checkpoint)
#   ./training/eval_sim.sh <checkpoint>/pretrained_model 20  # or a checkpoint folder; 20 episodes
#
# Settings (environment variables):
#   TASK_NAME (bucket_tray), RUNS, SUMMARY (default $RUNS/sim_eval_summary.txt), SECONDS_PER_EPISODE (40),
#   SEED (1000), LEROBOT_ENV, GROOT_ENV
set -euo pipefail
TARGET=${1:?usage: eval_sim.sh <run name | pretrained_model folder> [episodes]}
EPISODES=${2:-100}
REPO=$(cd "$(dirname "$0")/.." && pwd)
source "$(dirname "$0")/_tools.sh"   # sim_package: finds xlerobot_sim
SIM=$(sim_package)
RUNS=${RUNS:-$(cd "$REPO/.." && pwd)/runs}
SUMMARY=${SUMMARY:-$RUNS/sim_eval_summary.txt}
LEROBOT_ENV=${LEROBOT_ENV:-$HOME/anaconda3/envs/lerobot}
GROOT_ENV=${GROOT_ENV:-$HOME/anaconda3/envs/lerobot-groot}
RENAME='{"observation.images.head":"observation.images.camera1","observation.images.left_wrist":"observation.images.camera2","observation.images.right_wrist":"observation.images.camera3"}'

if [ -d "$TARGET" ]; then CKPT=$(cd "$TARGET" && pwd); NAME=$(basename "$(dirname "$(dirname "$(dirname "$CKPT")")")")
else CKPT=$RUNS/$TARGET/checkpoints/last/pretrained_model; NAME=$TARGET; fi
TYPE=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['type'])" "$CKPT/config.json")
ENV=$LEROBOT_ENV; EXTRA=()
[ "$TYPE" = smolvla ] && EXTRA=(--rename-map "$RENAME")

# pi0.5 expects its pretraining camera names (same as train.sh and rollout_real.sh)
RENAME_PI05='{"observation.images.head":"observation.images.base_0_rgb","observation.images.left_wrist":"observation.images.left_wrist_0_rgb","observation.images.right_wrist":"observation.images.right_wrist_0_rgb"}'
[ "$TYPE" = pi05 ] && EXTRA=(--rename-map "$RENAME_PI05")
[ "$TYPE" = groot ] && ENV=$GROOT_ENV

echo "== $NAME ($TYPE): $EPISODES twin episodes ($(date '+%H:%M'))"
LOG=$RUNS/${NAME}_eval_$(date +%Y%m%d_%H%M%S).log   # timestamped: never overwrites an earlier evaluation
(cd "$SIM" && MUJOCO_GL=egl "$ENV/bin/python" scripts/eval_policy.py --task "${TASK_NAME:-bucket_tray}" --policy "$CKPT" \
    --episodes "$EPISODES" --seconds "${SECONDS_PER_EPISODE:-40}" --seed "${SEED:-1000}" "${EXTRA[@]}" > "$LOG" 2>&1)
echo "$NAME: twin $(grep 'success rate' "$LOG")" | tee -a "$SUMMARY"
