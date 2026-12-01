#!/usr/bin/env bash
# Train ACT, SmolVLA or GR00T N1.7 on a LeRobot dataset with this project's settings
#   ACT: batch 8, 60K steps, lr 1e-5, chunk 100
#   SmolVLA: from lerobot/smolvla_base, batch 64, 20K steps, cameras renamed to its camera1..3
#   GR00T N1.7: bf16, batch 32, 10K steps, in the lerobot-groot env
# Logs to trackio project xlerobot; checkpoints in $RUNS/<name>/checkpoints/
#
#   ./training/train.sh act local/xlerobot_bucket_tray_trimmed
#   ./training/train.sh smolvla local/xlerobot_bucket_tray_real51_sim200 smolvla_realsim
#   STEPS=5000 ./training/train.sh groot local/my_dataset groot_quick --batch_size=16   # extra args go to lerobot-train
#
# Settings (environment variables): RUNS (default: runs/ next to this repo), STEPS, LEROBOT_ENV, GROOT_ENV
set -euo pipefail
POLICY=${1:?usage: train.sh act|smolvla|groot <dataset> [name] [lerobot-train args...]}
DATASET=${2:?usage: train.sh act|smolvla|groot <dataset> [name] [lerobot-train args...]}
NAME=${3:-${POLICY}_$(basename "$DATASET")}
shift $(( $# < 3 ? $# : 3 ))
RUNS=${RUNS:-$(cd "$(dirname "$0")/../.." && pwd)/runs}
LEROBOT_ENV=${LEROBOT_ENV:-$HOME/anaconda3/envs/lerobot}
GROOT_ENV=${GROOT_ENV:-$HOME/anaconda3/envs/lerobot-groot}
# SmolVLA expects camera1..3 (no spaces: eval_sim.sh passes the same map)
RENAME='{"observation.images.head":"observation.images.camera1","observation.images.left_wrist":"observation.images.camera2","observation.images.right_wrist":"observation.images.camera3"}'

ENV=$LEROBOT_ENV
case $POLICY in
    act)     ARGS=(--policy.type=act --batch_size=8 --steps="${STEPS:-60000}" --save_freq=10000 --policy.optimizer_lr=1e-5
                   --policy.chunk_size=100 --policy.n_action_steps=100) ;;
    smolvla) ARGS=(--policy.path=lerobot/smolvla_base --batch_size=64 --steps="${STEPS:-20000}" --save_freq=5000 --rename_map="$RENAME") ;;
    groot)   ARGS=(--policy.type=groot --policy.dtype=bfloat16 --batch_size=32 --steps="${STEPS:-10000}" --save_freq=5000)
             ENV=$GROOT_ENV ;;
    *) echo "unknown policy '$POLICY' (act, smolvla, groot)" >&2; exit 1 ;;
esac

mkdir -p "$RUNS"
echo "== $NAME: $POLICY on $DATASET -> $RUNS/$NAME ($(date '+%H:%M'))"
"$ENV/bin/lerobot-train" --dataset.repo_id="$DATASET" --policy.push_to_hub=false --seed=1000 --num_workers=8 --log_freq=100 \
    --trackio.enable=true --trackio.project=xlerobot --output_dir="$RUNS/$NAME" --job_name="$NAME" \
    "${ARGS[@]}" "$@" 2>&1 | tee "$RUNS/${NAME}_train.log"
