#!/usr/bin/env bash
# Reward classifier for HIL-SERL: "is the pink eraser in the tray?" from the head (tray crop) and right wrist
#   cameras at 128 x 128 (build_reward_dataset.py -> local/reward_pink_eraser_tray). LeRobot's reward_classifier:
#   frozen ResNet-10 backbone (helper2424/resnet10, downloaded once from the Hub into the HF cache; nothing is
#   uploaded: push_to_hub false), spatial embeddings and a small head trained; colour / sharpness augmentation on.
#   GPU, ~10 min, a few GB (estimate): run only when the card is free (no policy servers, no policy training).
#
#   training/hil_serl/train_reward_classifier.sh                  # train split (manifest split=train)
#   ALL=1 training/hil_serl/train_reward_classifier.sh            # every episode, once the val numbers hold
#   then: ~/anaconda3/envs/lerobot/bin/python training/hil_serl/eval_reward_classifier.py runs/reward_pink_eraser_tray
#
# Settings: REPO (dataset, reward_pink_eraser_tray; e.g. reward_pink_eraser_tray_v2), NAME (run, default REPO),
#   STEPS (5000; with EXTEND=1 the new total), extra args go to lerobot-train.
#   REPO=reward_pink_eraser_tray_v2 EXTEND=1 STEPS=9000 training/hil_serl/train_reward_classifier.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
FP="$(cd "$HERE/../../.." && pwd)"                          # final-project/ from the main checkout
[ -d "$FP/runs" ] || FP="$(cd "$HERE/../../../.." && pwd)"   # ... or from the worktree at final-project/hil-serl/
ENV=${ENV:-$HOME/anaconda3/envs/lerobot}
REPO=${REPO:-reward_pink_eraser_tray}
NAME=${NAME:-$REPO}
MANIFEST="$HERE/labels/${REPO}_manifest.csv"
[ -f "$MANIFEST" ] || { echo "no $MANIFEST: run build_reward_dataset.py first" >&2; exit 1; }
EPISODES=()
if [ "${ALL:-0}" != 1 ]; then
  LIST=$("$ENV/bin/python" -c "import csv; print('[' + ','.join(r['reward_episode'] for r in csv.DictReader(open('$MANIFEST')) if r['split'] == 'train') + ']')")
  EPISODES=(--dataset.episodes="$LIST")
  NAME="${NAME}_train"
fi
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | grep -q . && {
  echo "GPU in use (policy servers or training): stop them first, or set FORCE=1" >&2
  [ "${FORCE:-0}" = 1 ] || exit 1
}
if [ "${EXTEND:-0}" = 1 ]; then   # continue the run to STEPS total (our rule: +4K while the last-1K loss drops >= 2 %)
  CFG="$FP/runs/$NAME/checkpoints/last/pretrained_model/train_config.json"
  echo "== $NAME: resume to ${STEPS:?STEPS = new total} steps ($(date '+%H:%M'))"
  "$ENV/bin/lerobot-train" --config_path="$CFG" --resume=true --steps="$STEPS" "$@" 2>&1 | tee -a "$FP/runs/${NAME}_train.log"
  exit
fi
echo "== $NAME -> $FP/runs/$NAME ($(date '+%H:%M'))"
"$ENV/bin/lerobot-train" --config_path="$HERE/configs/reward_classifier.json" --dataset.repo_id="local/$REPO" \
    --steps="${STEPS:-5000}" \
    --output_dir="$FP/runs/$NAME" --job_name="$NAME" "${EPISODES[@]}" "$@" 2>&1 | tee "$FP/runs/${NAME}_train.log"
