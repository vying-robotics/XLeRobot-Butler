#!/usr/bin/env bash
# Train ACT, SmolVLA, GR00T N1.7, π0.5 or MolmoAct2 on LeRobot dataset with this project's settings
#   ACT: batch 8, 60K steps, lr 1e-5, chunk 100
#
#   SmolVLA: from lerobot/smolvla_base, batch 64, 20K steps, cameras renamed to its camera1..3
#
#   GR00T N1.7: bf16, batch 32, 10K steps, in lerobot-groot env
#
#   π0.5: from lerobot/pi05_base, VLM frozen (action expert only:
#       full fine-tune doesn't fit 32 GB), bf16, batch 8, 8K steps, 
#       cameras renamed to its base_0_rgb / left_wrist_0_rgb / right_wrist_0_rgb (~2.5 s/step on 5090)
#
#   MolmoAct2: from allenai/MolmoAct2, LoRA on VLM, bf16, batch 4, 6K steps, chunk 30, grippers normalized,
#     prompt "bimanual so101 robotic arms" / "absolute joint pose" (~2.9 s/step on 5090; needs peft + scipy)
#
# Logs to trackio project xlerobot.
# Checkpoints in $RUNS/<name>/checkpoints/
#
#   ./training/train.sh act local/xlerobot_bucket_tray_trimmed
#   ./training/train.sh smolvla local/xlerobot_bucket_tray_real51_sim200 smolvla_realsim
#   STEPS=5000 ./training/train.sh groot local/my_dataset groot_quick --batch_size=16   # extra args go to lerobot-train
#   AUGMENT=1 ./training/train.sh smolvla local/xlerobot_tidy_trimmed smolvla_tidy_v2   # with image augmentation
#   INIT=<run>/checkpoints/020000/pretrained_model STEPS=6000 ./training/train.sh smolvla <dataset> <name>
#       # SmolVLA fine-tuned from a trained checkpoint (e.g. demos + DAgger corrections) instead of smolvla_base
#
# Settings (environment variables): RUNS (default: runs/ next to this repo), STEPS, LEROBOT_ENV, GROOT_ENV, AUGMENT=1:
#   LeRobot's image augmentation (random brightness, contrast, saturation, hue, sharpness, small shifts / rotations)
#   for any policy; AUGMENT=color: same without the shifts / rotations
set -euo pipefail
USAGE="usage: train.sh act|smolvla|groot|pi05|molmoact2 <dataset> [name] [lerobot-train args...]"
POLICY=${1:?$USAGE}
DATASET=${2:?$USAGE}
NAME=${3:-${POLICY}_$(basename "$DATASET")}
shift $(( $# < 3 ? $# : 3 ))
RUNS=${RUNS:-$(cd "$(dirname "$0")/../.." && pwd)/runs}
LEROBOT_ENV=${LEROBOT_ENV:-$HOME/anaconda3/envs/lerobot}
GROOT_ENV=${GROOT_ENV:-$HOME/anaconda3/envs/lerobot-groot}

# SmolVLA expects camera1..3 (no spaces: eval_sim.sh passes same map)
RENAME='{"observation.images.head":"observation.images.camera1","observation.images.left_wrist":"observation.images.camera2","observation.images.right_wrist":"observation.images.camera3"}'
# pi0.5 expects pretraining camera names (same three-camera layout)
RENAME_PI05='{"observation.images.head":"observation.images.base_0_rgb","observation.images.left_wrist":"observation.images.left_wrist_0_rgb","observation.images.right_wrist":"observation.images.right_wrist_0_rgb"}'

ENV=$LEROBOT_ENV
case $POLICY in
    act)     ARGS=(--policy.type=act --batch_size=8 --steps="${STEPS:-60000}" --save_freq=10000 --policy.optimizer_lr=1e-5
                   --policy.chunk_size=100 --policy.n_action_steps=100) ;;
    smolvla) ARGS=(--policy.path="${INIT:-lerobot/smolvla_base}" --batch_size=64 --steps="${STEPS:-20000}" --save_freq=5000 --rename_map="$RENAME") ;;
    groot)   ARGS=(--policy.type=groot --policy.dtype=bfloat16 --batch_size=32 --steps="${STEPS:-10000}" --save_freq=5000)
             ENV=$GROOT_ENV ;;
    pi05)    ARGS=(--policy.type=pi05 --policy.pretrained_path=lerobot/pi05_base --policy.dtype=bfloat16 --policy.gradient_checkpointing=true
                   --policy.freeze_vision_encoder=true --policy.train_expert_only=true --batch_size=8 --steps="${STEPS:-8000}" --save_freq=2000
                   --rename_map="$RENAME_PI05") ;;
    molmoact2) ARGS=(--policy.type=molmoact2 --policy.checkpoint_path=allenai/MolmoAct2 --policy.action_mode=continuous
                   --policy.train_mode_vlm=lora --policy.dtype=bfloat16 --policy.gradient_checkpointing=true
                   --policy.chunk_size=30 --policy.n_action_steps=30 --policy.normalize_gripper=true
                   --policy.setup_type="bimanual so101 robotic arms in molmoact2" --policy.control_mode="absolute joint pose"
                   --policy.image_keys='["observation.images.head","observation.images.left_wrist","observation.images.right_wrist"]'
                   --dataset.image_transforms.enable=true --batch_size=4 --steps="${STEPS:-6000}" --save_freq=2000) ;;
    *) echo "unknown policy '$POLICY' (act, smolvla, groot, pi05, molmoact2)" >&2; exit 1 ;;
esac
[ "${AUGMENT:-0}" = 1 ] && [ "$POLICY" != molmoact2 ] && ARGS+=(--dataset.image_transforms.enable=true)
# LeRobot's default transforms minus "affine" (RandomAffine: +-5 deg, +-5 % shift)
COLOR_ONLY='{"brightness":{"weight":1.0,"type":"ColorJitter","kwargs":{"brightness":[0.8,1.2]}},'\
'"contrast":{"weight":1.0,"type":"ColorJitter","kwargs":{"contrast":[0.8,1.2]}},'\
'"saturation":{"weight":1.0,"type":"ColorJitter","kwargs":{"saturation":[0.5,1.5]}},'\
'"hue":{"weight":1.0,"type":"ColorJitter","kwargs":{"hue":[-0.05,0.05]}},'\
'"sharpness":{"weight":1.0,"type":"SharpnessJitter","kwargs":{"sharpness":[0.5,1.5]}}}'
[ "${AUGMENT:-0}" = color ] && [ "$POLICY" != molmoact2 ] && \
    ARGS+=(--dataset.image_transforms.enable=true "--dataset.image_transforms.tfs=$COLOR_ONLY")

mkdir -p "$RUNS"
echo "== $NAME: $POLICY on $DATASET -> $RUNS/$NAME ($(date '+%H:%M'))"
"$ENV/bin/lerobot-train" --dataset.repo_id="$DATASET" --policy.push_to_hub=false --seed=1000 --num_workers=8 --log_freq=100 \
    --trackio.enable=true --trackio.project=xlerobot --output_dir="$RUNS/$NAME" --job_name="$NAME" \
    "${ARGS[@]}" "$@" 2>&1 | tee "$RUNS/${NAME}_train.log"
