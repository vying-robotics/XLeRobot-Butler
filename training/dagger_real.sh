#!/usr/bin/env bash
# DAgger corrections on real robot (LeRobot's dagger strategy): policy runs, take over with leader arms
#   just before it fails (e.g. gripper about to close beside a pen) and demonstrate the last centimetres
#   Each correction is saved as its own episode (frames flagged intervention=True), for retraining with demos
#   Same robot settings as rollout_real.sh, on pause leaders are driven to the followers' pose
#
# Usage:
#   TASK="Put the orange pen in the cup" ./training/dagger_real.sh <policy folder> [lerobot-rollout args]
#   TASK="Put the white eraser in the cup" EPISODES=20 ./training/dagger_real.sh /data/policies/smolvla_butler_v2
#
# Keys (in this terminal); a highlighted [DAgger] line shows the phase, keys that apply now
#   and corrections saved (dagger_rollout.py).
#   Only corrections are recorded, never the policy's own motion:
#     space = pause policy: followers hold, leaders move to followers' pose in ~2 s and hold (hands clear)
#     tab   = start a correction: leaders go limp, guide them, followers follow (recorded)
#     tab   = end correction and save it (leaders hold where they are);
#         finish it with the arms back at rest then reset the scene (next layout) and
#     space = next attempt: arms glide back to rest (3 s), then policy drives (leaders: on their rests first)
#     ESC   = stop session (saved corrections stay; running script again resumes the same dataset)
#   (LeRobot's upload key, enter by default, pushes to Hub without checking push_to_hub=false: switched off below,
#     as are background uploads: data stays local)
#
# To drop a bad correction afterwards: lerobot-edit-dataset --repo_id <REPO_ID> --root <dataset folder>
#   --operation.type=delete_episodes --operation.episode_indices='[N]'
#
# Settings (environment variables):
#   TASK (required: instruction policy was trained with), NAME (from folder), REPO_ID,
#   EPISODES (20 corrections), DEVICE (cuda), MAX_STEP (15),
#   ports as in teleop_leader.sh (ROBOT_PORT1/2, LEADER_LEFT/RIGHT, CAMERAS, CAM_WIDTH/HEIGHT/FPS)
#
# Live camera view: Foxglove app, ws://<robot ip>:8766, layout xlerobot_ui/config/foxglove_recording_layout.json (xlerobot-ros2)

set -eo pipefail
source "$(dirname "$0")/_tools.sh"   # tools_script: finds xlerobot-tools

# LeRobot opens the buses itself: robot.launch.py / run_hardware.sh / run_driver.sh stopped first
buses_free "${ROBOT_PORT1:-/dev/xlerobot_left}" "${ROBOT_PORT2:-/dev/xlerobot_right}" || exit 1

[ -n "${1:-}" ] && [ -n "${TASK:-}" ] || { sed -n 2,13p "$0" >&2; exit 1; }
ARG="$1"; POLICY="$1"; shift
[ -f "$POLICY/config.json" ] || POLICY="$POLICY/checkpoints/last/pretrained_model"
[ -f "$POLICY/config.json" ] || POLICY="$ARG/pretrained_model"
[ -f "$POLICY/config.json" ] || { echo "no config.json under $ARG" >&2; exit 1; }
POLICY="$(cd "$POLICY" && pwd)"
TYPE="$(sed -n 's/.*"type": *"\([a-z0-9_]*\)".*/\1/p' "$POLICY/config.json" | head -1)"
NAME="${NAME:-$(basename "$(echo "$POLICY" | sed 's|/checkpoints/.*||; s|/pretrained_model$||')")}"

# One correction dataset per policy and task. LeRobot requires rollout dataset names to start with rollout_
OBJECT="$(echo "$TASK" | sed 's/^Put the //; s/ in the .*$//; s/ /_/g' | tr 'A-Z' 'a-z')"
REPO_ID="${REPO_ID:-local/rollout_dagger_${NAME}_$OBJECT}"
DATASET_ROOT="${HF_LEROBOT_HOME:-${HF_HOME:-$HOME/.cache/huggingface}/lerobot}/$REPO_ID"

policy_args=()
# SmolVLA and π0.5 were trained with cameras renamed (train.sh), as in rollout_real.sh
RENAME='{"observation.images.head":"observation.images.camera1","observation.images.left_wrist":"observation.images.camera2","observation.images.right_wrist":"observation.images.camera3"}'
RENAME_PI05='{"observation.images.head":"observation.images.base_0_rgb","observation.images.left_wrist":"observation.images.left_wrist_0_rgb","observation.images.right_wrist":"observation.images.right_wrist_0_rgb"}'
[ "$TYPE" = smolvla ] && policy_args+=(--rename_map="$RENAME")
[ "$TYPE" = pi05 ] && policy_args+=(--rename_map="$RENAME_PI05")

CAM_WIDTH="${CAM_WIDTH:-640}" CAM_HEIGHT="${CAM_HEIGHT:-480}" CAM_FPS="${CAM_FPS:-30}"
cam() { echo "$1: {type: opencv, index_or_path: $2, width: ${CAM_WIDTH}, height: ${CAM_HEIGHT}, fps: ${CAM_FPS}, fourcc: MJPG}"; }
default_cameras="{ $(cam head /dev/cam_head), $(cam left_wrist /dev/cam_left_wrist), $(cam right_wrist /dev/cam_right_wrist) }"
CAMERAS="${CAMERAS:-$default_cameras}"

# Workstation: LeRobot in Anaconda env `lerobot`. Jetson: LeRobot in system Python (no conda)
if [ -f ~/anaconda3/etc/profile.d/conda.sh ]; then
  source ~/anaconda3/etc/profile.d/conda.sh
  conda activate lerobot
fi

# Servo supply check on followers and leaders (leaders are driven here). SKIP_VOLTAGE_CHECK=1 skips it
if [ "${SKIP_VOLTAGE_CHECK:-0}" != 1 ]; then
  python3 "$(tools_script servo/check_voltage.py)" || exit 1
fi

# An existing correction dataset is continued (LeRobot would refuse to create it again)
resume_args=()
[ -f "$DATASET_ROOT/meta/info.json" ] && resume_args=(--resume=true)
echo "DAgger: policy $NAME ($TYPE) on \"$TASK\" -> $REPO_ID, up to ${EPISODES:-20} corrections"${resume_args:+ (continuing the existing dataset)}
python3 "$(dirname "$0")/dagger_rollout.py" \
  --strategy.type=dagger \
  --strategy.upload_every_n_episodes=1000000 \
  --strategy.keyboard.upload=none \
  --policy.path="$POLICY" \
  --policy.device="${DEVICE:-cuda}" \
  --robot.type=xlerobot_2wheels \
  --robot.id=xlerobot \
  --robot.use_head=false \
  --robot.use_degrees=true \
  --robot.port1="${ROBOT_PORT1:-/dev/xlerobot_left}" \
  --robot.port2="${ROBOT_PORT2:-/dev/xlerobot_right}" \
  --robot.wheel_radius=0.062 \
  --robot.wheelbase=0.518 \
  --robot.max_relative_target="${MAX_STEP:-15}" \
  --robot.cameras="$CAMERAS" \
  --teleop.type=xlerobot_leader \
  --teleop.id=xlerobot_leader \
  --teleop.use_degrees=true \
  --teleop.left_arm_port="${LEADER_LEFT:-/dev/leader_left}" \
  --teleop.right_arm_port="${LEADER_RIGHT:-/dev/leader_right}" \
  --teleop.use_keyboard_base=false \
  --task="$TASK" \
  --dataset.repo_id="$REPO_ID" \
  --dataset.root="$DATASET_ROOT" \
  --dataset.no_stamp=true \
  --dataset.single_task="$TASK" \
  --dataset.num_episodes="${EPISODES:-20}" \
  --dataset.fps=30 \
  --dataset.video=true \
  --dataset.push_to_hub=false \
  --display_data=true \
  --display_mode=foxglove \
  --display_ip=0.0.0.0 \
  --display_port=8766 \
  --display_compressed_images=true \
  "${policy_args[@]}" \
  "${resume_args[@]}" \
  "$@"
