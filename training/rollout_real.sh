#!/usr/bin/env bash
# Run a trained policy on real robot for scored trials, recording each trial as a LeRobot episode
#   Same robot settings as record_real.sh (no leader arms) and same task text,
#     so trials can be compared and replayed like demos
#   Between trials the arms go back to the pose they started in (rest)
#
# Usage:
#   ./training/rollout_real.sh <policy folder> [lerobot-rollout args]
#   ./training/rollout_real.sh /data/policies/act_real_v8                       # 20 trials into local/rollout_act_real_v8_bucket_tray
#   ./training/rollout_real.sh /data/policies/act_real_v8 --resume=true         # continue in later session
#   INFERENCE=rtc ./training/rollout_real.sh /data/policies/smolvla_real_v8     # Real-Time Chunking for slow VLAs
#   INFERENCE=remote SERVER=<workstation>.local POLICY_TYPE=pi05 ./training/rollout_real.sh pi05_real_v8   # served from workstation GPU
#                                                                               #   (training/serve_policy.sh there first)
#
#   Policy folder: checkpoint's pretrained_model folder or a folder containing it (runs/<name>/checkpoints/last/...)
#   Policy type comes from its config.json.
#
#   Remote: policy folder optional (name is enough, with POLICY_TYPE);
#     pause training on workstation during scored trials (shared GPU makes latency jitter)
#
#   SmolVLA and π0.5 get camera renaming used in training.
#
# Live camera view: Foxglove app, ws://<robot ip>:8766, layout xlerobot_ui/config/foxglove_recording_layout.json (xlerobot-ros2)
#
# Settings (environment variables):
#   TASK_NAME (bucket_tray), NAME (from the folder), REPO_ID, TRIALS (20),
#   TRIAL_S (60), RESET_S (600), INFERENCE (sync | rtc | remote), DEVICE (cuda),
#   rtc: RTC_HORIZON (10: guided overlap with previous chunk), RTC_GUIDANCE (10.0: max guidance weight),
#     RTC_QUEUE (30: request a new chunk when this many actions are left; turnaround must stay below it)
#
#   remote:
#     SERVER (requires workstation hostname or IP), PORT (7447),
#     DEPLOYMENT (xlerobot), POLICY_TYPE (when no local checkpoint),
#     RTC (0; 1: guided Real-Time Chunking on server, smooth seams for SmolVLA / pi0.5),
#     BLEND (off; e.g. 10: blend chunk seams over 10 steps, without RTC), BLEND_WEIGHT (0.5),
#     ports as in teleop_leader.sh (ROBOT_PORT1/2, CAMERAS, CAM_WIDTH/HEIGHT/FPS), MAX_STEP (15)
#
# Keys while running (in terminal):
#   - n (or right arrow) = trial over (success, failure, or stuck): arms go back to start pose;
#       during the reset: start next trial once bucket and tray are placed
#   - r (or left arrow) = discard trial and run again (e.g. layout placed wrong)
#   - q = stop: press it during a reset (q mid-trial or after last trial: followers go limp where they are)
#   Score each trial on the sheet as it ends (runs/e1/)

set -eo pipefail
source "$(dirname "$0")/_tools.sh"   # tools_script, sim_package: find xlerobot-tools, xlerobot_sim

# LeRobot opens the buses itself: robot.launch.py / run_hardware.sh / run_driver.sh stopped first
buses_free "${ROBOT_PORT1:-/dev/xlerobot_left}" "${ROBOT_PORT2:-/dev/xlerobot_right}" || exit 1

[ -n "${1:-}" ] || { sed -n 2,13p "$0" >&2; exit 1; }
ARG="$1"; POLICY="$1"; shift
[ -f "$POLICY/config.json" ] || POLICY="$POLICY/checkpoints/last/pretrained_model"
[ -f "$POLICY/config.json" ] || POLICY="$ARG/pretrained_model"

if [ -f "$POLICY/config.json" ]; then
  POLICY="$(cd "$POLICY" && pwd)"
  TYPE="$(sed -n 's/.*"type": *"\([a-z0-9_]*\)".*/\1/p' "$POLICY/config.json" | head -1)"
elif [ "${INFERENCE:-sync}" = remote ]; then
  # Served from workstation: no local checkpoint needed, name and type are enough
  POLICY="$ARG"
  TYPE="${POLICY_TYPE:?remote without a local checkpoint: set POLICY_TYPE (act, smolvla, pi05, molmoact2, groot)}"
else
  echo "no config.json under $ARG" >&2; exit 1
fi

# Run name: folder above checkpoints/ (runs/<name>/checkpoints/last/pretrained_model), else the folder itself
NAME="${NAME:-$(basename "$(echo "$POLICY" | sed 's|/checkpoints/.*||; s|/pretrained_model$||')")}"

# Task text from sim (tasks/<TASK_NAME>.py INSTRUCTION), as in record_real.sh
TASK_NAME="${TASK_NAME:-bucket_tray}"
TASK_FILE="$(sim_package)/scripts/tasks/$TASK_NAME.py" || exit 1
TASK="$(sed -n 's/^INSTRUCTION = "\(.*\)"$/\1/p' "$TASK_FILE" 2>/dev/null)"
[ -n "$TASK" ] || { echo "could not read INSTRUCTION from $TASK_FILE (TASK_NAME=$TASK_NAME)" >&2; exit 1; }

# LeRobot requires rollout dataset names to start with rollout_
REPO_ID="${REPO_ID:-local/rollout_${NAME}_$TASK_NAME}"
DATASET_ROOT="${HF_LEROBOT_HOME:-${HF_HOME:-$HOME/.cache/huggingface}/lerobot}/$REPO_ID"

policy_args=()
# SmolVLA and π0.5 were trained with cameras renamed (train.sh): camera1..3 / their pretraining names
RENAME='{"observation.images.head":"observation.images.camera1","observation.images.left_wrist":"observation.images.camera2","observation.images.right_wrist":"observation.images.camera3"}'
RENAME_PI05='{"observation.images.head":"observation.images.base_0_rgb","observation.images.left_wrist":"observation.images.left_wrist_0_rgb","observation.images.right_wrist":"observation.images.right_wrist_0_rgb"}'

[ "$TYPE" = smolvla ] && policy_args+=(--rename_map="$RENAME")
[ "$TYPE" = pi05 ] && policy_args+=(--rename_map="$RENAME_PI05")

# Local checkpoint for sync/rtc; remote loads nothing here (server holds the weights)
model_args=(--policy.path="$POLICY" --policy.device="${DEVICE:-cuda}")
case "${INFERENCE:-sync}" in
  sync)   ;;
  rtc)    policy_args+=(--inference.type=rtc --inference.rtc.execution_horizon="${RTC_HORIZON:-10}"
                        --inference.rtc.max_guidance_weight="${RTC_GUIDANCE:-10.0}" --inference.queue_threshold="${RTC_QUEUE:-30}") ;;
  remote) model_args=()
          # Must match server config written by training/serve_policy.sh
          policy_args+=(--inference.type=remote
                        --inference.endpoint="tcp/${SERVER:?INFERENCE=remote needs SERVER (workstation hostname or IP)}:${PORT:-7447}"
                        --inference.deployment="${DEPLOYMENT:-xlerobot}"
                        --inference.semantics=xlerobot-2wheels-degrees-gripper-percent-basevel-v1)
          # RTC=1: server generates each chunk as continuation of queued one (no blending needed)
          if [ "${RTC:-0}" = 1 ]; then
            policy_args+=(--inference.mode=rtc_guided --inference.chunk_merge=append)
            [ -n "${BLEND:-}" ] && echo "BLEND ignored with RTC=1"
            BLEND=
            echo "guided Real-Time Chunking on server"
          else
            policy_args+=(--inference.mode=chunk --inference.chunk_merge=aligned)
          fi
          # BLEND=<steps>: average each new chunk into queued one over its first <steps> steps
          #   (arm joints only, grippers and base take new chunk)
          # Smooths chunk seams of sampled (flow-matching) policies such as pi0.5
          if [ -n "${BLEND:-}" ]; then
            arm_joints="[$(for s in left right; do for j in shoulder_pan shoulder_lift elbow_flex wrist_flex wrist_roll; do
              printf '%s_arm_%s.pos,' "$s" "$j"; done; done | sed 's/,$//')]"
            policy_args+=(--inference.blend_steps="$BLEND" --inference.blend_weight="${BLEND_WEIGHT:-0.5}"
                          --inference.blend_components="$arm_joints")
            echo "blending chunk seams: $BLEND steps, weight ${BLEND_WEIGHT:-0.5} (arm joints)"
          fi
          echo "REMINDER: pause training on workstation during scored trials (shared GPU makes latency jitter)" ;;
  *)      echo "INFERENCE must be sync, rtc or remote" >&2; exit 1 ;;
esac

CAM_WIDTH="${CAM_WIDTH:-640}" CAM_HEIGHT="${CAM_HEIGHT:-480}" CAM_FPS="${CAM_FPS:-30}"
cam() { echo "$1: {type: opencv, index_or_path: $2, width: ${CAM_WIDTH}, height: ${CAM_HEIGHT}, fps: ${CAM_FPS}, fourcc: MJPG}"; }
default_cameras="{ $(cam head /dev/cam_head), $(cam left_wrist /dev/cam_left_wrist), $(cam right_wrist /dev/cam_right_wrist) }"
CAMERAS="${CAMERAS:-$default_cameras}"

# Workstation: LeRobot in Anaconda env `lerobot`. Jetson: LeRobot in system Python (no conda)
if [ -f ~/anaconda3/etc/profile.d/conda.sh ]; then
  source ~/anaconda3/etc/profile.d/conda.sh
  conda activate lerobot
fi

# Servo supply check (xlerobot-tools servo/check_voltage.py): refuses to start on weak supply (followers only: no leaders). SKIP_VOLTAGE_CHECK=1 skips it
if [ "${SKIP_VOLTAGE_CHECK:-0}" != 1 ]; then
  python3 "$(tools_script servo/check_voltage.py)" --no-leaders || exit 1
fi

echo "policy $NAME ($TYPE, ${INFERENCE:-sync}) -> $REPO_ID: ${TRIALS:-20} trials of ${TRIAL_S:-60} s"
lerobot-rollout \
  --strategy.type=episodic \
  "${model_args[@]}" \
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
  --dataset.repo_id="$REPO_ID" \
  --dataset.root="$DATASET_ROOT" \
  --dataset.no_stamp=true \
  --dataset.single_task="$TASK" \
  --dataset.num_episodes="${TRIALS:-20}" \
  --dataset.episode_time_s="${TRIAL_S:-60}" \
  --dataset.reset_time_s="${RESET_S:-600}" \
  --dataset.fps=30 \
  --dataset.video=true \
  --dataset.push_to_hub=false \
  --display_data=true \
  --display_mode=foxglove \
  --display_ip=0.0.0.0 \
  --display_port=8766 \
  --display_compressed_images=true \
  "${policy_args[@]}" \
  "$@"
