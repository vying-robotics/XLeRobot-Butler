#!/usr/bin/env bash
# Record real two-handed hold-and-place demos with the leader arms, as a LeRobot dataset
#   Same robot settings as teleop_leader.sh,
#     and same features, units (degrees),
#     and task text as sim dataset (xlerobot_sim's scripts/tasks/<TASK_NAME>.py INSTRUCTION),
#     so real and sim demos train together.
#   Orange bucket (center 9 cm from table edge, on the robot's centerline)
#     and blue tray (centered, tray edge 18 cm from table edge)
#   Arms starting from rest pose
#
# Usage:
#   ./training/record_real.sh                             # keyed episodes into local/xlerobot_bucket_tray
#   TASK_NAME=<task> ./training/record_real.sh            # another task (tasks/<task>.py): into local/xlerobot_<task>
#   ./training/record_real.sh --resume=true               # add to same dataset in a later session
#   TASK="Put the white eraser in the cup" REPO_ID=local/xlerobot_tidy_zones ./training/record_real.sh
#                                                         # real-only task (no sim task file); another task into the
#                                                         #   same dataset: its own session with --resume=true
#   ./training/record_real.sh --display_data=false        # without the live camera view
#
# Live camera view, on by default: 
#   Foxglove app, ws://<robot ip>:8766 (only while recording runs, needs foxglove-sdk 0.25)
#     layout: xlerobot_ui/config/foxglove_recording_layout.json in xlerobot-ros2 (3 cameras)
#   Rerun,
#     --display_mode=rerun --display_ip=<viewer ip> for Rerun instead
#
#   Images sent as JPEG (--display_compressed_images): raw is ~80 MB/s, too much for Wi-Fi
#
# Settings (environment variables): TASK_NAME (bucket_tray), REPO_ID, EPISODES (50), EPISODE_S (300), RESET_S (600);
#   Timers only as limits: episodes and resets are ended by key (below)
#   Ports and cameras as in teleop_leader.sh (ROBOT_PORT1/2, LEADER_LEFT/RIGHT, CAMERAS=none, CAM_WIDTH/HEIGHT/FPS), MAX_STEP (15)
#
# Keys while recording:
#   - n (or right arrow) = episode done: back at rest, held still ~2 s, then n
#   - n during reset = start next episode (previous episode is saved first: wait for "Recording episode")
#   - r (or left arrow) = re-record last episode
#   - q = stop: press it during a reset, arms at rest
#     (no reset after last episode or a q mid-episode: followers go limp where they are)
#
#   Base keyboard is off (docked, its n/m speed keys clash with n above):
#     --teleop.use_keyboard_base=true to drive with i/k/u/o
set -euo pipefail
source "$(dirname "$0")/_tools.sh"   # tools_script, sim_package: find xlerobot-tools, xlerobot_sim

# LeRobot opens the buses itself: robot.launch.py / run_hardware.sh / run_driver.sh stopped first
buses_free "${ROBOT_PORT1:-/dev/xlerobot_left}" "${ROBOT_PORT2:-/dev/xlerobot_right}" || exit 1

# Task text read from sim (tasks/<TASK_NAME>.py INSTRUCTION), so real and sim demos always carry same instruction;
#   real-only tasks (tidying) give TASK instead, with REPO_ID
if [ -n "${TASK:-}" ]; then
  REPO_ID="${REPO_ID:?TASK given: set REPO_ID too, e.g. REPO_ID=local/xlerobot_tidy_zones}"
else
  TASK_NAME="${TASK_NAME:-bucket_tray}"
  TASK_FILE="$(sim_package)/scripts/tasks/$TASK_NAME.py" || exit 1
  TASK="$(sed -n 's/^INSTRUCTION = "\(.*\)"$/\1/p' "$TASK_FILE" 2>/dev/null)"
  [ -n "$TASK" ] || { echo "could not read INSTRUCTION from $TASK_FILE (TASK_NAME=$TASK_NAME)" >&2; exit 1; }
  REPO_ID="${REPO_ID:-local/xlerobot_$TASK_NAME}"
fi
# Explicit dataset folder: LeRobot 0.7's --resume refuses to write without one (Jetson: HF_HOME=/data/huggingface)
DATASET_ROOT="${HF_LEROBOT_HOME:-${HF_HOME:-$HOME/.cache/huggingface}/lerobot}/$REPO_ID"
CAM_WIDTH="${CAM_WIDTH:-640}" CAM_HEIGHT="${CAM_HEIGHT:-480}" CAM_FPS="${CAM_FPS:-30}"
cam() { echo "$1: {type: opencv, index_or_path: $2, width: ${CAM_WIDTH}, height: ${CAM_HEIGHT}, fps: ${CAM_FPS}, fourcc: MJPG}"; }
default_cameras="{ $(cam head /dev/cam_head), $(cam left_wrist /dev/cam_left_wrist), $(cam right_wrist /dev/cam_right_wrist) }"
CAMERAS="${CAMERAS:-$default_cameras}"
camera_args=()
[[ "$CAMERAS" != none ]] && camera_args=(--robot.cameras="$CAMERAS")

# Workstation: LeRobot in the Anaconda env `lerobot`. Jetson: LeRobot in the system Python (no conda)
if [ -f ~/anaconda3/etc/profile.d/conda.sh ]; then
  source ~/anaconda3/etc/profile.d/conda.sh
  conda activate lerobot
fi

# Servo supply check (xlerobot-tools servo/check_voltage.py): refuses to start on a weak / wrong supply. SKIP_VOLTAGE_CHECK=1 skips it
if [ "${SKIP_VOLTAGE_CHECK:-0}" != 1 ]; then
  python3 "$(tools_script servo/check_voltage.py)" || exit 1
fi

lerobot-record \
  --robot.type=xlerobot_2wheels \
  --robot.id=xlerobot \
  --robot.use_head=false \
  --robot.use_degrees=true \
  --robot.port1="${ROBOT_PORT1:-/dev/xlerobot_left}" \
  --robot.port2="${ROBOT_PORT2:-/dev/xlerobot_right}" \
  --robot.wheel_radius=0.062 \
  --robot.wheelbase=0.518 \
  --robot.max_relative_target="${MAX_STEP:-15}" \
  "${camera_args[@]}" \
  --teleop.type=xlerobot_leader \
  --teleop.id=xlerobot_leader \
  --teleop.use_degrees=true \
  --teleop.left_arm_port="${LEADER_LEFT:-/dev/leader_left}" \
  --teleop.right_arm_port="${LEADER_RIGHT:-/dev/leader_right}" \
  --teleop.use_keyboard_base=false \
  --dataset.repo_id="$REPO_ID" \
  --dataset.root="$DATASET_ROOT" \
  --dataset.no_stamp=true \
  --dataset.single_task="$TASK" \
  --dataset.num_episodes="${EPISODES:-50}" \
  --dataset.episode_time_s="${EPISODE_S:-300}" \
  --dataset.reset_time_s="${RESET_S:-600}" \
  --dataset.fps=30 \
  --dataset.video=true \
  --dataset.push_to_hub=false \
  --display_data=true \
  --display_mode=foxglove \
  --display_ip=0.0.0.0 \
  --display_port=8766 \
  --display_compressed_images=true \
  "$@"
