#!/usr/bin/env bash
# Leader-arm teleoperation of the XLeRobot (2-wheel) with LeRobot
#   Arms: two SO-101 leader arms (plugin lerobot_teleoperator_xlerobot_leader, type "xlerobot_leader")
#   Base: keyboard i/k forward/back, u/o turn, n/m speed up/down. ESC stops key listener.
# Extra LeRobot options are passed through, e.g.:  ./teleop_leader.sh --display_data=true
# Ports default to the udev names in docs/hardware.md; override with environment variables, e.g.:
#   ROBOT_PORT1=/dev/ttyACM0 ROBOT_PORT2=/dev/ttyACM1 LEADER_LEFT=/dev/ttyACM2 LEADER_RIGHT=/dev/ttyACM3 ./teleop_leader.sh
# Cameras: head, left_wrist, right_wrist (WowRobo 2 MP USB modules) at the udev names /dev/cam_*, 640x480 MJPG 30 fps.
#   CAMERAS=none ./teleop_leader.sh   runs without cameras; set CAM_WIDTH / CAM_HEIGHT / CAM_FPS to change the mode.
# Follower speed limit: MAX_STEP (15) degrees per step at 30 fps (~450 deg/s). 
# Over ssh (no desktop), add
#   --teleop.use_keyboard_base=false (the base keys need execution on Jetson's own desktop)
set -euo pipefail
source "$(dirname "$0")/_tools.sh"   # tools_script: finds xlerobot-tools

 # LeRobot opens the buses itself: robot.launch.py / run_hardware.sh / run_driver.sh stopped first
buses_free "${ROBOT_PORT1:-/dev/xlerobot_left}" "${ROBOT_PORT2:-/dev/xlerobot_right}" || exit 1 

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

lerobot-teleoperate \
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
  --fps=30 \
  "$@"
