#!/usr/bin/env bash
# Leader-arm teleoperation of the XLeRobot (2-wheel) with LeRobot
#   Arms: two SO-101 leader arms (plugin lerobot_teleoperator_xlerobot_leader, type "xlerobot_leader")
#   Base: keyboard i/k forward/back, u/o turn, n/m speed up/down. ESC stops key listener.
# Extra LeRobot options are passed through, e.g.:  ./teleop_leader.sh --display_data=true
# Ports default to the udev names in docs/hardware.md; override with environment variables, e.g.:
#   ROBOT_PORT1=/dev/ttyACM0 ROBOT_PORT2=/dev/ttyACM1 LEADER_LEFT=/dev/ttyACM2 LEADER_RIGHT=/dev/ttyACM3 ./teleop_leader.sh
set -euo pipefail

source ~/anaconda3/etc/profile.d/conda.sh
conda activate lerobot

lerobot-teleoperate \
  --robot.type=xlerobot_2wheels \
  --robot.id=xlerobot \
  --robot.use_head=false \
  --robot.use_degrees=true \
  --robot.port1="${ROBOT_PORT1:-/dev/xlerobot_left}" \
  --robot.port2="${ROBOT_PORT2:-/dev/xlerobot_right}" \
  --robot.wheel_radius=0.062 \
  --robot.wheelbase=0.505 \
  --teleop.type=xlerobot_leader \
  --teleop.id=xlerobot_leader \
  --teleop.use_degrees=true \
  --teleop.left_arm_port="${LEADER_LEFT:-/dev/leader_left}" \
  --teleop.right_arm_port="${LEADER_RIGHT:-/dev/leader_right}" \
  --fps=30 \
  "$@"
