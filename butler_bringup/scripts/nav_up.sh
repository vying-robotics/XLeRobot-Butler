#!/usr/bin/env bash
# Navigation stack with safety layers 1 and 2 (runs/safety/layer1_robot_test.md),
#   one tmux window per launch:
#     localization (docked start; it starts robot.launch.py: servo buses (ros2_control by default), twist_mux,
#     collision monitor with safety:=true default, and lidar.launch.py: don't launch those again), path planner,
#     docking,
#     UI (Foxglove bridge + nav_skills), safety logger.
#   Logs in ~/skill_runner_logs/nav_<window>_<time>.log
#   Stop: Ctrl-C in each window (never kill -9 ZED).
#   Layer 2 (people / animal zones, ZED object detection on both cameras) is on by default;
#     PEOPLE=false ./nav_up.sh for lidar only.
#   Servo buses: ros2_control (xlerobot_hardware, with driver's topics for the skill runner) by default;
#     HARDWARE=driver ./nav_up.sh for xlerobot_driver, the fallback.
#     Either way the buses must be free first (no run_hardware.sh / run_driver.sh / LeRobot session),
#       and the head is set before (not in plugin).
mkdir -p ~/skill_runner_logs                 # logs (tee) and tmux helpers live there
set -u
# ROS discovery stays on the (ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST, in ENV below and in ~/.bashrc):
#   on Wi-Fi under load, new processes stopped discovering running nodes.
#   Nothing crosses machines over ROS (Foxglove is WebSocket, policies is Zenoh, planner / speech is HTTP).
#   A default (SUBNET) shell on robot still sees these nodes,
#     but keep ~/.bashrc the same so it doesn't multicast over Wi-Fi either.
T=$(date +%H%M)
PEOPLE=${PEOPLE:-true}
HARDWARE=${HARDWARE:-ros2_control}
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"   # repo's scripts folder (~/skill_runner_logs links here)
source "$HERE/../../training/_tools.sh"                  # buses_free
buses_free || exit 1
# HF_HOME holds calibration; lidar and ZED drivers in their own workspaces.
# butler_ws LAST: a workspace's setup.bash re-sources underlays it was built with (zed_ws: older workspace),
#   so sourced after butler_ws, their old packages would shadow the new ones
ENV="source /opt/ros/jazzy/setup.bash; source ~/sllidar_ws/install/setup.bash; source ~/zed_ws/install/setup.bash; "\
"source ~/butler_ws/install/setup.bash; export HF_HOME=/data/huggingface ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST"
run() {  # window, command
  tmux new-window -t nav: -n "$1" "bash -c '$ENV; $2 2>&1 | tee ~/skill_runner_logs/nav_$1_$T.log'"
}
# Servo supply first (bus free, nothing moves). Same check as the recording scripts.
python3 ~/butler_ws/src/xlerobot-tools/servo/check_voltage.py --no-leaders \
  || { echo "servo supply check failed: fix the bank's 12 V output, then start again"; exit 1; }
tmux new -d -s nav -n shell
run loc "ros2 launch butler_bringup localization.launch.py people:=$PEOPLE detect:=$PEOPLE hardware:=$HARDWARE"; sleep 15   # includes robot.launch.py + lidar.launch.py
run plan "ros2 launch xlerobot_navigation pathplanner.launch.py"; sleep 8
run dock "ros2 launch butler_bringup docking.launch.py"; sleep 4
run ui "ros2 launch butler_bringup ui.launch.py"; sleep 4
run rear "ros2 launch xlerobot_navigation zed.launch.py front:=false detect:=$PEOPLE"   # rear view for teleop (front: robot.launch)
# Head + wrist cameras: off by default. With them on, EKF missed its rate and undocking aborted
#   (TF too old): run `ros2 run xlerobot_ui usb_cams.py --ros-args -p fps:=10.0` by hand when you need them
run safelog "python3 ~/butler_ws/src/xlerobot-ros2/xlerobot_navigation/test/safety_robot_log.py"
tmux list-windows -t nav
