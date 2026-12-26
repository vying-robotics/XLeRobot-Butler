#!/usr/bin/env bash
# Skill-runner session on ros2_control (default servo path):
#   xlerobot_hardware's plugin and controllers on both buses, with xlerobot_driver's topics
#   (twin_bridge: joint_commands in; driver-style joint_states and base_velocity out at 30 Hz),
#   so skill runner and xlerobot_ros run unchanged. Replaces run_driver.sh (now the fallback).
#
#   Base: diff_drive_controller is up but nothing drives it here (navigation: nav_up.sh's robot.launch.py instead).
#   Head servos (bus 1, ids 7-8) aren't in the plugin: set head (head_servo_align.py) before starting.
#   Not together with nav_up.sh (its robot.launch.py runs same plugin) or run_driver.sh: fails fast if buses are held.
#   Voltage check and demo recording need it stopped too (they open the buses themselves).
#   tmux new -d -s robot -n hardware "~/skill_runner_logs/run_hardware.sh; exec bash"
mkdir -p ~/skill_runner_logs                            # logs (tee) and tmux helpers live there
export HF_HOME=/data/huggingface                        # as ~/.bashrc (not read by scripts): calibration lives there
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST          # ROS only within Jetson (see nav_up.sh)
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"  # repo's scripts folder (~/skill_runner_logs links here)
source "$HERE/../../training/_tools.sh"                 # buses_free
buses_free || exit 1
source /opt/ros/jazzy/setup.bash
source ~/butler_ws/install/setup.bash
ros2 launch xlerobot_hardware real_hardware.launch.py driver_topics:=true 2>&1 \
    | tee ~/skill_runner_logs/hardware_$(date +%H%M).log
