#!/usr/bin/env bash
# Skill runner on live robot profile (butler_bringup skills.yaml, cameras by udev name /dev/cam_*),
#   for runs with nav stack up (nav_up.sh; its robot.launch.py runs the servo buses, ros2_control by default:
#   don't start run_hardware.sh or run_driver.sh as well).
#   Docked check ON: runner reads the robot's map position from TF (map -> base_footprint), as nav_skills does.
#   tmux new -d -s skills ~/skill_runner_logs/run_runner_live.sh
mkdir -p ~/skill_runner_logs        # logs (tee) and tmux helpers live there
export HF_HOME=/data/huggingface    # as ~/.bashrc (not read by scripts)
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST     # ROS only within Jetson (see nav_up.sh)
source /opt/ros/jazzy/setup.bash
source ~/butler_ws/install/setup.bash
ros2 run xlerobot_policy skill_runner --ros-args \
    -p skills_file:=$HOME/butler_ws/install/butler_bringup/share/butler_bringup/config/skills.yaml \
    -p check_docked:=true 2>&1 | tee ~/skill_runner_logs/runner_live_$(date +%H%M).log
