#!/usr/bin/env bash
# Skill runner on the robot profile (butler_bringup skills.yaml: sessions default / tidy_v2 / tidy_zones), docked check off
mkdir -p ~/skill_runner_logs                # logs (tee) and tmux helpers live there
export HF_HOME=/data/huggingface            # as ~/.bashrc (not read by scripts)
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST     # ROS only within Jetson (see nav_up.sh)
source /opt/ros/jazzy/setup.bash
source ~/butler_ws/install/setup.bash
ros2 run xlerobot_policy skill_runner --ros-args \
    -p skills_file:=$HOME/butler_ws/install/butler_bringup/share/butler_bringup/config/skills.yaml \
    -p check_docked:=false 2>&1 | tee ~/skill_runner_logs/runner_profile_$(date +%H%M).log
