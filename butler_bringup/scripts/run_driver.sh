#!/usr/bin/env bash
# Skill-runner session, driver: write arm commands on arrival, joint states at 30 Hz
#   The way back from ros2_control (run_hardware.sh is the default): same topics for runner. Head as there.
mkdir -p ~/skill_runner_logs                            # logs (tee) and tmux helpers live there
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"  # repo's scripts folder (~/skill_runner_logs links here)
source "$HERE/../../training/_tools.sh"                 # buses_free
buses_free || exit 1
export HF_HOME=/data/huggingface    # as ~/.bashrc (not read by scripts)
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST     # ROS only within Jetson (see nav_up.sh)
source /opt/ros/jazzy/setup.bash
source ~/butler_ws/install/setup.bash
ros2 run xlerobot_driver xlerobot_driver --ros-args \
    --params-file "$(ros2 pkg prefix xlerobot_bringup)/share/xlerobot_bringup/config/driver.yaml" \
    -p write_joints_on_arrival:=true -p state_publish_rate:=30.0 2>&1 | tee ~/skill_runner_logs/driver_$(date +%H%M).log
