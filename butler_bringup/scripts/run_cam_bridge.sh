#!/usr/bin/env bash
# Foxglove bridge serving only runner's three cameras (compressed, ~5 Hz each) and its status:
#   light enough to screen-share the light layout during arm skills, without nav stack's UI.
# PORT=8766 ./run_cam_bridge.sh next to the nav bridge.
mkdir -p ~/skill_runner_logs        # logs (tee) and tmux helpers live there
export HF_HOME=/data/huggingface    # as ~/.bashrc (not read by scripts)
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST     # ROS only within Jetson (see nav_up.sh)
source /opt/ros/jazzy/setup.bash
source ~/butler_ws/install/setup.bash
ros2 launch foxglove_bridge foxglove_bridge_launch.xml port:=${PORT:-8765} \
    topic_whitelist:="['/cams/.*/image/compressed', '/skills/.*status', '/agent/.*']" 2>&1 | tee ~/skill_runner_logs/cam_bridge_$(date +%H%M).log
