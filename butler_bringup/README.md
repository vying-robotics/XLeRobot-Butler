# butler_bringup: robot profile of a bimanual butler XLeRobot

**These are a particular robot's values:** its servo boards' serial numbers, its servos' calibration, its apartment map, places and dock. The platform (`xlerobot-ros2`) ships generic defaults; this package fills them in and wraps its launches.

| Path | What it is | On another robot |
| --- | --- | --- |
| `udev/99-xlerobot.rules` | Stable device names: servo boards by USB serial, cameras by port (full port path on Jetson, camera hub port on workstation) | Start from the platform's `hardware/udev/99-xlerobot.rules.template` with your serials |
| `calibration/xlerobot.json` | LeRobot calibration for all 16 servos (arms, wheels, head) | **Don't copy it.** Run `lerobot-calibrate` (and `calibrate_head.py` from xlerobot-tools for the head) |
| `calibration/xlerobot_leader_left.json`, `_right.json` | LeRobot calibration of the two SO-101 leader arms (`so101_leader`, ids `xlerobot_leader_left` / `_right`); LeRobot reads them from `teleoperators/so_leader/` | **Don't copy them.** Run `lerobot-calibrate --teleop.type=so101_leader` |
| `calibration/zed/SN56608510.conf` | Rear ZED X Mini's stereo calibration: Stereolabs' factory file with its lens yaw (`CV_*`) corrected from 0.00475 to -0.00543 rad: depth read 17-37 % short at 1-3 m, now within -1 to +2.5 % (runs/zed_rear_calib in the project). Install: `cp` to `/usr/local/zed/settings/` (SDK would otherwise download the factory file) | **Don't copy it.** Another camera has its own serial number and its own error |
| `maps/home.yaml`, `home.pgm` | The environment map (slam_toolbox, `xlerobot_navigation` mapping.launch.py) | Map your own |
| `config/places.yaml` | Named places, doors (routes through door) and docking for navigation skills (map frame) | Your places |
| `config/docking.yaml` | Tag-to-dock calibration of this tag mount and dock pose on the map, on top of the platform's docking config | Measure yours |
| `config/amcl_start.yaml` | AMCL starts docked | Your start pose |
| `config/skills.yaml` | Skill runner: policy session and skills (`ros2 run xlerobot_policy skill_runner --ros-args -p skills_file:=...`). Bucket, eraser, and glue stick policies served from workstation GPU (guided RTC; fallback plain chunks via the `served_inference` switch) | Your policies |
| `config/zenoh_wifi.json5` | Remote inference over Wi-Fi: Zenoh queues and waits instead of dropping camera frames; copy to `/data/policies/` on the robot | As is |
| `config/foxglove_layout.json` | Foxglove, everything: 3D map (lidar, plan, footprint, zones), front and rear ZED, head and wrist cameras, skill status, drive pad, Stop / Dock / Undock and place buttons | Your places' buttons |
| `config/foxglove_light_layout.json` | Same without ZED and wrist images (head camera only): less Wi-Fi and Jetson load while driving or running skills | Your places' buttons |
| `config/foxglove_nav_layout.json` | Driving: 3D map with collision monitor zones (people zones too) and detected people, front and rear ZED, collision monitor state, `people_guard` status, buttons, drive pad | Your places' buttons |
| `config/foxglove_demo_layout.json` | Conversation demo: three cameras, what robot is doing (`agent/state`), heard, says, current tool call, skill status | As is |

**The twin offsets depend on the calibration:** `xlerobot_hardware/config/twin_bridge.yaml` (platform) was measured with
this calibration. After any recalibration, remeasure them with `read_joints.py` (xlerobot-tools)

## Scripts (Jetson, from unsourced shell)

| Script | Starts |
| --- | --- |
| `scripts/nav_up.sh` | Bus and servo supply checks, then tmux `nav`: localization (servo buses: ros2_control, `HARDWARE=driver` for the driver; lidar, front ZED, people safety), planner, docking, UI (Foxglove bridge + nav_skills), rear ZED, safety logger |
| `scripts/run_hardware.sh` | Servo buses for arm skills without navigation: ros2_control with the driver's topics (default) |
| `scripts/run_driver.sh` | The same through `xlerobot_driver` (fallback) |
| `scripts/run_runner_profile.sh` | Skill runner on this profile, docked check off (with `run_hardware.sh` or `run_driver.sh`) |
| `scripts/run_runner_live.sh` | Skill runner on this profile, docked check on (with `nav_up.sh`, whose localization runs the servo buses) |
| `scripts/run_cam_bridge.sh` | Foxglove bridge serving only runner's cameras, skill status, and conversation topics |

Logs go to `~/skill_runner_logs/`. Start tmux sessions from a shell that hasn't sourced ROS. Never `kill -9` the ZED processes: Ctrl-C in their windows.

ROS discovery stays on the robot: scripts export `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`, so their nodes
don't announce themselves by multicast over Wi-Fi. Put the same export in robot's `~/.bashrc` for `ros2` commands and `converse`; a default shell on the robot still sees the nodes, but multicasts. Nothing crosses machines over ROS (Foxglove is through WebSocket, policies is Zenoh, planner and speech is HTTP)

## Launches (wrap xlerobot_navigation / xlerobot_ui with this robot's files)

```bash
ros2 launch butler_bringup localization.launch.py   # map, docked AMCL start (other arguments pass)
ros2 launch xlerobot_navigation pathplanner.launch.py
ros2 launch butler_bringup docking.launch.py        # tag-to-dock calibration, dock pose
ros2 launch butler_bringup ui.launch.py             # Foxglove bridge, navigation skills with these places
```

Install steps and details: platform's `docs/hardware.md`, sections "udev rules" and "LeRobot calibration"
