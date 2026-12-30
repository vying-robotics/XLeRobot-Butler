# xlerobot-butler: Bimanual Butler Bot

A 2-wheel XLeRobot that drives to work table with Nav2. There, one arm holds a container while the other places an object inside, tidies tools, or hands items over. Skills are vision-language-action policies (ACT, SmolVLA, pi0.5, MolmoAct2), trained on real and twin demos.

This repo is the project layer. It holds the robot profile and training scripts, and sits on three other repos:

| Repo | Role |
| --- | --- |
| [xlerobot-ros2](https://github.com/vying-robotics/xlerobot-ros2) | Platform: driver, ros2_control, teleop, navigation, UI, skill runner |
| [xlerobot-sim](https://github.com/vying-robotics/xlerobot-sim) | MuJoCo twin and the bucket task scenes |
| **xlerobot-butler** | Robot profile (`butler_bringup`), agentic layer (`butler_agent`), training scripts (`training/`) |
| [xlerobot-tools](https://github.com/vying-robotics/xlerobot-tools) | Diagnostic scripts (servo voltage, joint readout, camera calibration, ...) |

| Path | Contents |
| --- | --- |
| `butler_bringup/` | This robot's calibration, udev rules, map, places, dock, AMCL start and skills, plus launch wrappers that pass them to the platform ([README](butler_bringup/README.md)) |
| `butler_agent/` | Agentic layer: language-model planner over the skills as tools, mock world, and 20-command evaluation ([README](butler_agent/README.md)) |
| `training/` | LeRobot recording, training, twin evaluation, real rollouts, DAgger, policy serving; not a ROS package ([README](training/README.md)) |
| `butler.repos` | The workspace's other repos, for vcstool |

## Operator UI

Foxglove with live demo layout `butler_bringup/config/foxglove_live_demo_layout.json`, two tabs. **Drive**: map with robot at dock (footprint, collision zones), front ZED on dock tag, collision monitor state, stop and go-to buttons, teleop:

![Foxglove Drive tab: occupancy map with robot docked, front ZED view of dock tag, collision monitor showing Clear, STOP and Go: living room buttons](docs/images/foxglove_drive.png)

**Arms**: head and both wrist cameras, what robot is doing, what it heard, its last reply, and current skill call:

![Foxglove Arms tab: left wrist, head and right wrist cameras over table with tray, glue stick and eraser; robot state Moving; heard "Put the glue stick in the tray."; skill call put_away glue stick](docs/images/foxglove_arms.jpg)

## Workspace

Install robot software from xlerobot-ros2's README first, and vcstool (`sudo apt install python3-vcstool`). Then:

```bash
mkdir -p ~/butler_ws/src && cd ~/butler_ws/src
git clone https://github.com/vying-robotics/xlerobot-butler.git
vcs import . < xlerobot-butler/butler.repos     # xlerobot-ros2, xlerobot-sim, xlerobot-tools next to it
cd ~/butler_ws
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src --ignore-src -y
colcon build --symlink-install
source install/setup.bash
```

`vcs pull src` updates all four repos.

The training scripts find ***xlerobot-tools*** and the sim next to this repo. Set `XLEROBOT_TOOLS` or `XLEROBOT_SIM_DIR` to use other copies.

## Run

Navigation tmux session windows:

```bash
ros2 launch xlerobot_navigation robot.launch.py         # servos (ros2_control; hardware:=driver: driver), twist_mux, odometry
ros2 launch xlerobot_navigation lidar.launch.py         # needed to drive (for safety layer)
ros2 launch butler_bringup localization.launch.py       # this map, docked AMCL start
ros2 launch xlerobot_navigation pathplanner.launch.py
ros2 launch butler_bringup docking.launch.py            # this dock
ros2 launch butler_bringup ui.launch.py                 # Foxglove bridge
```

Skills: `ros2 run xlerobot_policy skill_runner --ros-args -p skills_file:=<butler_bringup>/config/skills.yaml`.

Servo buses: one process at a time. With navigation, `robot.launch.py` holds them (ros2_control by default; `HARDWARE=driver butler_bringup/scripts/nav_up.sh` for driver). Skills without navigation: `butler_bringup/scripts/run_hardware.sh` (ros2_control with driver's topics; `run_driver.sh` is fallback). Set head first (its servos aren't in the plugin). Voltage check, demo recording, DAgger, and LeRobot rollouts open the buses themselves: stop the above first; the scripts refuse while another process holds a bus (`training/_tools.sh` `buses_free`).

Demos, training and trials: [`training/README.md`](training/README.md).

## Example: end-to-end demo session

Commands of a full run, in order: robot drives to dining room on request, then back to the workbench, puts bucket in the tray, and tidies the table. `WS` is GPU workstation's host name; robot stays docked until the request. Same steps as scripts: [`butler_bringup/scripts/`](butler_bringup/README.md#scripts-jetson-from-an-unsourced-shell)

**Workstation** (this repo; conda env `agent` for speech):

```bash
training/serve_skills.sh     # tmux serve_skills: bucket 7461, erasers 7462, glue stick 7463, tray 7464
PLANNER_HOST=0.0.0.0 butler_agent/scripts/serve_planner.sh    # planner: Qwen3-VL-8B on vLLM, port 8000
SPEECH_HOST=0.0.0.0 python butler_agent/scripts/serve_speech.py      # Whisper in, Piper out, port 8001
```

**Jetson, before anything moves:** servo supply (both arm buses at 12 V; nothing moves) and head camera re-aligned to its recording tilt if it was moved.

```bash
python3 ~/butler_ws/src/xlerobot-tools/servo/check_voltage.py --no-leaders
```

**Jetson, navigation** (tmux session `nav`, one window per launch, started in this order). Each window runs `bash -c '<env>; <command>'`, where `<env>` sources `/opt/ros/jazzy`, the lidar and ZED driver workspaces, then `~/butler_ws/install` last, and exports `HF_HOME` (calibration). Start tmux server from a shell that hasn't sourced ROS: windows inherit server's environment.

| Window | Command | Runs |
| --- | --- | --- |
| `loc` | `ros2 launch butler_bringup localization.launch.py people:=true detect:=true` | driver, twist_mux, EKF odometry, collision monitor, lidar, front ZED with person / animal detection, AMCL from the dock pose; wait ~15 s |
| `plan` | `ros2 launch xlerobot_navigation pathplanner.launch.py` | Nav2 planner, controller, behaviors, BT navigator |
| `dock` | `ros2 launch butler_bringup docking.launch.py` | docking server with this dock |
| `ui` | `ros2 launch butler_bringup ui.launch.py` | Foxglove bridge (port 8765), nav_skills with these places |
| `rear` | `ros2 launch xlerobot_navigation zed.launch.py front:=false detect:=true` | rear ZED with detection (people zones need both cameras) |
| `safelog` | `python3 ~/butler_ws/src/xlerobot-ros2/xlerobot_navigation/test/safety_robot_log.py` | every slowdown and stop, with stopping time |

```bash
ros2 run tf2_ros tf2_echo map base_footprint     # docked start: 0, 0, 0
ros2 topic hz /odometry/filtered                 # ~30 Hz; lower means Jetson overloaded (undocking aborts)
```

Foxglove: `ws://<jetson>:8765`, layout `butler_bringup/config/foxglove_light_layout.json` (head camera, map, skill buttons; lighter on Jetson than full layout)

Live demo (driving and conversation in one): `butler_bringup/config/foxglove_live_demo_layout.json`, Drive and Arms tabs ([Operator UI](#operator-ui))

For conversation: `butler_bringup/config/foxglove_demo_layout.json` (three cameras, what robot is doing, what it heard and says, current tool call). Without the nav stack (driver and runner only), xlerobot-tools' `nav/cam_bridge.sh` serves just cameras, skill status, and conversation topics

**Jetson, skill runner** (tmux session `skills`, same `<env>`):

```bash
ros2 run xlerobot_policy skill_runner --ros-args \
    -p skills_file:=$(ros2 pkg prefix butler_bringup)/share/butler_bringup/config/skills.yaml -p check_docked:=true

ros2 service list | grep -E "skills/run_(place_bucket|tidy_pink_eraser|tidy_glue_stick|lift_tray)$"   
```

**Jetson, voice** (from an ssh login, `<env>` sourced). Conversation mode for demonstration: talk freely; each request, follow-up, or correction goes to planner with the conversation so far
([butler_agent README](butler_agent/README.md#conversation-mode)):

```bash
ros2 run butler_agent converse --base-url http://$WS:8000/v1 --speech-url http://$WS:8001/v1 \
    --confirm once --silence-s 1.6 --greeting "Hi! What can I do for you?"
```

Say, for example, "Go to the dining room", then "Come back and put the bucket in the tray, then put away the glue stick and the pink eraser", then "Is everything put away?"; "goodbye" ends it. `--confirm once` asks out loud before each request's first motion step (`typed` asks before every step on the keyboard, `none` never asks). Ctrl-C stops any running skill and navigation goal.

Scored voice session (one scripted request per command, person confirms each step and says what really happened):

```bash
ros2 run butler_agent voice_session --base-url http://$WS:8000/v1 --speech-url http://$WS:8001/v1 \
    --motion --commands-file demo_commands.yaml --commands demo --silence-s 1.6
```

with `demo_commands.yaml` in `config/eval_commands.yaml`'s format:

```yaml
defaults: {world: {at: dock, on_table: [], bucket: table}}
commands:
  - id: demo
    category: multi
    text: Put the bucket in the tray, then put away the glue stick and the pink eraser.
    world: {at: dining_room, on_table: [pink eraser, glue stick], bucket: table}
    expect:
      final: {items: {pink eraser: tray, glue stick: tray}, bucket: tray, at: dock}
      order: [place_bucket, "put_away:glue stick", "put_away:pink eraser"]
```

**Stop:** Ctrl-C in voice session, the skill runner (arms go to rest), then each `nav` window. Never `kill -9` the ZED processes (it leaves camera daemon broken until reboot)
