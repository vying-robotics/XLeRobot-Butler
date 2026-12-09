# xlerobot-butler: Bimanual Butler Bot

A 2-wheel XLeRobot that drives to work table with Nav2. There, one arm holds a container while the other places an object inside, tidies tools, or hands items over. Skills are vision-language-action policies (ACT, SmolVLA, pi0.5, MolmoAct2), trained on real and twin demos.

This repo is the project layer. It holds the robot profile and training scripts, and sits on three other repos:

| Repo | Role |
| --- | --- |
| [xlerobot-ros2](https://gitlab.com/vying/xlerobot-ros2) | Platform: driver, ros2_control, teleop, navigation, UI, skill runner |
| [xlerobot-sim](https://gitlab.com/vying/xlerobot-sim) | MuJoCo twin and the bucket task scenes |
| **xlerobot-butler** | Robot profile (`butler_bringup`), agentic layer (`butler_agent`), training scripts (`training/`) |
| [xlerobot-tools](https://gitlab.com/vying/xlerobot-tools) | Diagnostic scripts (servo voltage, joint readout, camera calibration, ...) |

| Path | Contents |
| --- | --- |
| `butler_bringup/` | This robot's calibration, udev rules, map, places, dock, AMCL start and skills, plus launch wrappers that pass them to the platform ([README](butler_bringup/README.md)) |
| `butler_agent/` | Agentic layer: language-model planner over the skills as tools, mock world, and 20-command evaluation ([README](butler_agent/README.md)) |
| `training/` | LeRobot recording, training, twin evaluation, real rollouts, DAgger, policy serving; not a ROS package ([README](training/README.md)) |
| `butler.repos` | The workspace's other repos, for vcstool |

## Workspace

Install robot software from xlerobot-ros2's README first, and vcstool (`sudo apt install python3-vcstool`). Then:

```bash
mkdir -p ~/butler_ws/src && cd ~/butler_ws/src
git clone git@gitlab.com:vying/xlerobot-butler.git
vcs import . < xlerobot-butler/butler.repos     # xlerobot-ros2, xlerobot-sim, xlerobot-tools next to it
cd ~/butler_ws
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src --ignore-src -y
colcon build --symlink-install
source install/setup.bash
```

`vcs pull src` updates all four repos. The training scripts find xlerobot-tools and the sim next to this repo. Set
`XLEROBOT_TOOLS` or `XLEROBOT_SIM_DIR` to use other copies.

## Run

```bash
ros2 launch xlerobot_navigation robot.launch.py         # driver, twist_mux, odometry (hardware:=ros2_control for the plugin)
ros2 launch xlerobot_navigation lidar.launch.py         # /scan: needed to drive (safety layer 1 stops base without it)
ros2 launch butler_bringup localization.launch.py       # this map, docked AMCL start
ros2 launch xlerobot_navigation pathplanner.launch.py
ros2 launch butler_bringup docking.launch.py            # this dock
ros2 launch butler_bringup ui.launch.py                 # Foxglove bridge, navigation skills with these places
```

Skills: `ros2 run xlerobot_policy skill_runner --ros-args -p skills_file:=<butler_bringup>/config/skills.yaml`.

Demos, training and trials: [`training/README.md`](training/README.md).
