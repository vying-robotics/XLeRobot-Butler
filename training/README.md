# Training

LeRobot and GR00T training configs and scripts. This folder is not a ROS package (`COLCON_IGNORE`).
Datasets and checkpoints aren't in git

## Environment (workstation)

| Item | Value |
| --- | --- |
| Conda env | `lerobot` (Python 3.12) |
| LeRobot | 0.7.1, installed from source (`pip install -e ".[core_scripts,feetech,training]"`) |
| XLeRobot plugins | `xlerobot_model` and `lerobot_robot_xlerobot_2wheels` from `XLeRobot` |
| PyTorch | 2.15.0 (CUDA 13.2) on RTX 5090; needs NVIDIA driver ≥ 580.65 (installed: 595) |
| Video | ffmpeg from conda-forge (with `libsvtav1`), torchcodec 0.17 |

Conda is not initialized in `~/.bashrc` (it would put conda's Python ahead of ROS 2). Activate it per terminal:

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate lerobot
```

To recreate environment:

```bash
conda create -y -n lerobot -c conda-forge --override-channels python=3.12
conda install -y -n lerobot -c conda-forge --override-channels ffmpeg
conda activate lerobot
cd ./lerobot && pip install -e ".[core_scripts,feetech,training]"
cd ../XLeRobot && pip install -e software/plugins/xlerobot_model -e software/plugins/lerobot_robot_xlerobot_2wheels
```

## Hugging Face access

Log in once per machine with `hf auth login` (a Read token, or a fine-grained token with "read access to public gated repos"). GR00T N1.7 needs two gated models; accept their licenses on Hugging Face first:

- `nvidia/GR00T-N1.7-3B` (base checkpoint)
- `nvidia/Cosmos-Reason2-2B` (vision-language backbone, loaded by every GR00T checkpoint)

Check access: `hf download nvidia/Cosmos-Reason2-2B config.json`


## Teleoperation (leader arms)

`lerobot_teleoperator_xlerobot_leader/` is a LeRobot teleoperator plugin (type `xlerobot_leader`): two SO-101 leader arms for the XLeRobot arms, plus keyboard driving for the 2-wheel base. LeRobot loads it automatically once installed, so it works with both `lerobot-teleoperate` and `lerobot-record`

```bash
pip install -e training/lerobot_teleoperator_xlerobot_leader  # once, in the lerobot env
./training/teleop_leader.sh                                   # teleoperate
```

`teleop_leader.sh` sets `--robot.use_head=false` (head motors not connected), the measured wheel radius and wheel separation, and the udev port names from `docs/hardware.md`. Override ports with `ROBOT_PORT1`, `ROBOT_PORT2`, `LEADER_LEFT`, `LEADER_RIGHT`; extra LeRobot options pass through (e.g. `--display_data=true`)

It also opens the three RGB cameras as LeRobot cameras `head`, `left_wrist` and `right_wrist` (`/dev/cam_*` udev names, 640 × 480 MJPG, 30 fps). `CAMERAS=none ./training/teleop_leader.sh` runs without them; `CAM_WIDTH`, `CAM_HEIGHT` and `CAM_FPS` change the mode. Add `--display_data=true` to see the images live

| Input | Action |
| --- | --- |
| Left / right leader arm | Robot left (`left_arm_*`, bus 1) / right (`right_arm_*`, bus 2) arm |
| `i` / `k` | Base forward / backward |
| `u` / `o` | Turn left / right |
| `n` / `m` | Speed up / down (0.1, 0.2, 0.3 m/s; 30, 60, 90 °/s); one step per key press |
| `Esc` | Stop the key listener |

Notes:
- **Units: degrees everywhere.** The script runs the follower and the leaders with `use_degrees=true` (joint angles in degrees, gripper 0–100), the same units as the ROS 2 driver. Record every dataset this way: a policy trained in one unit system misbehaves in the other. XLeRobot's default (`use_degrees=false`, a -100..100 scale) is only kept for old datasets.
- First connection runs calibration for the robot (`robot.id=xlerobot`) and each leader arm (`xlerobot_leader_left`, `xlerobot_leader_right`); the files are kept in LeRobot's calibration folder
- The keyboard listener needs a desktop session. Without one, arms still work but the base stays still
- Leave `--robot.max_relative_target` unset: XLeRobot's 2-wheel class has a bug that crashes with it set

## Record real demonstrations

`record_real.sh` records two-handed hold-and-place demos with the leader arms through `lerobot-record`, with same robot settings as `teleop_leader.sh` and same features, units and task text ("Lift box with both hands and place it on the green pad") as the sim dataset, so real and sim demos train together. Green pad should be placed on the table.

```bash
./training/record_real.sh                             # 10 episodes into local/xlerobot_hold_place
EPISODES=25 ./training/record_real.sh --resume=true   # add 25 more to same dataset
```

While recording:
  - right arrow ends the episode early
  - left arrow re-records it
  - Esc stops

Settings: `REPO_ID`, `EPISODES` (10), `EPISODE_S` (30), `RESET_S` (15), plus port and camera variables of `teleop_leader.sh`. The dataset goes to LeRobot's cache (`~/.cache/huggingface/lerobot/<repo_id>`), not this repo.

## Train a policy

```bash
lerobot-train \
  --dataset.repo_id=<user>/<dataset> \
  --policy.type=act \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --output_dir=runs/<run_name> \
  --job_name=<run_name> \
  --steps=<steps> \
  --batch_size=8 \
  --log_freq=50 \
  --save_freq=<steps> \
  --num_workers=4 \
  --trackio.enable=true \
  --trackio.project=xlerobot \
  --trackio.run_name=<run_name>
```

Checkpoints are saved to `runs/<run_name>/checkpoints/<step>/pretrained_model/`

## Training graphs (Trackio)

LeRobot logs to Trackio, a built-in TensorBoard-style dashboard. Runs with the same `--trackio.project` show up side by side.

```bash
trackio show --project xlerobot     # opens http://127.0.0.1:7860
```
