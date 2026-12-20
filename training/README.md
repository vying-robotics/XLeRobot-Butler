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
| MolmoAct2 extras | peft 0.22, scipy 1.18 (`pip install "peft>=0.18,<1" "scipy>=1.14,<2"`: LeRobot's `molmoact2` extra minus already installed) |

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

`record_real.sh` records two-handed bucket-into-tray demos with leader arms through `lerobot-record`, with same robot settings as `teleop_leader.sh` and same features, units, and task text as sim dataset (`INSTRUCTION` in xlerobot-sim's `xlerobot_sim/scripts/tasks/<task>.py`), so real and sim demos train together.

`TASK_NAME` picks task (default `bucket_tray`; dataset `local/xlerobot_<task>`)

Bucket center 9 cm from table edge, blue tray's lip 18 cm out, both arms at rest. A live camera view streams to Foxglove (`ws://<robot ip>:8766`, layout `xlerobot_ui/config/foxglove_recording_layout.json` in xlerobot-ros2) while it runs

```bash
./training/record_real.sh                  # into local/xlerobot_bucket_tray
./training/record_real.sh --resume=true    # add to same dataset in a later session

# real-only task (no twin task file): TASK and REPO_ID;
#  another task into same dataset in its own session with --resume=true
TASK="Put the white eraser in the cup" REPO_ID=local/xlerobot_tidy_zones ./training/record_real.sh
```

Keys (this terminal focused, also over ssh):
  - n: episode done (back at rest, held still ~2 s); during the reset: start the next episode
  - r: re-record the last episode
  - q: stop (during a reset, arms at rest)

Settings: `REPO_ID`, `EPISODES` (50), `EPISODE_S` (300), and `RESET_S` (600) as limits only, plus port and camera
variables of `teleop_leader.sh`. Dataset goes to LeRobot's cache (`$HF_HOME/lerobot/<repo_id>`), not this repo.

## Train a policy

`train.sh` runs `lerobot-train` with this project's settings per policy (ACT, SmolVLA and π0.5 with their camera renaming, GR00T N1.7 in `lerobot-groot` env, MolmoAct2 with LoRA), logging to trackio project `xlerobot`

Checkpoints go to `runs/<name>/checkpoints/` next to this repo (`RUNS` to change):

```bash
./training/train.sh act local/xlerobot_bucket_tray_trimmed act_real # name defaults to <policy>_<dataset>
./training/train.sh smolvla local/xlerobot_bucket_tray_trimmed smolvla_real
STEPS=5000 ./training/train.sh groot local/xlerobot_bucket_tray_trimmed groot_quick --batch_size=16   # extra args to lerobot-train
./training/train.sh pi05 local/xlerobot_bucket_tray_trimmed pi05_real # VLM frozen, action expert only (fits 32 GB)
./training/train.sh molmoact2 local/xlerobot_bucket_tray_trimmed molmoact2_real   # LoRA
```

Before training on real demos, trim the idle time at rest (`trim_idle.py`: keeps 1 s before the arms first move, 2 s after
they stop), and to train on real and simulated demos together, merge them (LeRobot 0.7 trains on one dataset at a time):

```bash
python training/trim_idle.py local/xlerobot_bucket_tray local/xlerobot_bucket_tray_trimmed

./training/merge_datasets.sh local/bucket_real_sim local/xlerobot_bucket_tray_trimmed local/xlerobot_sim_bucket_tray_v8

# <dataset>*N: that dataset N times, to weight DAgger corrections up
./training/merge_datasets.sh local/tidy_zones_dagger local/xlerobot_tidy_zones 'local/dagger_tidy_zones*3'
```

Skill-runner recordings (data flywheel: `rollout_flywheel_...` datasets with `runs.csv`, labelled live with `skill_trials`) become a training dataset with `harvest_runs.py`: it adds LeRobot's per-frame `next.success` / `next.done` / `next.reward` on each episode's last frame, keeps human-verified successes (`--accept-auto` also keeps runner-labelled ones, `--labels-only` keeps all), re-encodes sessions with another video codec, merges, and writes `harvest_report.csv`. Inputs are never modified:

```bash
python training/harvest_runs.py /data/huggingface/lerobot/local/rollout_flywheel_smolvla_butler_v1* --out local/harvest_butler_v1
```

Runs whose outcome is unsure (outcome_source `auto`, or a second look wanted) get a bulk review in FiftyOne first (`review_runs.py`, FiftyOne's own LeRobot v3 support: one sample per episode, all cameras). Copy datasets to the workstation, then with FiftyOne's env and its MongoDB container (`fiftyone-mongo`, started by script):

```bash
P=~/anaconda3/envs/fiftyone/bin/python
$P training/review_runs.py load ~/.cache/huggingface/lerobot/local/rollout_flywheel_smolvla_butler_v1*
$P training/review_runs.py app     # http://localhost:5151: filter by tag, play, set one verdict tag + failure-mode tags
$P training/review_runs.py save    # tags -> runs.csv (outcome_source human), then harvest_runs.py
```

Trial notes (`skill_trials`) follow position, orientation, arm, misc: `L, diag, left arm, no_grasp, shifted_container`. `load` turns them into `side`, `orientation`, and `arm` fields (filter in app's sidebar) and snake_case misc entries into failure-mode tags. Other words stay in `note`. `save` writes tags back as `note; tags: ...`.

## Evaluate in the twin

`eval_sim.sh` runs a trained policy the MuJoCo twin (xlerobot-sim, bucket into tray) and appends its success rate to `runs/sim_eval_summary.txt`; policy type comes from the checkpoint:

```bash
./training/eval_sim.sh act_real # 100 new layouts, 40 s (SECONDS_PER_EPISODE), 1000 (SEED)
./training/eval_sim.sh smolvla_real 20
```

## Run on robot

`rollout_real.sh` runs a trained policy on real robot through `lerobot-rollout`
(episodic: one recorded episode per trial, arms back to their start pose between trials),
with same robot settings and task text as `record_real.sh`. 

Copy checkpoint's `pretrained_model` folder to the Jetson first:

```bash
./training/rollout_real.sh /data/policies/act_real_v8                     # 20 trials of 60 s -> local/rollout_act_real_v8_bucket_tray
INFERENCE=rtc ./training/rollout_real.sh /data/policies/smolvla_real_v8   # Real-Time Chunking for slower VLAs
```

Keys: n ends a trial (and starts next one during the reset), r reruns it, q stops.

Settings: `TRIALS` (20), `TRIAL_S` (60), `RESET_S` (600), `INFERENCE` (sync | rtc | remote), `TASK_NAME`, `REPO_ID`

### Served from the workstation GPU

Policies too large or slow for Jetson (π0.5, MolmoAct2, GR00T N1.7) run on the workstation through LeRobot's remote inference (`lerobot-policy-server`, Zenoh). `serve_policy.sh` writes server config for the checkpoint's policy type (camera names, 14-value state and action) and listens on all interfaces, port 7447 (trusted LAN only: no authentication)

Robot's XLeRobot driver needs command hold (fork branch `bimanual-fixes`), and Jetson needs `eclipse-zenoh` and `msgpack`

```bash
./training/serve_policy.sh ../runs/pi05_real_v8 # workstation
INFERENCE=remote SERVER=<workstation>.local POLICY_TYPE=pi05 ./training/rollout_real.sh pi05_real_v8  # Jetson
```

**Live skills:** profile's bucket, eraser, glue stick, and tray lift sessions are served from workstation(`butler_bringup/config/skills.yaml`): `./training/serve_skills.sh` starts four servers (ports 7461-7464, guided RTC offered) in tmux session `serve_skills`; `serve_policy.sh` makes the state-shape-14 serve copy SmolVLA needs (`runs/<run>/serve_model`)

On robot: start nav stack on the link it uses (Wi-Fi or cable), and keep `/data/policies/zenoh_wifi.json5`.

### Evaluation Corrections (DAgger)

`dagger_real.sh` runs a policy with LeRobot's DAgger strategy: take over with leader arms just before it fails, and each correction is saved as its own episode (frames flagged `intervention=True`) for retraining with demos. On pause leaders are driven to the followers' pose (leader plugin's `send_feedback`), so takeover doesn't jump.

```bash
TASK="Put the orange pen in the cup" ./training/dagger_real.sh /data/policies/smolvla_butler_v2   # -> local/rollout_dagger_smolvla_butler_v2_orange_pen
```

Keys (terminal):
- **space** pauses policy (leaders move to the followers in ~2 s, hands clear)
- **tab** starts and ends a correction (leaders limp, then holding)
- **space** resumes (leaders limp: set them on their rests first)
- **ESC** stops

## Training graphs (Trackio)

LeRobot logs to Trackio, a built-in TensorBoard-style dashboard. Runs with the same `--trackio.project` show up side by side.

```bash
trackio show --project xlerobot     # opens http://127.0.0.1:7860
```
