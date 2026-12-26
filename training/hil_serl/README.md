# HIL-SERL groundwork (branch `hil-serl`)

## Phase 1

Groundwork for HIL-SERL (human-in-the-loop sample-efficient RL, Luo et al. 2024) on the XLeRobot: a survey of LeRobot's implementation, a design for a first task, a reward-classifier dataset built from our scored trials, and training and evaluation scripts

## Phase 2

A single-arm robot view, a leader-arm teleoperator with takeover events and forward-kinematics actions, env configs for both arms, and offline tests.

## Phase 3

Detector v2 on the live demo's scene (rounds 6-7), an offline SAC buffer from our pink eraser successes, the SAC train config (learner + actor) and a learner smoke test on the workstation; two fixes found on the way (release gate and labels: a grasp only at the table; leader takeover and buffer actions against the commanded pose). Results and the run steps: "Phase 3 (Dec 25 night)" below.

Nothing here touches the demo path: no robot, no Jetson, main checkouts, and live profile untouched. 

## Files

| File | What |
| --- | --- |
| `export_trial_labels.py` | FiftyOne `xlerobot_trials` (read only) -> `labels/trials.csv`: one row per runner trial, outcome, tags, scene |
| `build_reward_dataset.py` | Labels + runner recordings -> LeRobot dataset `local/reward_pink_eraser_tray` (CPU, ~75 s) + manifest |
| `preview_reward_frames.py` | Contact sheet per label kind -> `final-project/runs/hil_serl/reward_pink_eraser_tray_preview.jpg` |
| `configs/reward_classifier.json` | lerobot-train config: reward_classifier, frozen ResNet-10, head crop + right wrist at 128 x 128 |
| `train_reward_classifier.sh` | Train split by default (manifest), `ALL=1` for every episode; refuses while the GPU is in use |
| `eval_reward_classifier.py` | Held-out trials: correct per frame kind, false positives over a threshold sweep, per trial (CPU) |
| `labels/` | `trials.csv` (502 trials), `reward_pink_eraser_tray_manifest.csv` (99 trials, split), the build log |
| `arms.py` | Per-arm constants (`arm: left \| right`) and the unit conventions below; the live profile's step-limit rule |
| `make_arm_urdf.py`, `urdf/` | Single-arm URDFs from our xacro, joints renamed to SO-101 names, tool frame, limits +3 deg |
| `kinematics_np.py` | Numpy FK / IK with LeRobot's `RobotKinematics` interface (tests; stand-in where placo is missing) |
| `single_arm.py` | Robot type `xlerobot_single_arm`: one arm of `xlerobot_2wheels`, other arm held, base stopped |
| `leader_ee.py` | Teleop type `xlerobot_leader_ee`: DAgger keys and guard, `get_teleop_events()`, FK end-effector deltas |
| `run_hil.py` | Registers both types, then runs LeRobot's `gym_manipulator`, `actor` or `learner` unchanged; on any exit (an exception, Ctrl-C) glides the arm home and drops torque |
| `sim_jog.py` | Offline leader-takeover jog through LeRobot's real env pipeline with a simulated, lagging arm (reproduced the Dec 26 crash) |
| `configs/env_right_pink_eraser.json` | First task: right arm, pink eraser around right 5 B, glue stick in the tray's left half |
| `configs/env_left_glue_stick.json` | Second task (not to run yet): left arm, glue stick around left 7 C into the empty tray's left half |
| `setup_hil_env.sh` | Separate env (placo, grpcio at LeRobot's pins): conda `lerobot-hil` / Jetson venv. Installed on both machines (Decisions 3) |
| `tests/test_hil_arms.py`, `tests/test_reward_gate.py`, `tests/test_jog_crash.py`, `tests/test_run_hil_guard.py` | Offline tests, both arms: 38 pass in `lerobot-hil` (placo and jog cases included); 33 pass, 3 skip (placo) in `lerobot` |
| `reward_gate.py` | Release gate: success only after the hold at the table and the release away from rest; the gated classifier step `run_hil.py` swaps in |
| `labels/val_split_v1.csv` | Detector v1's 19 validation trials, kept as v2's `val` (comparable across versions) |
| `loss_drop.py` | Our train-longer rule on a lerobot-train log (last-1K mean loss drop >= 2 %: extend by 4K); `train_reward_classifier.sh EXTEND=1` resumes |
| `build_offline_buffer.py` | Offline SAC data: right-arm pink eraser successes as 10 Hz env transitions -> `local/hil_offline_right_pink_eraser` |
| `make_train_config.py`, `configs/train_right_pink_eraser.json` | SAC train config (learner + actor) from the env config: gaussian_actor, buffers on the CPU, detector path on the robot |

## Reward dataset: `local/reward_pink_eraser_tray`

"Is the pink eraser in the tray?", from the 110 human-scored pink eraser trials into the tray (FiftyOne
`xlerobot_trials`: runs.csv verdicts reconciled with the score sheets); unlabelled (32) and discarded (7) runs left out.

- Kept 99 trials (44 successes, 55 failures); skipped 6 failures tagged `tipped_container` / `dropped_item` (the item
  may have ended in a tipped tray) and 5 successes without a clear grasp and release in the gripper trace.
- Labels by the active arm's gripper (percent: ~2 at rest, ~27 open, ~5 holding, ~14 at release): before the grasp
  easy negative (1,118 frames), grasp + 0.3 s to release - 0.2 s hard negative (1,752: eraser in the gripper, often
  over the tray), release + 0.7 s to the end positive (2,605), failures negative throughout (4,292, at most 80 per
  trial). 9,767 frames, 368 MB.
- Cameras: head cropped to the tray and the right zone (top 110, left 220, 340 x 340 of 640 x 480; `zones.yaml`),
  right wrist; both 128 x 128, stored as images. Scenes: bucket left 52 trials, bucket centered 27, no bucket 20.
  Active arm: left 63, right 36 (left-zone runs place into the left half; with the bucket there the eraser can be
  hidden behind it in the head crop: add the left wrist camera if positives there score badly).
- Split: every 5th success and failure is `val` (8 successes, 11 failures, 1,929 frames), the rest `train`.
- Checked by eye on the contact sheet (8 random frames per kind, head crop above right wrist): labels match what
  the cameras show.

## Training (ready, not run)

```bash
cd final-project/hil-serl/xlerobot-butler # or main checkout once merged

# train split, GPU free; -> final-project/runs/reward_pink_eraser_tray_train
training/hil_serl/train_reward_classifier.sh ~/anaconda3/envs/lerobot/bin/python training/hil_serl/eval_reward_classifier.py ../../runs/reward_pink_eraser_tray_train

# every episode, once val holds -> runs/reward_pink_eraser_tray
ALL=1 training/hil_serl/train_reward_classifier.sh
```

5,000 steps at batch 32. Measured on CPU (smoke runs in the job tmp): 0.10s per step with 8 loader workers, so about 9 min on CPU alone (`--reward_model.device=cpu`, `FORCE=1` to skip GPU check); on the GPU a few minutes and a few GB. 2.4M trainable of 7.3M parameters.

The backbone `helper2424/resnet10` is already in the HF cache (downloaded by the smoke run; download only, nothing uploaded; it loads with `trust_remote_code`, i.e. its own model code). Logs to trackio project `xlerobot`.

What to look for in the eval: hard negatives above 95% at chosen threshold (an RL policy will hover the eraser over the tray if those score as done), failures never firing, positives above 90%.

## LeRobot's HIL-SERL (clone 0.7.1; the Jetson's 0.7.0 has the same `rl/` code)

- **Environment** (`rl/gym_manipulator.py`): `RobotEnv` wraps a LeRobot `Robot`.
  - Observation: joint positions (`agent_pos`) and camera images.
  - Action: an end-effector delta (x, y, z in [-1, 1], scaled by `end_effector_step_sizes`) plus a gripper command (0 close, 1 stay, 2 open).
  - Processor steps turn it into joint targets:
    - `EEReferenceAndDelta`
    - `EEBoundsAndSafety` (`end_effector_bounds` box)
    - `InverseKinematicsRLStep` (placo, `RobotKinematics(urdf_path, target_frame_name, joint_names)`) - `GripperVelocityToJoint`
  - On the observation side,
    - `ImageCropResizeProcessorStep` (`crop_params_dict` top, left, height, width; `resize_size`)
    - `TimeLimit` (`control_time_s`)
    - `GripperPenalty`
    - `RewardClassifierProcessorStep` (`pretrained_path`, `success_threshold`)
- **Resets**: `reset_follower_position` to `fixed_reset_joint_positions`, then wait `reset_time_s` while a person re-places the objects; `terminate_on_success` ends an episode at the classifier's "done".
- **Interventions**: LeRobot takes teleop events from a gamepad (upper right trigger) or keyboard (space takes over / gives back, `s` success, `esc` failure). **We have no gamepad (user, Dec 25)**: takeovers come from the leader arms through `leader_ee.py` (DAgger keys in the terminal), with no gamepad fallback. The guide describes an SO-101 leader "leader" mode, but in 0.7.x the intervention path takes end-effector deltas plus those events, which only the gamepad and keyboard teleoperators provide; our `lerobot_teleoperator_xlerobot_leader` has no events.
- **Reward classifier** (`rewards/classifier`, type `reward_classifier`): frozen pretrained backbone (HF `AutoModel`, ResNet-10), per camera a spatial embedding, then a small head; BCE on `next.reward`; done = sigmoid above `success_threshold`. `input_features` must be listed in the config. Trained with `lerobot-train --reward_model...`.
- **Actor / learner** (`rl/actor.py`, `rl/learner.py`): same `train_config.json`, gRPC between them; SAC (`rl/algorithms/sac`) with a `gaussian_actor` policy; offline demos and online transitions mixed (`data_sources`); key settings `temperature_init`, `policy_parameters_push_frequency`, `storage_device`.
- **Assumes one SO-100/101 arm**: `env.robot.bus.motors` (one bus), one URDF target frame, a 4-D action, one follower reset, `lerobot-find-joint-limits` for one arm. **Missing here**: the `hilserl` extra (placo, grpcio) isn't installed in the lerobot env; install it in a separate env so the live one stays as it is.

## Design: first tasks

- **First (right arm)**: pink eraser from the right zone around right 5 B into the tray's right half, glue stick in the left half as in the demo; ~8 s, inside HIL-SERL's 5-10 s sweet spot; reward = the classifier (until it's trained and copied to the robot: the s / f keys). **Second (left arm, not yet)**: glue stick around left 7 C into the empty tray's left half.
- **Robot**: one arm of `xlerobot_2wheels` on the direct buses (as `record_real.sh` / `dagger_real.sh`), other arm held at its pose at connect, wheels stopped; head + that arm's wrist camera (128 px crops: head on the tray and the arm's zone, wrist full frame). No ROS stack: no lidar or ZED arm stop; operator and the bank switch are the stop.
- **Resets**: env moves arm to the rest pose (`fixed_reset_joint_positions`, the demos' rest in view units); person re-places the item within +-2 cm of its spot in a random orientation (A / B / C); `reset_time_s` 8.
- **Offline buffer**: our no-bucket demos converted to end-effector actions by FK on the recorded joints (no new demos needed to start).
- **Hand-off with SmolVLA**: first as its own skill for that zone, A/B against the SmolVLA skill at the same layouts; later, if it wins on the grasp only, SmolVLA approaches and the RL policy takes the last centimetres.
- **Robot time**: 1-2.5 h of online training per task with resets every ~15 s (the paper's range), plus dry run.

## Conventions (arms.py; checked by the tests and against the demos)

- **Joints**: the view reports LeRobot's SO-101 names (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper` last), the names LeRobot's HIL-SERL passes to placo as URDF joint names. Units: URDF joint degrees, `urdf_deg = sign * lerobot_deg + degrees(offset)` per joint, signs and offsets from the twin bridge (`xlerobot-ros2 xlerobot_hardware/config/twin_bridge.yaml`; a test compares them). LeRobot degrees are the calibrated `use_degrees=true` values of every demo, model and DAgger session.
- **Gripper**: closure in percent, `30 - LeRobot percent` (0..30): LeRobot's discrete gripper step assumes position rises on closing (SO-100), ours rises on opening (~2 closed, ~27 open). `max_gripper_pos = 30`: command 0 (close) -> 0 %, 2 (open) -> 30 % (the demos' opening).
- **End-effector frame**: `<side>_arm_base`, origin at arm's mount (URDF `Base` / `Base_2`), axes parallel to the robot's `base_link` (x forward, y left, z up), metres; tool point `gripper_frame_link` between fingertips, 2 cm back from the tips (the twin's gripper site). Checked on 19 no-bucket demos per arm: the tool point at every grasp is at z = 0 +- 1 cm (the table, ~3 cm below the mounts with the fingertips ~2 cm lower), left-arm grasps at y +1..+10 cm, right-arm grasps at y -13..-1 cm, releases toward the robot's centre; rest at (18, 0, 4-5) cm.
- **Action** (env and teleop): `delta_x/y/z` in [-1, 1] times `end_effector_step_sizes` (0.01 m) per control cycle (10 Hz) in that frame, added to the last IK solution (LeRobot's `EEReferenceAndDelta`, `use_latched_reference=False`); gripper 0 / 1 / 2. Leader takeover: `clip((tool(leader) - tool(follower)) / step, -1, 1)` per axis, both tool points by FK through the follower's mapping and URDF (absolute tracking: the follower closes on the leader at <= 1 cm per axis per cycle, no drift); gripper from the leader's percent (< 10 close, > 18 open, else stay). A test runs this action through LeRobot's own MapDelta / EEReferenceAndDelta / EEBoundsAndSafety / GripperVelocityToJoint / InverseKinematicsRLStep with numpy kinematics in place of placo: the follower lands within 1.5 mm of the leader's point, and "close" ends at LeRobot percent 0.
- **Bounds** (metres, arm base frame; from the tool point over every 3rd frame of those demos, 1st-99th percentile plus 2 cm, floor = lowest grasp minus 3 mm): right x 0.16-0.42, y -0.15-0.12, z -0.011-0.14; left x 0.16-0.41, y -0.11-0.13, z -0.008-0.15. Each covers its zone, its tray half and the rest pose; in `base_link` the two boxes stay >= 5.7 cm apart across the centre (a test). The floor is a guess at table contact: check it on Friday's jog.
- **Step limits**: `max_command_step_deg` 8: each command moves the arm from its measured position toward the env's target by one common fraction, no joint more than 8 deg (`arms.scale_step`; gripper exempt; since Dec 26, see "Jog crash"), then `xlerobot_2wheels`' `max_relative_target` 15 (DAgger's MAX_STEP), which this keeps from triggering; the env's own `EEBoundsAndSafety` caps tool jumps at 5 cm (and raises).

## Keys (leader_ee.py, the DAgger layout; terminal, no desktop)

| Key | Effect |
| --- | --- |
| space | policy -> PAUSED: robot holds, leader driven to the follower's pose (2 s) and holds; PAUSED -> policy (leader limp) |
| tab | PAUSED -> TAKEOVER after the 15 deg guard (`dagger_rollout.leader_gap`; one more leader move, then refused); TAKEOVER -> PAUSED (leader holds) |
| s / f / r | episode end: success / failure / rerecord (back to policy, leader limp) |

PAUSED and TAKEOVER report `is_intervention`, so the env takes our action (zero delta while paused: the robot holds).

An episode that ends without a key (the time limit, the detector's success) ends a pause or takeover too (Dec 26):
no env poll for `episode_gap_s` (2 s; the env's reset takes >= `reset_time_s`) -> policy, leader limp, as after
s / f / r. Before, the next episode started in TAKEOVER with the arm at rest and the leader elsewhere, and the arm
closed on the leader (1 cm per step, no guard). For the jog, `--env.processor.reset.control_time_s=180` (3 min).

## Friday dry run (first time on the robot; no learning, no recording, no keyboard jogging)

Separate env on Jetson first (`setup_hil_env.sh jetson`; check placo has an aarch64 wheel), then `pytest training/hil_serl/tests` there (the placo cases run too). Robot: docked at the bench, driver / runner / nav stopped (direct buses, as DAgger), head at tidy v2, both arms at rest, servo voltage checked, leaders plugged in (check the lidar's port before the next drive).

1. `python3 training/hil_serl/run_hil.py gym_manipulator --config_path=training/hil_serl/configs/env_right_pink_eraser.json` (`mode` null: the robot stays still unless taken over). The env's reset moves the arm to the rest pose.
2. space: leader driven to the follower; tab: takeover. Jog the tool point slowly to each face of the box (front, back, left, right, top, floor): the follower stops at the faces; at the floor the fingertips must not press the table (else raise z_min). Gripper: close and open the leader's.
3. Guard: tab with the leader held well away (> 15 deg): expect "TAKEOVER NOT STARTED", then a normal takeover.
4. s, f, r once each: the arm resets to rest each time. Fast leader moves: the follower lags (8 deg / command), no snap.
5. Ctrl-C: the arm glides back to its pose at connect before torque goes off. Then the same for the left arm config. About 1 h with both arms.

## What's left after phase 2

| Item | Time |
| --- | --- |
| Separate env on the workstation and the Jetson; placo test cases | 0.5 h (placo on aarch64: unknown) |
| Friday dry run (above) | 1 h on the robot |
| Train and evaluate the reward classifier, pick the threshold | 0.5 h |
| Offline buffer: our demos -> 10 Hz end-effector actions by FK (`delta = d tool / step`, clipped) | 0.5 day |
| Train config (SAC, gaussian_actor, head crop + wrist 128 px + joints), learner on the 5090, actor on the Jetson (gRPC over Wi-Fi) | 0.5 day |
| First online run (right arm, pink eraser) with resets every ~15 s | 1 day (1-2.5 h of it online) |
| Into the skill runner as a session + trials against SmolVLA | 1 day |

## Phase 3 (Dec 25 night)

### Detector v2: `local/reward_pink_eraser_tray_v2`, `runs/reward_pink_eraser_tray_v2_train`

- **Data**: 118 trials (FiftyOne `xlerobot_trials`, now 557 episodes: rounds 6-7 added, no bucket, many with the glue stick in the tray): `val` = v1's 19 exactly (8 s, 11 f; `labels/val_split_v1.csv`), `r7` = round 7's 11 pink trials held out (P1-P8, D1-D3: 4 s, 7 f; Monday's scene), `train` 88 (37 s, 51 f). 11,402 frames: 2,727 positives, 1,952 hard negatives, 1,311 easy, 5,412 failure negatives. Same cameras and crops as v1.
- **Label fix (also in the gate)**: round 7's DAgger runs start open, close on nothing while lifting off rest (tool z 4-11 cm) and reopen at ~2.5 s; the gripper-only phases called that the grasp and the release, so its positives started ~15 s early and the gate opened in 7 of 7 r7 failures. Now a grasp counts only with the tool point at the table (x > 0.23 m, z < 0.025 m in the arm frame) and the release away from rest (x > 0.23 m) (`reward_gate.tool_masks`; v1's trials: 1 release moved < 1 s). The first v2 run, on the early labels, is kept as `runs/reward_pink_eraser_tray_v2_train_earlylabels`.
- **Training**: 5K steps, then +4K while the last-1K loss dropped >= 2 % (10.9, 3.1, 3.6 %), stopped at 17K (-2.6 %); ~65 steps/s on the 5090, about 5 min in all.
- **Per trial, gated** (eval logs `runs/reward_pink_eraser_tray_v2_eval_{val,r7}.log`, `..._val_at07.log`): val at 0.5 / 0.7: successes 8 / 8 fire after the release, 0 / 8 before, failures 0 / 11 (gate opened in 8); at 0.9: 6 / 8 (P3, P5 never pass 0.9), 0 / 11. r7 at 0.5 / 0.7 / 0.9: 4 / 4 after, 0 / 4 before, 0 / 7 failures (gate opened in 1). Without the gate: val GT4 (a glue-present failure) fires at 0.0 s, the gate holds it back; r7 the same as gated. v1 on r7 for comparison fires before the release in 3 / 4 successes at 0.5, 1 / 4 at 0.9; v2 in none.
- **Threshold**: 0.7 catches every held-out success with no false success in either set; **0.7 in the configs (user, Dec 26)**; 0.9 missed 2 of 8 val successes.

### Offline buffer: `local/hil_offline_right_pink_eraser`

15 episodes, 2,945 transitions at 10 Hz (90 MB): the no-bucket demos' 10 right-arm episodes, `harvest_round6_pink` (1), `harvest_round7_pink` (4). Features as the learner reads them (`rl/buffer.py`): `observation.images.head` (head crop) and `observation.images.right_wrist` at 128 x 128, `observation.state` (6 view joints), `action` (delta_x, delta_y, delta_z in [-1, 1] + gripper 0 / 1 / 2), `next.reward`, `next.done`, `complementary_info.discrete_penalty` (LeRobot's `GripperPenaltyProcessorStep`: 0 on every frame here, the recorded gripper opens gradually rather than toggling). **Rewards from the human labels** (every source episode succeeded): reward 1 and done at the release (gate, hold at the table) + 0.7 s, frames after left out. Actions replay the env's reference: it starts at the measured tool point and moves by delta x step, delta = clip((tool(recorded command) - reference) / 0.01 m); against the measured follower instead, 51 % of z saturated (the command sits 0.5-1.8 cm above the sagging arm). Now 8-13 % saturated per axis (fast moves), mean |delta| 0.2-0.3.

**Leader takeover changed the same way**: `leader_ee` tracks against `single_arm.command_reference()`, since the env adds actions to its last IK solution: since Dec 26 that's the env's last *requested* joints (its IK solution, before any step limit), not the sent command (see "Jog crash"); the guard still uses the measured pose.

### SAC config and learner smoke test

`configs/train_right_pink_eraser.json` (`make_train_config.py`): the env config + dataset (the offline buffer), policy `gaussian_actor` (head + right wrist 3 x 128 x 128 and the state in; 3-D delta out, gripper as 3 discrete actions; frozen `helper2424/resnet10`; stats per feature), SAC with `temperature_init` 0.01, learner host `meshy.local:50051`, detector at `/data/hil/reward_pink_eraser_tray_v2` on the robot. LeRobot's parser and `validate()` take it in `lerobot-hil`. Learner smoke test (workstation, localhost, no actor): loads the offline buffer (2,945 transitions), opens its gRPC port (127.0.0.1:50051 listening), starts the learner thread, waits for an actor; stopped with Ctrl-C after 1.5 min, clean exit (4.8 GB RAM). The first try ran out of GPU memory: LeRobot preallocates the buffers at capacity in float32 (100,000 x 2 images = ~39 GB); now on the CPU, online 30,000 (~11.8 GB RAM, ~50 min at 10 Hz) and offline 4,000.

### Dry run, then the first online run (robot; a person at the leader arms throughout)

Safety for both: robot docked at the bench, wheels stopped by the view, the left arm held where it was at connect (start with both arms at rest), driver / runner / nav stopped (direct buses), head at tidy v2, voltage checked, leaders plugged in (check the lidar's port before any drive), the bank switch in reach. No ROS safety layer (Decisions 2): the operator is the stop (tab takes over, Ctrl-C ends with a glide home before torque goes off).

1. **Env-only jog** (no learner, no policy: the robot stays still unless taken over), as in "Friday dry run" above: `/data/venvs/lerobot-hil/bin/python training/hil_serl/run_hil.py gym_manipulator --config_path=training/hil_serl/configs/env_right_pink_eraser.json`. Check the box faces (floor: the fingertips must not press the table), the gripper both ways, the guard (> 15 deg refused), s / f / r resets, and that the follower now closes on the leader without creeping up (command reference).
2. **Code and detector on the robot**: the branch as its own checkout there (e.g. under `/data/hil/`; never the live `butler_ws`, which builds from main), run from its root (the configs' URDF paths are relative); the detector: `rsync -a runs/reward_pink_eraser_tray_v2_train/checkpoints/last/pretrained_model/ <robot>:/data/hil/reward_pink_eraser_tray_v2/`.
   **Done Dec 26**: the worktree copied to `/data/hil/xlerobot-butler` (rsync, no `.git`), the detector to
   `/data/hil/reward_pink_eraser_tray_v2`. The ResNet-10 backbone copied into `/data/huggingface/hub` from the workstation's
   cache (`rsync -a --copy-unsafe-links`): the Jetson can't download it (httpx2 in `~/.local`: `process() takes no keyword
   arguments`, the live env's packages, left as they are), so run every HIL process with
   `HF_HOME=/data/huggingface HF_HUB_OFFLINE=1`. On the Jetson: tests 30 pass + 1 skip, placo IK 0.17 ms per solve, the
   detector 13 ms per step on its GPU.
3. **Learner** (workstation, GPU free of policy servers): `conda run -n lerobot-hil python training/hil_serl/run_hil.py learner --config_path=training/hil_serl/configs/train_right_pink_eraser.json --output_dir=../../runs/hil_right_pink_eraser --policy.actor_learner_config.learner_host=0.0.0.0` (from the worktree;
   trackio on). Listen on 0.0.0.0: the workstation resolves `meshy.local` to Tailscale / link-local IPv6 addresses, the
   Jetson to 192.168.88.44; the actor keeps `meshy.local`.
4. **Actor** (Jetson, same config, from `/data/hil/xlerobot-butler`, `HF_HOME=/data/huggingface HF_HUB_OFFLINE=1`):
   `/data/venvs/lerobot-hil/bin/python training/hil_serl/run_hil.py actor --config_path=training/hil_serl/configs/train_right_pink_eraser.json`. Policy starts acting after 100 online steps; first episodes: let it explore, take over (space, tab) when it heads off, s / f to score when the detector doesn't. Resets 12 s: the eraser back around right 5 B, glue stick in the left half.
5. Stop: Ctrl-C the actor first (arm glides home), then the learner; it saves the online buffer to its output dir.

### Jog crash (Dec 26): cause, fix, retry

**What happened**: env-only jog, takeover at rest, the leader moved forward and down toward right 5 B; three `max_relative_target` clamps on the elbow, then `EEBoundsAndSafety`: `EE jump 0.073m > 0.05m`, the process died, the arm held torque mid-air. Its last position (raw ticks through the calibration): tool point (36.7, 0.9, 8.1) cm, elbow 40 deg (nearly straight): past 5 B (34, -6.5, 0) and 7 cm to its side, at the reach limit.

**Cause** (reproduced offline, `sim_jog.py`: LeRobot's real `make_processors` / `step_env_and_process_transition`, our view and adapter, placo IK, a simulated arm with `ensure_safe_goal_position` and a servo speed limit; the leader taken over at rest, then 15 cm/s toward 5 B): three effects stacked.
1. **Runaway (hypothesis c)**: the leader's delta was measured against the *sent* command (`command_reference`, the 8 deg-limited, clamped one), which lags the env's target, while the env adds the delta to its last IK solution. The delta never reached zero: with a 20 deg/s arm the target ran up to 6.8 cm past the leader, to x 40.8 cm.
2. **Bent path**: the view clipped each joint to 8 deg on its own, from the last command. Near the folded rest a 1 cm tool step needs far more than 8 deg on some joints, so the arm's own path bent away from the target (tool 10-25 cm up, or 3.5 cm under the table in one run), and commands ran ahead of a slow arm into the 15 deg clamp (the warnings).
3. **IK flip at the reach limit (hypothesis a)**: out there the IK oscillates (elbow 87 -> 18 deg over 7 steps) and flips (to 75 deg): FK(IK) lands 5-22 cm from its own target, and the next target jumps. In sim: `EE jump 0.058m` at step 49 (20 deg/s arm, toward 5 B), `0.081m` at step 35 (toward the zone's far edge).
Not (b): the IK solution is carried every step; not (d): units and order check out (tests).

**Fix** (our code only; LeRobot unchanged): `single_arm.command_reference()` returns the env's last requested joints (its IK target), so the leader's delta reaches zero at the leader; the view's step limit scales the whole step by one fraction from the measured position (`arms.scale_step`), so the path keeps its direction and the 15 deg clamp never fires. In sim, four goals x three speed pairs (incl. the far edge, servo 12-90 deg/s): no jump, no clamp, the target never ahead of the leader, ends on it. Regression test: `tests/test_jog_crash.py` (the old behavior patched back in crashes, the fix doesn't).

**Crash safety**: `run_hil.run_guarded` wraps the entry point; on any exit (the jump check's exception, Ctrl-C, a return) each connected single-arm view glides home through its step limits, then the buses close (torque off at rest) (`tests/test_run_hil_guard.py`). "terminate called without an active exception" is the C++ runtime aborting at interpreter exit (a native `std::thread` still joinable when destroyed, SIGABRT): it comes after the Python exception has unwound, so the `finally` (glide home) runs first. A native abort in the middle of a run would skip it: the arm then holds its last goal (`xlerobot-tools/servo/arm_torque_off.py` with someone holding the arm).

**Retry**: same config and command. Move the leader slowly (<= 10 cm/s) for the first few centimetres out of the folded rest: from the fold a small tool move needs large joint moves, and a lagging arm takes a joint-space line that lifts the tool (up to ~25 cm with a very slow arm in sim). Stay inside the zone (x <= 39 cm): the IK is unstable at full reach. Keep a hand near the arm for the first takeover. **Reset pose**: a less-folded rest (elbow ~120 deg, tool ~(22, -3, 6) cm) would make the first steps easy for the IK, but the offline buffer's demos and the SmolVLA skills all start folded (start-state mismatch for SAC, and a later hand-off from SmolVLA would start folded); the code fix covers the crash, so keep the folded rest unless the retry shows trouble near it.

### What's left after phase 3

| Item | Time |
| --- | --- |
| Env-only jog on the robot (step 1) | 1 h |
| First online run (steps 2-5), watching the intervention rate fall | 1 day (1-2.5 h online) |
| Threshold: 0.7 (user, Dec 26) | done |
| Into the skill runner as a session + trials against SmolVLA | 1 day |

## Bimanual later

One arm first: LeRobot 0.7.x's HIL-SERL is single-arm (one URDF frame, a 4-D action, one follower bus), exploration
cost grows with the action size, and our failing skills are one-arm grasps (off_target 78 % of failed tidy trials).
A two-arm version needs beyond this:
- two end-effector frames and an 8-D action (two deltas + two grippers), its own env steps for both arms' IK and bounds;
- collision avoidance between the arms (today the two boxes don't overlap, so one arm at a time is safe; two moving
  arms meeting over the tray need a separation rule or a shared workspace check);
- takeover with either leader (or both): per-arm phases, the guard per arm;
- a reward detector for two-handed outcomes (tray lifted and held level, both items placed), with its own labels.

## Open questions (user)

1. First task: full pick into the tray (as designed) or the grasp only (lift the eraser 3 cm)?
2. Online runs on the direct buses without the ROS stack's safety (operator and the bank switch as the stop): OK?
3. Install the separate env (`setup_hil_env.sh`) on the workstation and the Jetson: when?
4. Classifier cameras: head crop + the arm's wrist (as configured), or add the other wrist?
5. Bounds: keep the demo-derived boxes, or tighten the first task's to the right zone around 5 B and the tray half?

## Decisions

1. **First task: the full pick**: grasp, carry, release into the tray's right half; success = the gated detector (eraser in the tray, after the release). Episodes 20 s (successful pink trials release at a median 11.8 s, 90th percentile 16.8 s), reset 12 s (the eraser back from the tray to its zone); both configs.
2. **Online runs on the direct buses, without the ROS safety layer: accepted.** Robot stays docked, single-arm view stops the base and holds the other arm, and a person stays at the leader arms for every online run.
3. **Separate env installed on both machines:** workstation conda `lerobot-hil` (clone of `lerobot` + the extras, 7.8 GB); Jetson `/data/venvs/lerobot-hil` (555 MB on /data, the eMMC root had 11 GB free; method in `setup_hil_env.sh`; tests 29 + 1 skipped for a missing xlerobot-ros2 checkout in the test copy). The live envs (workstation `lerobot`, the Jetson's system Python) are unchanged. Input device: the leader arms (no gamepad).
4. **Bimanual later: not blocked.** The single-arm view is a wrapper, not a change to robot or the data; a two-arm task needs a two-arm view (two end-effector frames, an 8-D action, collision bounds between the arms, either leader taking over) and a new policy (action size changes), but the reward detector pattern, release gate, leader takeover and env tooling carry over, and the single-arm runs' scored transitions stay usable as offline data. Per-arm policies also fit tasks where each arm works its own zone.
5. **Bounds: keep the demo-derived boxes** (padded 2 cm, 5.7 cm between the arms).
6. **Detector cameras: the head crop + the right wrist** (as configured); left wrist joins once two-arm work starts. The left-arm glue config's own detector would use its arm's wrist (left).
7. **Detector threshold 0.7** (user): every held-out success on both sets after the release, no false success; set in `configs/env_right_pink_eraser.json`, train config regenerated (`make_train_config.py`).
