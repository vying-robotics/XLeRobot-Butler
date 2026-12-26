"""Offline data for the HIL-SERL learner (SAC): right-arm pink eraser successes as env transitions at 10 Hz, CPU.

Sources (all human-verified successes):
    no-bucket pink eraser demos (local/xlerobot_tidy_nobucket_pink, right-arm episodes only)
    and scored pink successes harvested on live demo's scene (harvest_round6_pink, harvest_round7_pink).
    The learner reads it with make_dataset + ReplayBuffer.from_lerobot_dataset (rl/learner.py, rl/buffer.py):
        per frame the policy's input features, action, next.reward, next.done, complementary_info.*.
Per frame, as env and our leader takeover produce them online (gym_manipulator, leader_ee.py, arms.py):
    observation.state             right arm in view units (shoulder_pan ... wrist_roll URDF degrees, gripper closure %)
    observation.images.head       head camera cropped (top, left, height, width = 110, 220, 340, 340), 128 x 128
    observation.images.right_wrist  right wrist camera, 128 x 128
    action                        delta_x, delta_y, delta_z in [-1, 1] (end-effector step 0.01 m, arm base frame) and
                                  gripper 0 close / 1 stay / 2 open, as env would apply them:
                                    env's reference starts at measured tool point and moves by delta * step each frame;
                                  delta = clip((tool(recorded command) - reference) / step)
                                  (leader's joints in demos, the policy's in harvests),
                                  gripper from the command as leader_ee.ee_action.
                                  Not against measured follower:
                                    under load it sits 0.5-1.8 cm below the command,
                                    which would bias every delta upward (51 % of z saturated)
    complementary_info.discrete_penalty  LeRobot's GripperPenaltyProcessorStep (-0.02 on a gripper toggle) on the
                                  closure target LeRobot's discrete gripper step would set
    next.reward, next.done        human labels: every source episode succeeded, so episode ends with reward 1 and
                                  done at success frame,
                                  release (reward_gate.release_frame on  follower's gripper, hold at the table)
                                    + 0.7 s as the detector's positives start; 0 before.
                                  Frames after are left out, as an online episode ends there (terminate_on_success).
    Subsampled from 30 to 10 fps (every 3rd frame), the env's control rate.

    P=~/anaconda3/envs/lerobot-hil/bin/python
    $P training/hil_serl/build_offline_buffer.py --dry        # counts only
    $P training/hil_serl/build_offline_buffer.py              # -> ~/.cache/huggingface/lerobot/local/hil_offline_right_pink_eraser
"""
import argparse
from collections import Counter
import csv
import glob
import json
from pathlib import Path
import shutil
import time

from arms import ARMS, MOTORS, TARGET_FRAME, to_urdf
from build_reward_dataset import frames, L
from kinematics_np import NumpyKinematics
from leader_ee import ee_action
import numpy as np
import pandas as pd
from reward_gate import release_frame, tool_masks

HERE = Path(__file__).parent
SOURCES = ("xlerobot_tidy_nobucket_pink", "harvest_round6_pink", "harvest_round7_pink")
SRC_FPS, STRIDE = 30, 3                      # recordings at 30 fps, env at 10 Hz
SETTLE = round(0.7 * SRC_FPS)                # release -> success frame, as the detector's positives
STEP = {"x": 0.01, "y": 0.01, "z": 0.01}     # env end_effector_step_sizes (configs/env_right_pink_eraser.json)
MAX_GRIPPER = 30.0
TASK = "Put the pink eraser in the tray"


def episodes(rec: str) -> tuple[dict, list[str], list[str]]:
    info = json.loads((L / rec / "meta" / "info.json").read_text())
    files = sorted(glob.glob(str(L / rec / "data" / "**" / "*.parquet"), recursive=True))
    df = pd.concat(pd.read_parquet(f, columns=["episode_index", "frame_index", "observation.state", "action"])
                   for f in files)
    eps = {int(ep): (np.stack(g.sort_values("frame_index")["observation.state"].values),
                     np.stack(g.sort_values("frame_index")["action"].values)) for ep, g in df.groupby("episode_index")}
    return eps, info["features"]["observation.state"]["names"], info["features"]["action"]["names"]


def tool(arm, kin, keys: dict[str, float]) -> np.ndarray:
    v = to_urdf(arm, keys)
    return kin.forward_kinematics(np.array([v[f"{m}.pos"] for m in MOTORS]))[:3, 3]


def closure_target(closure: float, command: float) -> float:
    """Closure LeRobot's GripperVelocityToJoint (discrete, speed 1, clip 0..max) sets for command 0 / 1 / 2."""
    return float(np.clip(closure - (command - 1) * MAX_GRIPPER, 0.0, MAX_GRIPPER))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-id", default="local/hil_offline_right_pink_eraser")
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.processor import TransitionKey
    from lerobot.processor.converters import create_transition
    from lerobot.processor.hil_processor import GripperPenaltyProcessorStep
    import torch

    arm = ARMS["right"]
    kin = NumpyKinematics(str(arm.urdf_path), TARGET_FRAME, list(MOTORS))
    penalty = GripperPenaltyProcessorStep(penalty=-0.02, max_gripper_pos=MAX_GRIPPER)
    name = args.repo_id.split("/", 1)[1]
    ds = None
    if not args.dry:
        if (L / name).exists():
            shutil.rmtree(L / name)   # rebuilt from sources each time; nothing else writes here
        img = {"dtype": "image", "shape": (128, 128, 3), "names": ["height", "width", "channels"]}
        ds = LeRobotDataset.create(args.repo_id, SRC_FPS // STRIDE, root=L / name, robot_type="xlerobot_single_arm",
                                   use_videos=False, image_writer_threads=8, features={
                                       "observation.images.head": img, "observation.images.right_wrist": img,
                                       "observation.state": {"dtype": "float32", "shape": (6,), "names": list(MOTORS)},
                                       "action": {"dtype": "float32", "shape": (4,),
                                                  "names": ["delta_x", "delta_y", "delta_z", "gripper"]},
                                       "next.reward": {"dtype": "float32", "shape": (1,), "names": None},
                                       "next.done": {"dtype": "bool", "shape": (1,), "names": None},
                                       "complementary_info.discrete_penalty": {"dtype": "float32", "shape": (1,),
                                                                              "names": ["discrete_penalty"]}})
    manifest, skipped, actions, start = [], Counter(), [], time.monotonic()
    for rec in SOURCES:
        eps, s_names, a_names = episodes(rec)
        meta = LeRobotDatasetMetadata(f"local/{rec}", root=L / rec)
        for ep, (st, act) in sorted(eps.items()):
            right = np.abs(np.diff(st[:, 6:11], axis=0)).sum() > np.abs(np.diff(st[:, 0:5], axis=0)).sum()
            if not right:
                skipped[f"{rec}: left-arm episode"] += 1
                continue

            r = release_frame(st[:, 11], fps=SRC_FPS, masks=tool_masks(st, "right"))
            if r is None:
                skipped[f"{rec}: no release in the gripper trace"] += 1
                continue

            success = min(r + SETTLE, len(st) - 1)
            idx = list(range(0, success, STRIDE)) + [success]
            rows, reference = [], None
            for i in idx:
                follower = {k: float(v) for k, v in zip(s_names, st[i]) if k.startswith(arm.prefix)}
                leader = {k: float(v) for k, v in zip(a_names, act[i]) if k.startswith(arm.prefix)}
                if reference is None:
                    reference = tool(arm, kin, follower)   # the env's first reference: the measured pose at reset
                d = (tool(arm, kin, leader) - reference) / np.array([STEP[c] for c in "xyz"])
                a = ee_action(arm, kin, leader, leader, STEP)   # the gripper command (deltas replaced below)
                a.update(zip(("delta_x", "delta_y", "delta_z"), (float(v) for v in np.clip(d, -1.0, 1.0))))
                reference = reference + np.array([a["delta_x"], a["delta_y"], a["delta_z"]]) * np.array(
                    [STEP[c] for c in "xyz"])
                view = to_urdf(arm, follower)
                q = [view[f"{m}.pos"] for m in MOTORS]
                target = torch.tensor(q[:5] + [closure_target(view["gripper.pos"], a["gripper"])])
                pen = penalty(create_transition(action=target, complementary_data={"raw_joint_positions": view}))
                rows.append((i, q, [a["delta_x"], a["delta_y"], a["delta_z"], a["gripper"]],
                             float(pen[TransitionKey.COMPLEMENTARY_DATA]["discrete_penalty"])))

            actions += [x[2] for x in rows]
            manifest.append({"offline_episode": len(manifest), "source": rec, "source_episode": ep,
                             "frames": len(rows), "release_s": f"{r / SRC_FPS:.2f}",
                             "success_s": f"{success / SRC_FPS:.2f}",
                             "penalized": sum(x[3] != 0 for x in rows)})
            if ds is None:
                continue
            imgs = frames(meta, L / rec, ep, [x[0] for x in rows], (110, 220, 340, 340), 128)
            for j, (_, q, a, pen) in enumerate(rows):
                last = j == len(rows) - 1
                ds.add_frame({"observation.images.head": imgs["observation.images.head"][j],
                              "observation.images.right_wrist": imgs["observation.images.right_wrist"][j],
                              "observation.state": np.array(q, np.float32), "action": np.array(a, np.float32),
                              "next.reward": np.array([1.0 if last else 0.0], np.float32),
                              "next.done": np.array([last]), "complementary_info.discrete_penalty":
                              np.array([pen], np.float32), "task": TASK})

            ds.save_episode()
    if ds is not None:
        ds.finalize()
    mpath = HERE / "labels" / f"{name}_manifest.csv"
    with open(mpath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)

    a = np.array(actions)
    sat = (np.abs(a[:, :3]) >= 0.999).mean(0) * 100
    print(f"{len(manifest)} episodes, {len(a)} transitions at {SRC_FPS // STRIDE} Hz ({dict(Counter(m['source'] for m in manifest))}); "
          f"skipped {dict(skipped)}")
    print(f"actions: delta mean |x y z| {np.round(np.abs(a[:, :3]).mean(0), 2)}, saturated at +-1 {np.round(sat, 0)} %; "
          f"gripper commands {dict(Counter(a[:, 3].astype(int)))}; penalized frames "
          f"{sum(m['penalized'] for m in manifest)}")
    print(("dry run, nothing written; " if ds is None else f"dataset {L / name}; ") + f"manifest {mpath} "
          f"({time.monotonic() - start:.0f} s)")


if __name__ == "__main__":
    main()
