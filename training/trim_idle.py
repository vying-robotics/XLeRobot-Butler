#!/usr/bin/env python3
"""Copy a LeRobot dataset with each episode's idle stretches at rest trimmed off

Keeps PRE_S before arms first move (any arm joint more than THRESH_DEG from its starting value)
    to POST_S after last moment they're moving (any joint more than THRESH_DEG from its final value)
Long waits at rest teach a policy to sit still.
Scripted sim demos end with ~2 s still, so POST_S matches.
Videos are decoded and re-encoded.

    python training/trim_idle.py local/xlerobot_bucket_tray local/xlerobot_bucket_tray_trimmed
    python training/trim_idle.py <src> <dst> --window EP:FIRST-[LAST] keeps frame range of an episode
         e.g. --window 10:405-     # episode 10: keep frames 405 to the end instead
        (e.g. only successful retry of a trial, for flywheel); LAST omitted = episode end.
"""

import argparse
import shutil

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import HF_LEROBOT_HOME

PRE_S, POST_S, THRESH_DEG = 1.0, 2.0, 3.0
ARM = slice(0, 12)  # 12 arm joints in observation.state (gripper 0-100 counts as degrees here)


def active_window(state: np.ndarray, fps: int) -> tuple[int, int]:
    """First and last frame to keep"""
    arms = state[:, ARM]
    moved = np.where(np.abs(arms - arms[0]).max(axis=1) > THRESH_DEG)[0]
    settled = np.where(np.abs(arms - arms[-1]).max(axis=1) > THRESH_DEG)[0]
    if len(moved) == 0:
        return 0, len(arms) - 1
    first = max(0, moved[0] - round(PRE_S * fps))
    last = min(len(arms) - 1, (settled[-1] if len(settled) else len(arms) - 1) + round(POST_S * fps))
    return first, last


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source")
    parser.add_argument("target")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--window", action="append", default=[], help="EP:FIRST-[LAST] frames to keep instead")
    args = parser.parse_args()
    windows = {}
    for w in args.window:
        ep, rng = w.split(":")
        first, last = rng.split("-")
        windows[int(ep)] = (int(first), int(last) if last else None)

    src = LeRobotDataset(args.source)
    root = HF_LEROBOT_HOME / args.target
    if args.overwrite and root.exists():
        shutil.rmtree(root)
    dst = LeRobotDataset.create(args.target, fps=src.fps, features=src.meta.features, root=root,
                                robot_type=src.meta.robot_type, use_videos=True, image_writer_threads=4)
    cams = [k for k, f in src.meta.features.items() if f["dtype"] == "video"]
    skip = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
    kept = total = 0

    for ep in range(src.num_episodes):
        lo, hi = int(src.meta.episodes[ep]["dataset_from_index"]), int(src.meta.episodes[ep]["dataset_to_index"])
        state = np.stack([src.hf_dataset[i]["observation.state"] for i in range(lo, hi)]).astype(float)
        first, last = active_window(state, src.fps)
        if ep in windows:
            first, last = windows[ep][0], hi - lo - 1 if windows[ep][1] is None else windows[ep][1]

        for i in range(lo + first, lo + last + 1):
            item = src[i]
            frame = {k: (item[k].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8) if k in cams else item[k].numpy()
                     for k in src.meta.features if k not in skip}
            frame["task"] = item["task"]
            dst.add_frame(frame)
        
        dst.save_episode()
        kept += last - first + 1
        total += hi - lo
        print(f"episode {ep}: kept frames {first}-{last} of {hi - lo} ({(last - first + 1) / src.fps:.1f} s)", flush=True)
    
    dst.finalize()
    print(f"{src.num_episodes} episodes, kept {kept} of {total} frames ({100 * kept / total:.0f} %) -> {root}")


if __name__ == "__main__":
    main()
