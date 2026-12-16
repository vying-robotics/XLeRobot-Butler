"""Harvest skill-runner recordings for the data flywheel: outcome labels in, failures out.

Each input is a dataset the skill runner recorded (rollout_flywheel_..., one per runner session),
with its runs.csv beside meta/ (one row per run: outcome, outcome_source, episode). 

For every input:
    1. Adds LeRobot's standard per-frame labels (lerobot/utils/constants.py, as lerobot-eval writes them),
        set on each episode's last frame: 
            - next.done (true)
            - next.success (true if the run succeeded)
            - next.reward (1.0 if it succeeded, else 0.0)
    2. Keeps episodes whose run succeeded (by default only human-verified ones, outcome_source human),
        drops failed, discarded and unlabelled ones.

Then merges what's kept into one dataset for training, and writes harvest_report.csv next to it.
Sessions recorded with another video codec are re-encoded to most common codec first,
    since LeRobot merges only datasets with identical video settings.

    python training/harvest_runs.py /data/huggingface/lerobot/local/rollout_flywheel_smolvla_butler_v1_2026* \\
        --out local/harvest_butler_v1
    python training/harvest_runs.py <datasets> --out local/<name> --accept-auto     # also auto-labelled successes
    python training/harvest_runs.py <datasets> --out local/<name> --labels-only     # all episodes, labels added

Run with LeRobot's Python (workstation: ~/anaconda3/envs/lerobot/bin/python; Jetson: python3).
Output goes to $HF_LEROBOT_HOME/<out>; inputs are never modified.
"""
import argparse
import csv
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.dataset_tools import (
    add_features,
    delete_episodes,
    merge_datasets,
    reencode_dataset,
)
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import DONE, HF_LEROBOT_HOME, REWARD, SUCCESS

LABEL_FEATURES = {SUCCESS: {"dtype": "bool", "shape": (1,), "names": None},
                  DONE: {"dtype": "bool", "shape": (1,), "names": None},
                  REWARD: {"dtype": "float32", "shape": (1,), "names": None}}


def read_runs(root: Path) -> dict[int, dict]:
    """Episode index -> its runs.csv row (runs without an episode, such as refusals, are left out)."""
    path = root / "runs.csv"
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {int(r["episode"]): r for r in rows if r.get("episode", "-1").lstrip("-").isdigit() and int(r["episode"]) >= 0}


def labels_for(dataset: LeRobotDataset, runs: dict[int, dict]) -> dict:
    """add_features input: per-frame label functions, true / 1.0 only on a succeeded episode's last frame."""
    last = {ep: int(dataset.meta.episodes[ep]["length"]) - 1 for ep in range(dataset.meta.total_episodes)}
    ok = {ep for ep, r in runs.items() if r["outcome"] == "succeeded"}

    def done(row, ep, frame):
        return np.array([frame == last[ep]], dtype=bool)

    def success(row, ep, frame):
        return np.array([frame == last[ep] and ep in ok], dtype=bool)

    def reward(row, ep, frame):
        return np.array([1.0 if frame == last[ep] and ep in ok else 0.0], dtype=np.float32)
    return {SUCCESS: (success, LABEL_FEATURES[SUCCESS]), DONE: (done, LABEL_FEATURES[DONE]),
            REWARD: (reward, LABEL_FEATURES[REWARD])}


def keep_episodes(dataset: LeRobotDataset, runs: dict[int, dict], accept_auto: bool) -> tuple[list[int], dict]:
    """Episodes to keep and counts by reason."""
    counts = {"episodes": dataset.meta.total_episodes, "succeeded": 0, "failed": 0, "discarded": 0,
              "auto_only": 0, "unlabelled": 0, "kept": 0}
    keep = []
    for ep in range(dataset.meta.total_episodes):
        run = runs.get(ep)
        if run is None:
            counts["unlabelled"] += 1
            continue
        outcome = run["outcome"]
        counts[outcome if outcome in ("succeeded", "failed", "discarded") else "failed"] += 1
        if outcome != "succeeded":
            continue
        if run.get("outcome_source") != "human" and not accept_auto:
            counts["auto_only"] += 1
            continue
        keep.append(ep)
    counts["kept"] = len(keep)
    return keep, counts


def codec(dataset: LeRobotDataset) -> str:
    return dataset.meta.features[dataset.meta.video_keys[0]]["info"]["video.codec"]


def harmonize_codecs(parts: list[LeRobotDataset]) -> list[LeRobotDataset]:
    """Re-encode parts (intermediate copies) whose video codec differs from the most common one, in place."""
    target = Counter(codec(part) for part in parts).most_common(1)[0][0]
    for part in parts:
        if codec(part) != target:
            print(f"{part.root.name}: re-encoding {codec(part)} videos to {target} for the merge")
            reencode_dataset(part, rgb_encoder=RGBEncoderConfig(vcodec=target))
    return [LeRobotDataset(part.repo_id, root=part.root) for part in parts]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="+", type=Path, help="skill-runner dataset folders (each with runs.csv)")
    parser.add_argument("--out", required=True, help="output repo id, e.g. local/harvest_butler_v1")
    parser.add_argument("--accept-auto", action="store_true", help="also keep successes only the runner labelled (auto)")
    parser.add_argument("--labels-only", action="store_true", help="keep every episode, just add the labels")
    args = parser.parse_args()

    out_root = HF_LEROBOT_HOME / args.out
    if out_root.exists():
        raise SystemExit(f"{out_root} exists: choose another --out")
    work = out_root.parent / f".{out_root.name}_work"   # intermediate copies, removed at the end
    shutil.rmtree(work, ignore_errors=True)
    parts, report = [], []
    try:
        for k, root in enumerate(args.datasets):
            root = root.resolve()
            dataset = LeRobotDataset(f"local/{root.name}", root=root)
            runs = read_runs(root)
            if not runs:
                print(f"{root.name}: no runs.csv rows, skipped", file=sys.stderr)
                continue
            keep, counts = keep_episodes(dataset, runs, args.accept_auto)
            if args.labels_only:
                keep, counts["kept"] = list(range(dataset.meta.total_episodes)), dataset.meta.total_episodes
            report.append({"dataset": root.name, **counts})
            print(f"{root.name}: {counts}")
            if not keep:
                continue
            labelled = add_features(dataset, labels_for(dataset, runs), output_dir=work / f"{k}_labelled",
                                    repo_id=f"local/{root.name}_labelled")
            drop = [ep for ep in range(dataset.meta.total_episodes) if ep not in keep]
            parts.append(delete_episodes(labelled, drop, output_dir=work / f"{k}_kept", repo_id=f"local/{root.name}_kept")
                         if drop else labelled)
        if not parts:
            raise SystemExit("nothing to harvest")
        if len(parts) == 1:
            shutil.copytree(parts[0].root, out_root)
        else:
            # videos kept per source (as merge_datasets.sh):
            #   LeRobot's concatenation failed ("non monotonically increasing dts")
            #   or shifted later episodes' timestamps when a part had nothing dropped
            merge_datasets(harmonize_codecs(parts), output_repo_id=args.out, output_dir=out_root,
                           concatenate_videos=False)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    with open(out_root / "harvest_report.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(report[0]))
        w.writeheader()
        w.writerows(report)
    result = LeRobotDataset(args.out, root=out_root)
    print(f"{out_root}: {result.meta.total_episodes} episodes, {result.meta.total_frames} frames "
          f"(report: harvest_report.csv)")


if __name__ == "__main__":
    main()
