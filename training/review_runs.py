"""Bulk review of skill-runner recordings in FiftyOne: watch every camera, tag outcomes, write them back to runs.csv.

Uses FiftyOne's own LeRobotDataset v3 support (fiftyone.types.LeRobotDataset):
    one sample per episode, video referenced in place.
    Each episode gets its runs.csv row as fields (skill, outcome, outcome_source, detail, session) and as tags:
        its outcome (succeeded / failed / discarded) plus "auto" when only the runner judged it.
        start_time and run (e.g. "13:26 place_bucket") name an episode unambiguously.

    Trial notes are read as comma-separated entries: position, orientation, arm, then misc
        ("L, diag, left arm, no_grasp, shifted_container"):
            1. L / C / R is the side field
            2. Entry after it the orientation field
            3. "left arm" / "right arm" the arm field
            4. snake_case misc entries become failure-mode tags
            5. The rest stays in the note field
    no_close added: unsuccessful run whhose gripper command never drops
        
    P=~/anaconda3/envs/fiftyone/bin/python  # FiftyOne's own env (MongoDB: docker start fiftyone-mongo, done here)
    $P training/review_runs.py load ~/.cache/huggingface/lerobot/local/rollout_flywheel_smolvla_butler_v1*
    $P training/review_runs.py app          # http://localhost:5151 in a browser
    $P training/review_runs.py save         # tags -> runs.csv (outcome_source human), then harvest_runs.py

In app: filter by tag (e.g. "auto"), play an episode, then on its tags set exactly one verdict tag 
(succeeded, failed or discarded) and optionally failure-mode tags (no_grasp, tilted_item, shifted_container, ...).
"auto" can stay, save ignores it. Save rewrites a row when verdict differs from runs.csv, the row was auto,
or failure-mode tags changed. Runner's earlier verdict stays in the detail.

Review workstation copies (rsync from Jetson first): save writes runs.csv where it loaded dataset from,
so that copy becomes the reference for harvest_runs.py and training.
"""
import argparse
import csv
import glob
import json
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import fiftyone as fo
import fiftyone.types as fot
import numpy as np
import pandas as pd

NAME = "flywheel_review"
VERDICTS = ("succeeded", "failed", "discarded")
MARKERS = ("auto", "unlabelled")
SIDES = {"L": "left", "C": "center", "R": "right"}
TAG = re.compile(r"[a-z]+(_[a-z]+)+")         # failure mode entry, e.g. no_grasp
ARM = re.compile(r"(left|right|both) arms?")
# Gripper close: command falls >= DROP within WINDOW_S from >= DROP (relative: gripper opens to ~15-28, closes to ~0-2)
DROP, WINDOW_S, REFRACTORY_S = 6.0, 0.5, 1.0


def ensure_db() -> None:
    """Start the local MongoDB container if it isn't running (fiftyone-mongo, localhost only)."""
    running = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", "fiftyone-mongo"],
                             capture_output=True, text=True, check=False).stdout.strip()   # not found: "" -> start
    if running != "true":
        subprocess.run(["docker", "start", "fiftyone-mongo"], check=True, capture_output=True)


def read_runs(root: Path) -> tuple[list[dict], list[str]]:
    with open(root / "runs.csv", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader), list(reader.fieldnames or [])


def failure_tags(tags: list[str]) -> list[str]:
    return sorted(t for t in tags if t not in VERDICTS and t not in MARKERS)


def split_detail(row: dict) -> tuple[str, list[str], str]:
    """(note, failure-mode tags, runner part) of a runs.csv detail.

    Auto rows hold runner's own detail.
    Human rows read "note; tags: a, b | runner: ..." (label_run writes "note | runner: ...").
    """
    detail = row["detail"]
    if row.get("outcome_source") != "human":
        return "", [], f"runner: {row['outcome']}" + (f" ({detail})" if detail else "")
    head, sep, runner = detail.partition(" | runner: ")
    if not sep and head.startswith("runner: "):
        head, runner = "", head[len("runner: "):]
    note, _, tags = head.partition("tags: ")
    entries = [e.strip() for e in note.rstrip("; ").split(",") if e.strip()]
    note_tags = [e for e in entries if TAG.fullmatch(e)]   # snake_case note entries count as tags
    note = ", ".join(e for e in entries if not TAG.fullmatch(e))
    modes = list(dict.fromkeys([t for t in tags.split(", ") if t] + note_tags))
    return note, modes, f"runner: {runner}" if runner else ""


def placement(note: str) -> dict:
    """side, orientation, arm and remaining note from note's entries (position, orientation, arm, misc)."""
    entries = [e.strip() for e in note.split(",") if e.strip()]
    side = SIDES.get(entries[0], "") if entries else ""
    orientation = entries[1] if side and len(entries) > 1 and not ARM.fullmatch(entries[1]) else ""
    arm = next((e for e in entries if ARM.fullmatch(e)), "")
    rest = [e for e in entries[(1 if side else 0) + (1 if orientation else 0):] if e != arm]
    return {"side": side, "orientation": orientation, "arm": arm, "note": ", ".join(rest)}


def local_time(utc: str) -> str:
    """runs.csv time as local time."""
    return datetime.strptime(utc, "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC).astimezone().strftime("%Y-%m-%d %H:%M")


def gripper_closes(root: Path) -> dict[int, int]:
    """Episode index -> number of gripper closes in its commands (either arm), from dataset's parquet files."""
    info = json.loads((root / "meta/info.json").read_text())
    grip = [i for i, n in enumerate(info["features"]["action"]["names"]) if "gripper" in n]
    w, gap = max(1, int(WINDOW_S * info["fps"])), int(REFRACTORY_S * info["fps"])
    files = sorted(glob.glob(str(root / "data/*/*.parquet")))
    
    if not files:
        return {}
    df = pd.concat(pd.read_parquet(f, columns=["episode_index", "action"]) for f in files)
    closes = {}

    for ep, g in df.groupby("episode_index"):
        act, n = np.stack(g["action"].to_numpy()), 0
        for k in grip:
            last = -gap
            for i in range(w, len(act)):
                start = act[i - w:i, k].max()
                if start >= DROP and start - act[i, k] >= DROP and act[i - 1, k] > act[i, k] and i - last >= gap:
                    n, last = n + 1, i
        closes[int(ep)] = n
    return closes


def tag_no_close(dataset, root: Path) -> list[str]:
    """Add no_close to unsuccessful runs whose gripper never closed, never removes tags."""
    closes, tagged = gripper_closes(root), []
    for sample in dataset.match(fo.ViewField("session") == root.name):
        if closes.get(sample.episode_index) == 0 and "succeeded" not in sample.tags and "no_close" not in sample.tags:
            sample.tags = sample.tags + ["no_close"]
            sample.save()
            tagged.append(sample["run"] or str(sample.episode_index))
    return tagged


def name_runs(dataset, root: Path, runs: dict[int, dict]) -> None:
    """Set start_time, run, side, orientation, arm, and note on a session's episodes from runs.csv. Tags untouched."""
    for sample in dataset.match(fo.ViewField("session") == root.name):
        run = runs.get(sample.episode_index)
        if run is not None:
            sample["start_time"] = local_time(run["time"])
            sample["run"] = f"{sample['start_time'][-5:]} {run['skill']}"
            for key, value in placement(split_detail(run)[0]).items():
                sample[key] = value
            sample.save()


def load(paths: list[Path], name: str) -> None:
    dataset = fo.load_dataset(name) if fo.dataset_exists(name) else fo.Dataset(name, persistent=True)
    loaded = set(dataset.distinct("session")) if "session" in dataset.get_field_schema() else set()
    for root in (p.resolve() for p in paths):
        if not (root / "runs.csv").exists():
            print(f"{root.name}: no runs.csv, skipped")
            continue
        rows, _ = read_runs(root)
        runs = {int(r["episode"]): r for r in rows if r["episode"].lstrip("-").isdigit() and int(r["episode"]) >= 0}
        if root.name in loaded:
            name_runs(dataset, root, runs)
            tagged = tag_no_close(dataset, root)
            print(f"{root.name}: already loaded, start_time, run, side, orientation, arm, and note refreshed"
                  + (f"; no_close added: {', '.join(tagged)}" if tagged else ""))
            continue
        ids = dataset.add_dir(dataset_dir=str(root), dataset_type=fot.LeRobotDataset)
        for sample in dataset.select(ids):
            run = runs.get(sample.episode_index)
            sample["session"], sample["source_root"] = root.name, str(root)
            if run is None:
                sample["outcome"], sample.tags = "", ["unlabelled"]
            else:
                sample["skill"], sample["outcome"] = run["skill"], run["outcome"]
                sample["outcome_source"], sample["detail"] = run.get("outcome_source", ""), run["detail"]
                sample.tags = ([run["outcome"]] + (["auto"] if run.get("outcome_source") != "human" else [])
                               + split_detail(run)[1])
            sample.save()
        name_runs(dataset, root, runs)
        tagged = tag_no_close(dataset, root)
        print(f"{root.name}: {len(ids)} episodes ({sum(1 for e in runs if e < len(ids))} with runs.csv rows)")
        if tagged:
            print(f"  no_close added: {', '.join(tagged)}")
    print(f"{name}: {len(dataset)} episodes; tag counts {dataset.count_sample_tags()}")


def save(name: str) -> None:
    dataset = fo.load_dataset(name)
    changed, conflicts = 0, []
    for root_str in dataset.distinct("source_root"):
        root = Path(root_str)
        rows, fields = read_runs(root)
        by_episode = {int(r["episode"]): r for r in rows if r["episode"].lstrip("-").isdigit() and int(r["episode"]) >= 0}
        dirty = False
        for sample in dataset.match(fo.ViewField("source_root") == root_str):
            verdict = [t for t in sample.tags if t in VERDICTS]
            modes = failure_tags(sample.tags)
            row = by_episode.get(sample.episode_index)
            if row is None:
                continue
            if len(verdict) != 1:
                conflicts.append(f"{root.name} episode {sample.episode_index}: tags {sample.tags}")
                continue
            note, old_modes, runner = split_detail(row)
            if verdict[0] == row["outcome"] and row.get("outcome_source") == "human" and sorted(old_modes) == modes:
                continue
            head = "; ".join(p for p in (note, f"tags: {', '.join(modes)}" if modes else "") if p)
            row.update(outcome=verdict[0], outcome_source="human",
                       detail=" | ".join(p for p in (head, runner) if p))
            dirty, changed = True, changed + 1
        if dirty:
            with open(root / "runs.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)
    print(f"{changed} runs.csv rows updated")
    for c in conflicts:
        print(f"skipped (needs exactly one of {', '.join(VERDICTS)}): {c}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_load = sub.add_parser("load", help="add skill-runner datasets (folders with runs.csv) to the review dataset")
    p_load.add_argument("datasets", nargs="+", type=Path)
    sub.add_parser("app", help="open the review app on http://localhost:5151")
    sub.add_parser("save", help="write verdict and failure-mode tags back to runs.csv")
    for p in sub.choices.values():
        p.add_argument("--name", default=NAME, help=f"FiftyOne dataset name (default {NAME})")
    args = parser.parse_args()
    ensure_db()
    if args.cmd == "load":
        load(args.datasets, args.name)
    elif args.cmd == "app":
        session = fo.launch_app(fo.load_dataset(args.name), address="127.0.0.1", port=5151)
        print("review app: http://localhost:5151 (Ctrl-C to close)")
        session.wait(-1)
    else:
        save(args.name)


if __name__ == "__main__":
    main()
