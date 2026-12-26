"""Build a reward-classifier dataset (is item in the tray?) from human-scored skill-runner trials, CPU only.

Labels from export_trial_labels.py (FiftyOne xlerobot_trials: runs.csv verdicts reconciled with score sheets);
    frames from rollout_flywheel_* recordings in the workstation LeRobot cache (read only).
    Per trial episode the active arm's gripper trace (percent: ~2 at rest, ~27 open, ~5 holding the item, ~14 at release)
    gives grasp and release, so frames are labelled by phase:
        (grasp counts only with the tool point down at the table, the release away from rest: phases, reward_gate.tool_masks)

        success  before the grasp                  easy negative (item on table)
                 grasp + 0.3 s .. release - 0.2 s  hard negative (item in gripper, carried toward / over the tray)
                 release + 0.7 s .. end            positive (item in tray, arm returning, then at rest)

        failure  whole episode, sampled            negative (item never ends in the tray);
                                                   tags tipped_container / dropped_item left out: end state is ambiguous
    Successes without a clear grasp and release in the trace are skipped (counted in the report).

Images:
    head camera cropped to tray and the right zone (top, left, height, width = 110, 220, 340, 340 of 640 x 480;
    runs/tidy_zones/zones.yaml: tray x 232-420, right zone x 435-530)
    and right wrist camera, both resized to 128 x 128 (the size LeRobot's HIL-SERL examples use).
    Stored as images (no video) for fast training.

Output:
    LeRobot dataset local/<repo id> (one episode per source trial, next.reward 0 / 1, label_kind 0 easy negative,
    1 hard negative, 2 positive, 3 failure negative; observation.state kept)
    and labels/<name>_manifest.csv (source recording and episode, outcome, scene, layout, active arm, grasp/release times,
        frames per kind, split).
    Every 5th success and every 5th failure (by source order) is split=val in the manifest, for eval_reward_classifier.py;
        with --keep-val, exactly the trials of that file are val instead
        (labels/val_split_v1.csv: detector v1's 19, so versions compare),
        trials of a --heldout-skill get split --heldout-split (kept out of training), the rest train.

    P=~/anaconda3/envs/lerobot/bin/python
    $P training/hil_serl/build_reward_dataset.py --dry               # counts only, no images
    $P training/hil_serl/build_reward_dataset.py                     # -> ~/.cache/huggingface/lerobot/local/reward_pink_eraser_tray
    $P training/hil_serl/build_reward_dataset.py --repo-id local/reward_pink_eraser_tray_v2 \
        --keep-val training/hil_serl/labels/val_split_v1.csv --heldout-skill tidy_pink_eraser_dag --heldout-split r7
"""
import argparse
from collections import Counter
import csv
import glob
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

L = Path.home() / ".cache/huggingface/lerobot/local"
HERE = Path(__file__).parent
FPS = 30
OPEN, HOLD, RELEASE = 15.0, 9.0, 10.0               # gripper percent thresholds (see trace above)
AMBIGUOUS = {"tipped_container", "dropped_item"}    # failure tags whose end state may have item in the tray
KINDS = {"easy": 0, "hard": 1, "pos": 2, "fail": 3}
CAMERAS = {"observation.images.head": "head", "observation.images.right_wrist": "right_wrist"}


def phases(state: np.ndarray, masks: tuple | None = None) -> tuple[int, int | None, int | None]:
    """Return active arm (0 left, 1 right), grasp and release frame (None when not found in gripper trace).

    The grasp counts only with arm's tool point down at the table, the release away from rest
        (reward_gate.tool_masks, computed here when masks is None; (all True, all True) skips the check):
        round 7's runs close on nothing while lifting off rest pose.
    """
    from reward_gate import tool_masks

    motion = [np.abs(np.diff(state[:, a:a + 5], axis=0)).sum() for a in (0, 6)]
    arm = int(np.argmax(motion))
    g = state[:, 6 * arm + 5]
    hold_ok, release_ok = tool_masks(state, "left" if arm == 0 else "right") if masks is None else masks
    opened = np.flatnonzero(g > OPEN)
    if not len(opened):
        return arm, None, None
    hold = 9   # frames the gripper must stay closed on the item (0.3s)
    grasp = next((i for i in range(opened[0], len(g) - hold) if (g[i:i + hold] < HOLD).all()
                  and hold_ok[i:i + hold].all()), None)
    if grasp is None:
        return arm, None, None
    release = next((i for i in range(grasp + hold, len(g)) if g[i] > RELEASE and release_ok[i]), None)
    return arm, grasp, release


def select(n: int, outcome: str, grasp: int | None, release: int | None) -> list[tuple[int, str]]:
    """Frame indices and their kind for one episode (see module docstring)."""
    if outcome == "failed":
        idx = np.arange(0, n, 6)
        if len(idx) > 80:
            idx = idx[np.linspace(0, len(idx) - 1, 80).round().astype(int)]
        return [(int(i), "fail") for i in idx]
    out = [(i, "easy") for i in range(0, grasp, 10)]
    out += [(i, "hard") for i in range(grasp + 9, release - 6, 3)]
    out += [(i, "pos") for i in range(release + 21, n, 5)]
    return out


def episode_states(rec: str) -> dict[int, np.ndarray]:
    files = sorted(glob.glob(str(L / rec / "data" / "**" / "*.parquet"), recursive=True))
    df = pd.concat(pd.read_parquet(f, columns=["episode_index", "frame_index", "observation.state"]) for f in files)
    return {int(ep): np.stack(g.sort_values("frame_index")["observation.state"].values)
            for ep, g in df.groupby("episode_index")}


def frames(meta, root: Path, ep: int, idx: list[int], crop: tuple[int, int, int, int], size: int) -> dict:
    """Decoded, cropped (head) and resized frames, HWC uint8, per camera feature."""
    from lerobot.datasets.utils import shift_timestamps
    from lerobot.datasets.video_utils import decode_video_frames
    out = {}
    e = meta.episodes[ep]
    for key in CAMERAS:
        ts = shift_timestamps([i / FPS for i in idx], e[f"videos/{key}/from_timestamp"])
        x = decode_video_frames(root / meta.get_video_file_path(ep, key), ts, 0.5 / FPS, return_uint8=True)
        if key.endswith(".head"):
            top, left, h, w = crop
            x = x[:, :, top:top + h, left:left + w]
        x = F.interpolate(x.float(), size=(size, size), mode="bilinear", antialias=True, align_corners=False)
        out[key] = x.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", default=str(HERE / "labels" / "trials.csv"))
    parser.add_argument("--item", default="pink eraser")
    parser.add_argument("--container", default="tray")
    parser.add_argument("--repo-id", default="local/reward_pink_eraser_tray")
    parser.add_argument("--crop", default="110,220,340,340", help="head crop: top,left,height,width (640 x 480)")
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--limit", type=int, default=0, help="first N trials only (smoke test)")
    parser.add_argument("--dry", action="store_true", help="labels and counts only, no images written")
    parser.add_argument("--keep-val", help="CSV of val trials (source, source_episode) to keep as the val split")
    parser.add_argument("--heldout-skill", action="append", default=[], help="skill whose trials are held out")
    parser.add_argument("--heldout-split", default="heldout", help="split name for --heldout-skill trials")
    args = parser.parse_args()

    crop = tuple(int(v) for v in args.crop.split(","))
    name = args.repo_id.split("/", 1)[1]
    keep_val = None
    if args.keep_val:
        with open(args.keep_val, newline="") as f:
            keep_val = {(r["source"], int(r["source_episode"])) for r in csv.DictReader(f)}
    with open(args.labels, newline="") as f:
        trials = [r for r in csv.DictReader(f) if r["item"] == args.item
                  and r["container"] == args.container and r["outcome"] in ("succeeded", "failed")]

    skipped = Counter()
    keep = []
    for r in trials:
        tags = {t.strip() for t in r["failure_tags"].split(",") if t.strip()}
        if r["outcome"] == "failed" and tags & AMBIGUOUS:
            skipped["failure, ambiguous end (tipped / dropped)"] += 1
            continue
        if not (L / r["source"] / "meta" / "info.json").exists():
            skipped["recording not in the cache"] += 1
            continue
        keep.append(r)

    if args.limit:
        keep = keep[:args.limit]

    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    out_root = L / name
    ds = None
    if not args.dry:
        if out_root.exists():
            shutil.rmtree(out_root)   # rebuilt from the labels each time; nothing else writes here
        ds = LeRobotDataset.create(
            args.repo_id, FPS, root=out_root, robot_type="xlerobot", use_videos=False, image_writer_threads=8,
            features={
                **{k: {"dtype": "image", "shape": (args.size, args.size, 3), "names": ["height", "width", "channels"]}
                   for k in CAMERAS},
                "observation.state": {"dtype": "float32", "shape": (14,), "names": None},
                "next.reward": {"dtype": "float32", "shape": (1,), "names": None},
                "label_kind": {"dtype": "int64", "shape": (1,), "names": None},
            })

    states, metas, manifest, counts, seen = {}, {}, [], Counter(), Counter()
    start = time.monotonic()
    for k, r in enumerate(keep):
        rec, ep = r["source"], int(r["episode_index"])
        if rec not in states:
            states = {rec: episode_states(rec)}   # one recording at a time (memory)
            metas = {rec: LeRobotDatasetMetadata(f"local/{rec}", root=L / rec)}

        st = states[rec].get(ep)
        if st is None:
            skipped["episode not in the recording"] += 1
            continue

        arm, grasp, release = phases(st)
        if r["outcome"] == "succeeded" and (grasp is None or release is None or release - grasp < 15):
            skipped["success without a clear grasp and release"] += 1
            continue

        sel = select(len(st), r["outcome"], grasp, release)
        kinds = Counter(kind for _, kind in sel)
        counts.update(kinds)
        seen[r["outcome"]] += 1
        if r["skill"] in args.heldout_skill:
            split = args.heldout_split
        elif keep_val is not None:
            split = "val" if (rec, ep) in keep_val else "train"
        else:
            split = "val" if seen[r["outcome"]] % 5 == 0 else "train"

        manifest.append({"reward_episode": len(manifest), "source": rec, "source_episode": ep, "skill": r["skill"],
                         "outcome": r["outcome"],
                         "scene": r["scene"], "layout": r["layout"], "tags": r["failure_tags"], "active_arm": "LR"[arm],
                         "grasp_s": "" if grasp is None else f"{grasp / FPS:.2f}",
                         "release_s": "" if release is None else f"{release / FPS:.2f}",
                         **{f"n_{kd}": kinds.get(kd, 0) for kd in KINDS}, "split": split})

        if ds is None:
            continue
        idx = [i for i, _ in sel]
        imgs = frames(metas[rec], L / rec, ep, idx, crop, args.size)
        for j, (i, kind) in enumerate(sel):
            ds.add_frame({**{key: imgs[key][j] for key in CAMERAS}, "observation.state": st[i].astype(np.float32),
                          "next.reward": np.array([1.0 if kind == "pos" else 0.0], np.float32),
                          "label_kind": np.array([KINDS[kind]], np.int64),
                          "task": f"Is the {args.item} in the {args.container}?"})
        ds.save_episode()

        if (k + 1) % 10 == 0:
            print(f"  {k + 1}/{len(keep)} trials, {sum(counts.values())} frames, {time.monotonic() - start:.0f} s",
                  flush=True)

    if ds is not None:
        ds.finalize()

    mpath = HERE / "labels" / f"{name}_manifest.csv"
    with open(mpath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)

    per = Counter((m["outcome"], m["split"]) for m in manifest)
    print(f"{len(manifest)} trials ({per}); frames: positives {counts['pos']}, hard negatives {counts['hard']}, "
          f"easy negatives {counts['easy']}, failure negatives {counts['fail']}; skipped {dict(skipped)}")
    print(f"scenes: {dict(Counter(m['scene'] for m in manifest))}; active arm: {dict(Counter(m['active_arm'] for m in manifest))}")
    print(("dry run, nothing written; " if ds is None else f"dataset {out_root}; ") + f"manifest {mpath} "
          f"({time.monotonic() - start:.0f} s)")


if __name__ == "__main__":
    main()
