"""Check a trained reward classifier on held-out trials (manifest split=val), per frame kind, CPU by default.

False positives (a "done" for a frame where item isn't in the tray) are what RL exploits,
    so they're reported per kind (hard negatives: item in gripper over the tray; failure negatives) and over a threshold sweep;
    also per trial: does classifier fire before the release (success) or at all (failure)?
    Then the same per trial with release gate (reward_gate.py):
        a frame counts only once active arm's gripper has closed on the item and opened again,
        from source recording's full-rate gripper trace.

    P=~/anaconda3/envs/lerobot/bin/python
    $P training/hil_serl/eval_reward_classifier.py runs/reward_pink_eraser_tray_train    # model folder from training
    $P training/hil_serl/eval_reward_classifier.py runs/reward_pink_eraser_tray_v2_train \
        --repo-id local/reward_pink_eraser_tray_v2 --split r7 --table       # + one row per trial (threshold --table-at)
"""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
L = Path.home() / ".cache/huggingface/lerobot/local"
KIND = {0: "easy negative", 1: "hard negative", 2: "positive", 3: "failure negative"}


def model_dir(path: Path) -> Path:
    for p in (path, path / "pretrained_model", path / "checkpoints" / "last" / "pretrained_model"):
        if (p / "config.json").exists():
            return p
    raise SystemExit(f"no config.json under {path}")


def gate_masks(manifest: list[dict], by_ep: dict, times: dict | None = None) -> dict[int, list[bool]]:
    """Reward episode -> per frame, is release gate open (source frames rebuilt as build_reward_dataset did).

    times: filled with reward episode -> (frame times in s, release time in s or None) when given.
    """
    import build_reward_dataset as b
    from reward_gate import release_frame, tool_masks

    states, out = {}, {}
    for e, frames in by_ep.items():
        m = manifest[e]
        if m["source"] not in states:
            states[m["source"]] = b.episode_states(m["source"])

        st = states[m["source"]][int(m["source_episode"])]
        arm, grasp, release = b.phases(st)
        idx = [i for i, _ in b.select(len(st), m["outcome"], grasp, release)]
        if len(idx) != len(frames):
            raise SystemExit(f"reward episode {e}: {len(frames)} frames, {len(idx)} rebuilt from the source")
        r = release_frame(st[:, 6 * arm + 5], fps=b.FPS, masks=tool_masks(st, "left" if arm == 0 else "right"))
        out[e] = [r is not None and i >= r for i in idx]
        if times is not None:
            times[e] = ([i / b.FPS for i in idx], None if r is None else r / b.FPS)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("--repo-id", default="local/reward_pink_eraser_tray")
    parser.add_argument("--split", default="val", help="manifest split to score (val, train or all)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--table", action="store_true", help="one row per trial at --table-at, with and without gate")
    parser.add_argument("--table-at", type=float, default=0.9)
    parser.add_argument("--scores", type=Path, help="folder of skill_trials score sheets: names the table's trials")
    args = parser.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.rewards.classifier.modeling_classifier import Classifier
    from lerobot.rewards.classifier.processor_classifier import make_classifier_processor

    name = args.repo_id.split("/", 1)[1]
    with open(HERE / "labels" / f"{name}_manifest.csv", newline="") as f:
        manifest = list(csv.DictReader(f))
    eps = [int(m["reward_episode"]) for m in manifest if args.split == "all" or m["split"] == args.split]
    ds = LeRobotDataset(args.repo_id, root=L / name, episodes=eps)
    path = model_dir(args.model)
    model = Classifier.from_pretrained(str(path))
    model.config.device = args.device
    model.to(args.device).eval()
    pre, _ = make_classifier_processor(config=model.config, dataset_stats=ds.meta.stats)
    keys = [k for k in model.config.input_features if k.startswith("observation.image")]

    probs, kinds, episodes = [], [], []
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch, num_workers=4)
    with torch.no_grad():
        for batch in loader:
            kinds += batch["label_kind"].view(-1).tolist()
            episodes += batch["episode_index"].view(-1).tolist()
            b = pre({k: batch[k] for k in keys})
            out = model.predict([b[k].to(args.device) for k in keys])
            probs += out.probabilities.view(-1).cpu().tolist()

    probs, kinds, episodes = np.array(probs), np.array(kinds), np.array(episodes)
    print(f"{path}: {len(probs)} frames from {len(eps)} {args.split} trials")
    for t in (0.5, 0.7, 0.9):
        cells = []
        for k, label in KIND.items():
            m = kinds == k
            if m.any():
                hit = (probs[m] > t) if k == 2 else (probs[m] <= t)
                cells.append(f"{label} {hit.mean() * 100:.0f} % ({m.sum()})")
        fp = (probs[kinds != 2] > t).mean() * 100
        print(f"  threshold {t}: correct per kind: " + "; ".join(cells) + f" | false positives {fp:.1f} %")

    by_ep = defaultdict(list)
    for e, k, p in zip(episodes, kinds, probs):
        by_ep[int(e)].append((int(k), float(p)))
    early = sum(any(k in (0, 1) and p > 0.9 for k, p in v) for e, v in by_ep.items()
                if manifest[e]["outcome"] == "succeeded")
    fired = sum(any(p > 0.9 for _, p in v) for e, v in by_ep.items() if manifest[e]["outcome"] == "failed")
    n_s = sum(manifest[e]["outcome"] == "succeeded" for e in by_ep)
    print(f"  per trial at 0.9: successes fired before the release {early} / {n_s}; failures fired at all {fired} / "
          f"{len(by_ep) - n_s}")

    for t in (0.5, 0.7, 0.9):   # a usable reward fires at least once after the release in every success
        ok = [v for e, v in by_ep.items() if manifest[e]["outcome"] == "succeeded"]
        bad = [v for e, v in by_ep.items() if manifest[e]["outcome"] == "failed"]
        hit = sum(any(k == 2 and p > t for k, p in v) for v in ok)
        soon = sum(any(k in (0, 1) and p > t for k, p in v) for v in ok)
        wrong = sum(any(p > t for _, p in v) for v in bad)
        print(f"  per trial at {t}: successes fired after the release {hit} / {n_s}, before it {soon} / {n_s}; "
              f"failures fired at all {wrong} / {len(bad)}")

    times: dict = {}
    gate = gate_masks(manifest, by_ep, times)
    for t in (0.5, 0.7, 0.9):
        ok = [e for e in by_ep if manifest[e]["outcome"] == "succeeded"]
        bad = [e for e in by_ep if manifest[e]["outcome"] == "failed"]
        hit = sum(any(k == 2 and p > t and g for (k, p), g in zip(by_ep[e], gate[e])) for e in ok)
        soon = sum(any(k in (0, 1) and p > t and g for (k, p), g in zip(by_ep[e], gate[e])) for e in ok)
        wrong = sum(any(p > t and g for (_, p), g in zip(by_ep[e], gate[e])) for e in bad)
        opened = sum(any(gate[e]) for e in bad)
        print(f"  release gate, per trial at {t}: successes fired after the release {hit} / {len(ok)}, before it "
              f"{soon} / {len(ok)}; failures fired {wrong} / {len(bad)} (gate opened in {opened} of them)")
    if args.table:
        if args.scores:
            name_trials(manifest, args.scores)
        print_table(manifest, by_ep, gate, times, args.table_at)


def name_trials(manifest: list[dict], scores: Path) -> None:
    """Fill empty layouts from score sheets: same skill and episode, scored after that recording started
        and before skill's next recording (recording names carry their start, Jetson time, as the sheets do)."""
    from datetime import datetime
    import re

    rows = []
    for f in sorted(scores.glob("*.csv")):
        with open(f, newline="") as fh:
            rows += [r for r in csv.DictReader(fh) if r.get("verdict") in ("succeeded", "failed")]

    def start(source: str) -> datetime:
        m = re.search(r"(\d{8}_\d{6})$", source)
        return datetime.strptime(m.group(1), "%Y%m%d_%H%M%S") if m else datetime.min

    starts = sorted({(m["skill"], start(m["source"])) for m in manifest})
    for m in manifest:
        if m.get("layout"):
            continue
        t0 = start(m["source"])
        t1 = min((t for s, t in starts if s == m["skill"] and t > t0), default=datetime.max)
        hits = [r for r in rows if r["skill"] == m["skill"] and int(r["episode"]) == int(m["source_episode"])
                and t0 <= datetime.fromisoformat(r["time"]) < t1]
        if len(hits) == 1:
            m["layout"] = hits[0]["layout"]


def trial_name(m: dict) -> str:
    """Score-sheet name where known (layout), else recording tail and episode."""
    return m.get("layout") or f"{m['source'][-15:]} ep {m['source_episode']}"


def print_table(manifest: list[dict], by_ep: dict, gate: dict, times: dict, t: float) -> None:
    """Per trial at threshold t: release time, first fire without gate (and if before the release), with it."""
    print(f"\nPer trial at threshold {t}:")
    print("| Trial | Outcome | Release (s) | First fire, no gate (s) | Before release | First fire, gated (s) | Verdict |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for e in sorted(by_ep, key=lambda e: (manifest[e]["source"], int(manifest[e]["source_episode"]))):
        m, frames = manifest[e], by_ep[e]
        ts, release = times[e]
        first = next((ts[j] for j, (_, p) in enumerate(frames) if p > t), None)
        gated = next((ts[j] for j, ((_, p), g) in enumerate(zip(frames, gate[e])) if p > t and g), None)
        early = first is not None and (release is None or first < release)

        if m["outcome"] == "succeeded":
            verdict = "ok" if gated is not None else "missed"
        else:
            verdict = "false success" if gated is not None else "ok"
        def fmt(v):
            return "-" if v is None else f"{v:.1f}"

        print(f"| {trial_name(m)} | {m['outcome']} | {fmt(release)} | {fmt(first)} | {'yes' if early else ''} | "
              f"{fmt(gated)} | {verdict} |")


if __name__ == "__main__":
    main()
