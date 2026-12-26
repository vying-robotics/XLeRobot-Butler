"""Export skill-runner trial labels from FiftyOne (xlerobot_trials, read-only) to a CSV for reward dataset builder.

One row per trial episode: recording, episode, skill, item, container, scene, date,
    outcome (human-scored or score sheet; "unlabelled" otherwise), outcome source, failure tags,
    block/trial/layout where a score row mapped.

    The FiftyOne set is built by runs/fiftyone_all.py from every rollout_flywheel_* recording's runs.csv and trial
    score sheets (reconciled there); nothing here writes to FiftyOne.

    P=~/anaconda3/envs/fiftyone/bin/python
    $P training/hil_serl/export_trial_labels.py            # -> training/hil_serl/labels/trials.csv
"""
import argparse
import csv
from pathlib import Path

import fiftyone as fo

FIELDS = ["source", "episode_index", "skill", "item", "container", "scene", "date", "outcome", "outcome_source",
          "failure_tags", "block", "trial", "layout", "note"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="xlerobot_trials")
    parser.add_argument("--out", default=str(Path(__file__).parent / "labels" / "trials.csv"))
    args = parser.parse_args()

    ds = fo.load_dataset(args.dataset)
    have = set(ds.get_field_schema())
    rows = []
    for s in ds.iter_samples(progress=False):
        row = {}
        for f in FIELDS:
            v = s[f] if f in have else None
            row[f] = ", ".join(v) if isinstance(v, list) else ("" if v is None else v)
        rows.append(row)

    rows.sort(key=lambda r: (r["source"], int(r["episode_index"])))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    human = sum(r["outcome"] in ("succeeded", "failed") for r in rows)
    print(f"{len(rows)} trial episodes from {len({r['source'] for r in rows})} recordings ({human} scored s / f) "
          f"-> {args.out}")


if __name__ == "__main__":
    main()
