"""Contact sheet of a reward dataset: random frames per label kind (head crop above right wrist), to check labels by eye.

    P=~/anaconda3/envs/lerobot/bin/python
    $P training/hil_serl/preview_reward_frames.py            # -> final-project/runs/hil_serl/reward_pink_eraser_tray_preview.jpg
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

L = Path.home() / ".cache/huggingface/lerobot/local"
FP = Path(__file__).resolve().parents[3]
FP = FP if (FP / "runs").is_dir() else FP.parent
KIND = {0: "easy negative", 1: "hard negative", 2: "positive", 3: "failure negative"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-id", default="local/reward_pink_eraser_tray")
    parser.add_argument("--per-kind", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    name = args.repo_id.split("/", 1)[1]
    ds = LeRobotDataset(args.repo_id, root=L / name)

    kinds = pd.Series(np.array(ds.hf_dataset["label_kind"]).reshape(-1))
    rng = np.random.default_rng(args.seed)
    tile, label_h = 128, 18
    sheet = Image.new("RGB", (args.per_kind * tile, len(KIND) * (2 * tile + label_h)), "white")
    draw = ImageDraw.Draw(sheet)

    for row, (k, label) in enumerate(KIND.items()):
        idx = rng.choice(np.flatnonzero(kinds == k), size=min(args.per_kind, int((kinds == k).sum())), replace=False)
        y = row * (2 * tile + label_h)
        draw.text((4, y + 2), f"{label} ({int((kinds == k).sum())} frames)", fill="black")
        for col, i in enumerate(sorted(idx)):
            item = ds[int(i)]
            for r, key in enumerate(("observation.images.head", "observation.images.right_wrist")):
                img = (item[key].permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)
                sheet.paste(Image.fromarray(img), (col * tile, y + label_h + r * tile))

    out = FP / "runs" / "hil_serl" / f"{name}_preview.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=90)
    print(out)


if __name__ == "__main__":
    main()
