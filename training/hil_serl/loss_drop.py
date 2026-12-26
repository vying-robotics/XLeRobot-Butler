"""Our "train longer if loss falls" rule on a lerobot-train log: mean loss of last 1K steps against the 1K before.

lerobot-train prints step rounded ("step:4K"), so log points are taken in order, log_freq steps apart.
    Exit code 0 = extend (drop >= --min-drop %), 1 = stop.

    python3 training/hil_serl/loss_drop.py runs/reward_pink_eraser_tray_v2_train_train.log --log-freq 50
"""
import argparse
import re
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("log")
    parser.add_argument("--log-freq", type=int, default=50)
    parser.add_argument("--min-drop", type=float, default=2.0)
    args = parser.parse_args()

    with open(args.log) as f:
        losses = [float(m.group(1)) for line in f for m in [re.search(r" loss:([0-9.]+)", line)] if m]

    n = 1000 // args.log_freq
    if len(losses) < 2 * n:
        raise SystemExit(f"{len(losses)} log points: fewer than 2K steps logged")

    before, last = sum(losses[-2 * n:-n]) / n, sum(losses[-n:]) / n
    drop = 100 * (before - last) / before
    steps = len(losses) * args.log_freq
    print(f"steps ~{steps}: mean loss {before:.4f} -> {last:.4f} over the last 1K, drop {drop:.1f} % "
          f"({'extend' if drop >= args.min_drop else 'stop'}: rule >= {args.min_drop} %)")
    sys.exit(0 if drop >= args.min_drop else 1)


if __name__ == "__main__":
    main()
