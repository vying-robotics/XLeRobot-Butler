"""Sweep simulated env (sim_jog.py) with and without IK guard: leader goals, random policy actions, box pushes.

Per case: exception (if any), max_relative_target clamps, largest step of the target between control steps
    (the delta bound is sqrt(3) x 0.01 m = 1.73 cm), final target. The box is env config's.

    P=~/anaconda3/envs/lerobot-hil/bin/python
    $P training/hil_serl/sweep_jog.py > ../../runs/hil_serl/sweep_jog.txt        # from repository root
"""
import itertools
import logging
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_jog

GOALS = {"far face mid": (0.42, 0.0, 0.05), "far low right": (0.42, -0.15, -0.011),
         "far high right": (0.42, -0.15, 0.14), "far high left": (0.42, 0.12, 0.14),
         "far low left": (0.42, 0.12, -0.011), "near low right": (0.16, -0.15, -0.011),
         "5 B": tuple(sim_jog.GRASP_5B), "outside (0.50, 0, 0)": (0.50, 0.0, 0.0)}
FACES = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "-y": (0, -1, 0), "+z": (0, 0, 1), "-z": (0, 0, -1)}
CORNERS = {f"{'+' if a > 0 else '-'}x{'+' if b > 0 else '-'}y{'+' if c > 0 else '-'}z": (a, b, c)
           for a, b, c in itertools.product((1, -1), repeat=3)}


def line(name: str, j) -> str:
    end = j.rows[-1]["target"] if j.rows and j.rows[-1]["target"] is not None else None
    where = "-" if end is None else "(" + ", ".join(f"{v * 100:.1f}" for v in end) + ") cm"
    return (f"| {name} | {j.error or 'ok'} | {j.clamps} / {j.gripper_clamps} | {j.max_target_step * 100:.1f} | "
            f"{where} |")


def main() -> None:
    logging.disable(logging.WARNING)
    print("| Case | Result | Clamps (arm / gripper) | Max target step (cm) | Final target |\n"
          "| --- | --- | --- | --- | --- |")
    for guard in (False, True):
        tag = "guard" if guard else "no guard"
        for (name, goal), sp, js in itertools.product(GOALS.items(), (0.15, 0.3), (20, 90)):
            print(line(f"{tag}: leader {name}, {sp} m/s, arm {js} deg/s",
                       sim_jog.run(speed=sp, joint_speed=js, steps=90, goal=np.array(goal), guard=guard)), flush=True)
        for seed, js in itertools.product(range(6), (90, 20)):
            print(line(f"{tag}: random policy, seed {seed}, arm {js} deg/s",
                       sim_jog.run_policy(sim_jog.random_actions(300, seed), joint_speed=js, guard=guard)), flush=True)
        for name, d in {**FACES, **CORNERS}.items():
            print(line(f"{tag}: push {name}", sim_jog.run_policy(sim_jog.push_actions(d, 80), guard=guard)),
                  flush=True)


if __name__ == "__main__":
    main()
