#!/usr/bin/env python3
"""Run a LeRobot HIL-SERL entry point with our robot and teleop types registered (LeRobot's code unchanged).

    python3 training/hil_serl/run_hil.py gym_manipulator --config_path=training/hil_serl/configs/env_right_pink_eraser.json
    python3 training/hil_serl/run_hil.py learner --config_path=<train config>     # workstation (GPU)
    python3 training/hil_serl/run_hil.py actor --config_path=<train config>       # robot
Registers xlerobot_single_arm (single_arm.py) and xlerobot_leader_ee (leader_ee.py), swaps LeRobot's reward
    classifier step for the release-gated one (reward_gate.py: no success while the gripper still holds the item),
    then runs lerobot.rl.<entry point> as __main__. Run from the repository root (the configs' URDF paths are relative to it),
    in the separate HIL env (setup_hil_env.sh: placo, grpcio), never the live lerobot env.
"""
import functools
import json
from pathlib import Path
import runpy
import sys

ENTRY = {"gym_manipulator": "lerobot.rl.gym_manipulator", "actor": "lerobot.rl.actor", "learner": "lerobot.rl.learner"}


def config_fps(args: list[str]) -> float:
    """env.fps of the --config_path JSON (the gate counts hold time in env steps), 10 when not given."""
    path = next((a.split("=", 1)[1] for a in args if a.startswith("--config_path=")), None)
    return float(json.loads(Path(path).read_text()).get("env", {}).get("fps", 10)) if path else 10.0


def config_urdf(args: list[str]) -> str | None:
    """env.processor.inverse_kinematics.urdf_path of the --config_path JSON (the gate's away-from-rest check)."""
    path = next((a.split("=", 1)[1] for a in args if a.startswith("--config_path=")), None)
    if not path:
        return None
    env = json.loads(Path(path).read_text()).get("env", {})
    return ((env.get("processor") or {}).get("inverse_kinematics") or {}).get("urdf_path")


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ENTRY:
        raise SystemExit(f"usage: run_hil.py {' | '.join(ENTRY)} [LeRobot args]")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import leader_ee  # noqa: F401  (registers teleop type xlerobot_leader_ee)
    import lerobot.processor
    from reward_gate import gated_step_class
    import single_arm  # noqa: F401  (registers robot type xlerobot_single_arm)
    # gym_manipulator (also imported by the actor) takes the step from lerobot.processor at import time
    lerobot.processor.RewardClassifierProcessorStep = functools.partial(
        gated_step_class(), fps=config_fps(sys.argv[2:]), urdf_path=config_urdf(sys.argv[2:]))
    module = ENTRY[sys.argv[1]]
    sys.argv = [module, *sys.argv[2:]]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
