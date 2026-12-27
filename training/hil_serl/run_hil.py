#!/usr/bin/env python3
"""Run a LeRobot HIL-SERL entry point with our robot and teleop types registered (LeRobot's code unchanged).

    python3 training/hil_serl/run_hil.py gym_manipulator --config_path=training/hil_serl/configs/env_right_pink_eraser.json
    python3 training/hil_serl/run_hil.py learner --config_path=<train config>     # workstation (GPU)
    python3 training/hil_serl/run_hil.py actor --config_path=<train config>       # robot
Registers xlerobot_single_arm (single_arm.py) and xlerobot_leader_ee (leader_ee.py), swaps LeRobot's reward
    classifier step for the release-gated one (reward_gate.py: no success while the gripper still holds the item),
    then runs lerobot.rl.<entry point> as __main__. Run from the repository root (the configs' URDF paths are relative to it),
    in the separate HIL env (setup_hil_env.sh: placo, grpcio), never the live lerobot env.
IK guard (ik_guard.py): installed before entry point runs: an IK solution that would flip branch
    (a joint over 25 deg in one step, or tool farther from its target than before) is scaled down or not taken,
    so target stops at the reachable edge instead of jumping (EEBoundsAndSafety's "EE jump" raise).
Crash safety: however the entry point ends (an exception such as EEBoundsAndSafety's jump check, Ctrl-C, a normal
    return), every single-arm view still connected is disconnected: it glides home through its step limits, then the
    buses close and torque goes off at rest. The jog crash of Dec 26 left the arm holding torque mid-air with no process.
"""
import functools
import json
from pathlib import Path
import runpy
import signal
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


def release_arms(log=print) -> list[str]:
    """Disconnect every live single-arm view (glide home, then torque off); one failing doesn't stop the others."""
    import single_arm

    released = []
    for side, view in list(single_arm.ACTIVE.items()):
        log(f"[run_hil] {side} arm: gliding home, then torque off (Ctrl-C ignored until done)")
        try:
            view.disconnect()
            released.append(side)
        except Exception as e:  # noqa: BLE001 - keep releasing the other arm
            log(f"[run_hil] {side} arm: disconnect failed: {e}")
    return released


def run_guarded(entry, log=print) -> None:
    """Run entry(); whatever ends it, release arms still connected first (then exception propagates)."""
    try:
        entry()
    finally:
        try:   # a second Ctrl-C during glide would leave the arm holding mid-way, torque on
            previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
        except ValueError:   # not the main thread: can't change handlers
            previous = None
        try:
            released = release_arms(log)
        finally:
            if previous is not None:
                signal.signal(signal.SIGINT, previous)
        if released:
            log(f"[run_hil] released {', '.join(released)} arm(s): glided home, torque off")


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ENTRY:
        raise SystemExit(f"usage: run_hil.py {' | '.join(ENTRY)} [LeRobot args]")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import ik_guard
    import leader_ee  # noqa: F401  (registers teleop type xlerobot_leader_ee)
    import lerobot.processor
    from reward_gate import gated_step_class
    import single_arm  # noqa: F401  (registers robot type xlerobot_single_arm)

    ik_guard.install()
    # gym_manipulator (also imported by the actor) takes the step from lerobot.processor at import time
    lerobot.processor.RewardClassifierProcessorStep = functools.partial(
        gated_step_class(), fps=config_fps(sys.argv[2:]), urdf_path=config_urdf(sys.argv[2:]))
    module = ENTRY[sys.argv[1]]
    sys.argv = [module, *sys.argv[2:]]
    run_guarded(lambda: runpy.run_module(module, run_name="__main__", alter_sys=True))


if __name__ == "__main__":
    main()
