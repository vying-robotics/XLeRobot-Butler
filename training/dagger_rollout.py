#!/usr/bin/env python3
"""lerobot-rollout for DAgger in attempts: each attempt starts from rest, a status line says what to do next.

    python3 training/dagger_rollout.py <lerobot-rollout arguments>      (dagger_real.sh runs it)

LeRobot's corrections-only DAgger has no episode steps: policy just carries on from wherever the arms are,
and it only logs "Correction N/M saved" among its other lines.

Two wraps around LeRobot (its code unchanged) make attempts:
    DAggerEvents.consume_transition  prints one highlighted line on every change of phase:
                                    what's happening, which keys apply, attempts, and corrections
    DAggerStrategy._apply_transition before policy drives again (paused -> autonomous),
                                    arms glide back to the pose captured at connect
                                    (rest, 3 s, LeRobot's return_to_initial_position):
                                        every resume is a new attempt from rest;
                                    before a correction (paused -> correcting), each leader joint must be
                                    within LEADER_GAP_DEG of follower arm's pose:
                                        else LeRobot's leader move runs once more,
                                        and if it still falls short the correction doesn't start
The cycle: policy drives -> space just before it misses -> tab, correct, back at rest,
    tab (saved) -> operator resets the scene -> space (arms to rest, next attempt).
    If policy succeeds: space, reset the scene, space.

Corrections are numbered by their place in the dataset (#N = episode N - 1, for deleting a bad one).
"""
import inspect
import json
from pathlib import Path
import sys

from lerobot.rollout.strategies import dagger
from lerobot.scripts.lerobot_rollout import main

BOLD, YELLOW, GREEN, CYAN, RESET = "\033[1m", "\033[33m", "\033[32m", "\033[36m", "\033[0m"
PAUSED, CORRECTING, AUTONOMOUS = dagger.DAggerPhase.PAUSED, dagger.DAggerPhase.CORRECTING, dagger.DAggerPhase.AUTONOMOUS
LEADER_GAP_DEG = 15.0      # guard against a stalled leader that is off from follower


def arg(name: str, default: str = "") -> str:
    """Value of --name=value in this command line, else default."""
    prefix = f"--{name}="
    return next((a[len(prefix):] for a in sys.argv[1:] if a.startswith(prefix)), default)


class Status:
    def __init__(self, target: int, in_dataset: int):
        self.target, self.in_dataset = target, in_dataset
        self.saved, self.attempt, self.started = 0, 1, False

    def counts(self) -> str:
        return (f"(attempt {self.attempt}; corrections this session {self.saved}/{self.target}, "
                f"in the dataset {self.in_dataset + self.saved})")

    def say(self, head: str, *lines: str) -> None:
        body = "".join(f"\n   {line}" for line in lines)
        print(f"\n{BOLD}[DAgger]{RESET} {head}  {self.counts()}{body}\n", flush=True)

    def on_transition(self, transition) -> None:
        if not self.started:
            self.started = True
            self.say(f"{GREEN}ATTEMPT {self.attempt}: POLICY DRIVING{RESET}",
                     "space = pause, just before it would miss")
        if transition is None:
            return
        old, new = transition
        if new == AUTONOMOUS:                                     # from PAUSED: a new attempt, from rest
            self.attempt += 1
            self.say(f"{GREEN}ATTEMPT {self.attempt}{RESET}: arms back to rest (3 s), then the policy drives",
                     "space = pause, just before it would miss")
        elif new == CORRECTING:
            self.say(f"{CYAN}CORRECTING #{self.in_dataset + self.saved + 1}{RESET}",
                     "guide the leader arm into the cup and back to rest (hold or rest the other one)",
                     "tab = end and save the correction")
        elif old == CORRECTING:                                   # PAUSED after a correction: it's being saved
            self.saved += 1
            self.say(f"{YELLOW}CORRECTION #{self.in_dataset + self.saved} SAVING{RESET} (~15 s, the robot holds; "
                     f"wait for LeRobot's \"Correction {self.saved}/{self.target} saved\")",
                     "space = next attempt (arms back to rest first)   tab = correct again   ESC = finish")
        else:                                                     # PAUSED from the policy
            self.say(f"{YELLOW}PAUSED{RESET}",
                     "tab = take over and correct (hold the leader arm first)   space = next attempt (arms back "
                     "to rest first)   ESC = finish")

    def blocked(self, joint: str, gap: float) -> None:
        self.say(f"{YELLOW}CORRECTION NOT STARTED{RESET}: leader {joint} still {gap:.0f} deg from follower arm "
                 f"(the robot would snap to it)",
                 "still PAUSED: tab = try again (hands off leader arms while they move)   "
                 "space = next attempt   ESC = finish")


def leader_gap(teleop, target: dict) -> tuple[str, float]:
    """Largest gap (deg) between leader arms and target pose, over arm joints (grippers left out)."""
    leader = teleop.get_action()
    gaps = {k: abs(float(leader[k]) - float(v)) for k, v in target.items()
            if k in leader and k.endswith(".pos") and "arm_" in k and "gripper" not in k}
    joint = max(gaps, key=gaps.get) if gaps else ""
    return joint, gaps.get(joint, 0.0)


def install(status: Status) -> None:
    consume = dagger.DAggerEvents.consume_transition

    def consume_and_report(self):
        transition = consume(self)
        status.on_transition(transition)
        return transition

    apply = dagger.DAggerStrategy._apply_transition
    signature = inspect.signature(apply)

    def apply_from_rest(self, old_phase, new_phase, *args, **kwargs):
        bound = signature.bind(self, old_phase, new_phase, *args, **kwargs).arguments
        if old_phase == PAUSED and new_phase == AUTONOMOUS:
            if not self.return_to_initial_position(bound["ctx"].hardware):
                print(f"\n{BOLD}[DAgger]{RESET} could not return to rest: the attempt starts from here\n", flush=True)
        elif old_phase == PAUSED and new_phase == CORRECTING:
            teleop, target = bound["teleop"], bound["prev_action"]
            if target is None:                                    # no policy command yet: robot's measured pose
                target = bound["ctx"].hardware.robot_wrapper.get_observation()
            joint, gap = leader_gap(teleop, target)
            if gap > LEADER_GAP_DEG:
                print(f"\n{BOLD}[DAgger]{RESET} leader {joint} is {gap:.0f} deg from the robot arm: moving it again"
                      f" (hands off)\n", flush=True)
                dagger.teleop_smooth_move_to(teleop, target)
                joint, gap = leader_gap(teleop, target)
            if gap > LEADER_GAP_DEG:                              # robot would copy the leader and snap
                self._events.phase = PAUSED
                status.blocked(joint, gap)
                return None
        return apply(self, old_phase, new_phase, *args, **kwargs)

    dagger.DAggerEvents.consume_transition = consume_and_report
    dagger.DAggerStrategy._apply_transition = apply_from_rest


def episodes_in(root: str) -> int:
    info = Path(root) / "meta" / "info.json"
    return int(json.loads(info.read_text())["total_episodes"]) if root and info.is_file() else 0


if __name__ == "__main__":
    already = episodes_in(arg("dataset.root")) if arg("resume") == "true" else 0
    install(Status(int(arg("dataset.num_episodes", "20")), already))
    sys.argv[0] = "lerobot-rollout"
    sys.exit(main())
