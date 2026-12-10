#!/usr/bin/env python3
"""lerobot-rollout with a DAgger status line: who is driving, corrections saved, and which key does what now.

    python3 training/dagger_rollout.py <lerobot-rollout arguments>      (dagger_real.sh runs it)

LeRobot's DAgger only logs "Correction N/M saved", among its other lines. This prints one highlighted line at
start and on every change of phase (LeRobot's DAggerEvents.consume_transition, wrapped; nothing else changes):
    POLICY DRIVING   space = pause
    PAUSED           tab = start a correction, space = let the policy drive again, ESC = stop
    CORRECTING       guide the leader arms, tab = end and save this correction
Corrections are counted for this session (LeRobot's own count, which restarts on resume) and in the dataset.
"""
import json
from pathlib import Path
import sys

from lerobot.rollout.strategies import dagger
from lerobot.scripts.lerobot_rollout import main

BOLD, YELLOW, GREEN, CYAN, RESET = "\033[1m", "\033[33m", "\033[32m", "\033[36m", "\033[0m"


def arg(name: str, default: str = "") -> str:
    """Value of --name=value in this command line, else default."""
    prefix = f"--{name}="
    return next((a[len(prefix):] for a in sys.argv[1:] if a.startswith(prefix)), default)


class Status:
    def __init__(self, target: int, in_dataset: int):
        self.target, self.in_dataset, self.saved, self.started = target, in_dataset, 0, False

    def line(self, phase: str, note: str = "") -> str:
        counts = f"corrections this session {self.saved}/{self.target}, in the dataset {self.in_dataset + self.saved}"
        text = {"autonomous": f"{GREEN}POLICY DRIVING{RESET}  space = pause (just before it would miss)",
                "paused": f"{YELLOW}PAUSED{RESET}  tab = start a correction   space = let the policy drive   ESC = stop",
                "correcting": f"{CYAN}CORRECTING #{self.saved + 1}{RESET}  guide the leader arms, finish back at rest,"
                              f" then tab = end and save"}[phase]
        return f"\n{BOLD}[DAgger]{RESET} {note}{text}  ({counts})\n"

    def on_transition(self, transition) -> None:
        if not self.started:
            self.started = True
            print(self.line("autonomous", "started: "), flush=True)
        if transition is None:
            return
        old, new = transition
        note = ""
        if old == dagger.DAggerPhase.CORRECTING and new == dagger.DAggerPhase.PAUSED:
            self.saved += 1
            note = f"saving correction {self.saved}. Reset the scene, arms at rest. "
        print(self.line(new.value, note), flush=True)


def install(status: Status) -> None:
    consume = dagger.DAggerEvents.consume_transition

    def consume_and_report(self):
        transition = consume(self)
        status.on_transition(transition)
        return transition

    dagger.DAggerEvents.consume_transition = consume_and_report


def episodes_in(root: str) -> int:
    info = Path(root) / "meta" / "info.json"
    return int(json.loads(info.read_text())["total_episodes"]) if root and info.is_file() else 0


if __name__ == "__main__":
    already = episodes_in(arg("dataset.root")) if arg("resume") == "true" else 0
    install(Status(int(arg("dataset.num_episodes", "20")), already))
    sys.argv[0] = "lerobot-rollout"
    sys.exit(main())
