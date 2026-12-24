"""Mock world: executes planner's tools without robot, for evaluation and tests.

Results read like real ones (skill runner's RunSkill outcomes, nav_skills' refusals),
    so a planner that copes here copes with robot's wording:
    arm skills need robot to be docked (runner's require_docked),
    navigate_to is refused while docked (nav_skills' keep-out),
    an item that isn't on table makes policy search until timeout,
    lift_tray leaves arms holding (also when it stops away from rest) and other arm skills are refused until
    release_tray, which asks person (ask callable, else replies) and lets go only on their yes,
    or a successful lower_tray (only while holding and docked: tray goes back on the table;
        any other ending keeps holding, as the runner's from_hold skill stops arms where they are).
Scripted outcomes (per command) inject failures, consumed one per call:
    outcomes: {"put_away:orange pen": [timeout, succeeded], "navigate_to:bedroom": [aborted]}
    false_success: runner says succeeded (arms back at rest) but nothing moved, as in real trials without done check.
Every arm skill result ends with what head camera sees after run, and a success the camera contradicts becomes
    a failure (scene.py), as ROS executor does with its VLM look: verdict isn't left to planner.
"""
from collections.abc import Callable
from dataclasses import dataclass, field
import json

from butler_agent.catalog import Catalog, has_taken, RELEASE_QUESTION
from butler_agent.scene import (after_failed_lift, HOLDING, holding_status, holds_after, NOT_HOLDING,
                                NOT_HOLDING_LOWER, Scene, skill_result, unseen)

DOCK = "dock"
SKILL_TIME_S = {"put_away": 34, "place_bucket": 41, "lift_tray": 30, "lower_tray": 16}   # typical successful runs
TIMEOUT_S = {"put_away": 55, "place_bucket": 90, "lift_tray": 45, "lower_tray": 45}      # skills file timeouts


@dataclass
class Call:
    name: str
    args: dict
    result: str


@dataclass
class MockWorld:
    catalog: Catalog
    at: str = DOCK                                       # DOCK (docked at workbench) or a place name
    items: dict[str, str] = field(default_factory=dict)  # item -> table | its container; absent = not on workbench
    bucket: str = "table"                                # table | tray
    tray: str = "none"                                   # small tray: none (not on workbench) | table | held | person
    holding: bool = False                                # arms holding after lift_tray (runner: until return_to_rest)
    ask: Callable[[str], str] | None = None              # person's answers (conversation --mock), else replies
    outcomes: dict[str, list[str]] = field(default_factory=dict)
    replies: list[str] = field(default_factory=list)     # ask_user answers, in order
    calls: list[Call] = field(default_factory=list)
    last_scene: Scene | None = None                      # latest camera view (look, or check after a skill)

    def call(self, name: str, args: dict) -> str:
        handler = getattr(self, f"_{name}", None)
        if handler is None:
            result = f"error: no tool named {name}"
        else:
            try:
                result = handler(**args)
            except TypeError as e:
                result = f"error: bad arguments for {name}: {e}"
        self.calls.append(Call(name, dict(args), result))
        return result

    def _scripted(self, key: str) -> str | None:
        queue = self.outcomes.get(key)
        return queue.pop(0) if queue else None

    # Navigation (nav_skills: Trigger services, results on /skills/status)
    def _navigate_to(self, place: str) -> str:
        refused = self.catalog.place_refusal(place)
        if refused:
            return refused
        if self.at == DOCK:
            return f"refused: go_to {place}: 0.00 m from the dock, undock first"
        scripted = self._scripted(f"navigate_to:{place}")
        if scripted and scripted != "succeeded":
            return f"{scripted}: go_to {place} didn't arrive"
        self.at = place
        return f"succeeded: at {place}"

    def _undock(self) -> str:
        if self.at != DOCK:
            return "failed: not docked"
        scripted = self._scripted("undock")
        if scripted and scripted != "succeeded":
            return f"{scripted}: undock"
        self.at = "workbench_front"
        return "succeeded: undocked, at workbench_front"

    def noop(self, name: str, args: dict) -> bool:
        """Motion call that won't move robot (dock while docked): runs without person's yes."""
        return name == "dock" and self.at == DOCK

    def _dock(self) -> str:
        if self.at == DOCK:
            return "succeeded: already docked at the workbench"
        scripted = self._scripted("dock")
        if scripted and scripted != "succeeded":
            return f"{scripted}: docking didn't finish"
        self.at = DOCK
        return "succeeded: docked at the workbench"

    # Perception
    def _look(self) -> str:
        if self.at != DOCK:
            return "the workbench isn't in view: dock first"
        self.last_scene = self.scene()
        return self.last_scene.text()

    def scene(self) -> Scene:
        return Scene(items=dict(self.items), bucket=self.bucket)

    # Learned arm skills (skill runner: RunSkill action)
    def _skill_preconditions(self, skill: str) -> str | None:
        if self.at != DOCK:
            return f"refused: {skill}: not docked (dock at the workbench first)"
        if self.holding:
            return HOLDING.format(skill=skill)
        return None

    def _put_away(self, item: str) -> str:
        spec = self.catalog.items.get(item)
        if spec is None:
            return f"refused: no skill for '{item}'"
        refused = self._skill_preconditions(spec.skill) or unseen(item, self.last_scene)
        if refused:
            return refused
        outcome = self._scripted(f"put_away:{item}") or "succeeded"
        return self._skill_result("put_away", spec.skill, outcome,
                                  args={"item": item}, done=self.items.get(item) == "table",
                                  apply=lambda: self.items.__setitem__(item, spec.container))

    def _place_bucket(self) -> str:
        if not self.catalog.bucket_skill:
            return "refused: no bucket skill"
        refused = self._skill_preconditions(self.catalog.bucket_skill)
        if refused:
            return refused
        outcome = self._scripted("place_bucket") or "succeeded"
        return self._skill_result("place_bucket", self.catalog.bucket_skill, outcome, args={},
                                  done=self.bucket == "table",
                                  apply=lambda: setattr(self, "bucket", "tray"))

    def _lift_tray(self) -> str:
        if not self.catalog.tray_skill:
            return "refused: no tray skill"
        refused = self._skill_preconditions(self.catalog.tray_skill)
        if refused:
            return refused
        outcome = self._scripted("lift_tray") or "succeeded"
        result = self._skill_result("lift_tray", self.catalog.tray_skill, outcome, args={}, done=self.tray == "table",
                                    apply=lambda: setattr(self, "tray", "held"))
        self.holding = holds_after("lift_tray", result)
        return after_failed_lift(result)

    def _lower_tray(self) -> str:
        skill = self.catalog.lower_skill
        if not skill:
            return "refused: no tray lowering skill"
        if not self.holding:
            return NOT_HOLDING_LOWER.format(skill=skill)
        if self.at != DOCK:
            return f"refused: {skill}: not docked (dock at the workbench first)"

        outcome = self._scripted("lower_tray") or "succeeded"
        result = self._skill_result("lower_tray", skill, outcome, args={}, done=True,
                                    apply=lambda: setattr(self, "tray", "table" if self.tray == "held" else self.tray))
        self.holding = holds_after("lower_tray", result)
        return result

    def _release_tray(self) -> str:
        if not self.holding:
            return NOT_HOLDING
        answer = self._ask_user(RELEASE_QUESTION)
        if not has_taken(answer):
            return f"refused: the person didn't say they have the tray (heard: {answer}): still holding it"
        self.holding = False
        if self.tray == "held":
            self.tray = "person"
        return "succeeded: the person has the tray, arms back at rest"

    def _skill_result(self, tool: str, skill: str, outcome: str, args: dict, done: bool, apply) -> str:
        if outcome == "succeeded" and not done:
            outcome = "timeout"                          # nothing there to grasp: policy keeps searching
        if outcome == "succeeded":
            apply()
        runner = "succeeded" if outcome == "false_success" else outcome   # runner's verdict, camera checks it
        duration = {"succeeded": SKILL_TIME_S[tool], "stalled": 21}.get(runner, TIMEOUT_S[tool])
        detail = "arm stopped away from rest" if runner == "stalled" else ""
        self.last_scene = self.scene()
        return skill_result(tool, args, skill, runner, duration, detail, self.catalog, self.last_scene)

    # Dialogue
    def _ask_user(self, question: str) -> str:
        if self.ask is not None:
            return self.ask(question) or "(no answer)"
        return self.replies.pop(0) if self.replies else "(no answer)"

    def describe(self) -> str:
        """Robot's situation for planner's prompt (on robot: nav_skills status and docking state)."""
        where = "docked at the workbench" if self.at == DOCK else f"at {self.at}, not docked"
        return holding_status(where, bool(self.catalog.lower_skill)) if self.holding else where

    def state(self) -> dict:
        return {"at": self.at, "items": dict(self.items), "bucket": self.bucket, "tray": self.tray}

    def __str__(self) -> str:
        return json.dumps(self.state())
