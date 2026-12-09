"""Mock world: executes planner's tools without robot, for evaluation and tests.

Results read like real ones (skill runner's RunSkill outcomes, nav_skills' refusals),
    so a planner that copes here copes with robot's wording:
    arm skills need robot to be docked (runner's require_docked),
    navigate_to is refused while docked (nav_skills' keep-out),
    an item that isn't on table makes policy search until timeout.
Scripted outcomes (per command) inject failures, consumed one per call:
    outcomes: {"put_away:orange pen": [timeout, succeeded], "navigate_to:room_left": [aborted]}
    false_success: runner says succeeded (arms back at rest) but nothing moved, as in real trials without done check.
Every arm skill result ends with what head camera sees after run (look), so success is checked by observation,
    not left to planner (on robot: VLM look, or skill runner's done check once configured).
"""
from dataclasses import dataclass, field
import json

from butler_agent.catalog import Catalog

DOCK = "dock"
SKILL_TIME_S = {"put_away": 34, "place_bucket": 41}      # typical successful run lengths on robot
TIMEOUT_S = {"put_away": 55, "place_bucket": 90}         # skills file timeouts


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
    outcomes: dict[str, list[str]] = field(default_factory=dict)
    replies: list[str] = field(default_factory=list)     # ask_user answers, in order
    calls: list[Call] = field(default_factory=list)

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
        if place not in self.catalog.places:
            return f"refused: unknown place '{place}'. Known places: {', '.join(self.catalog.places)}"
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
        where: dict[str, list[str]] = {}
        for item, loc in self.items.items():
            where.setdefault(loc, []).append(item)
        parts = [f"on the table: {', '.join(where.get('table', [])) or 'none of the known items'}"]
        parts += [f"in the {loc}: {', '.join(names)}" for loc, names in where.items() if loc != "table"]
        parts.append(f"the bucket is {'in the blue tray' if self.bucket == 'tray' else 'on the table'}")
        return "; ".join(parts)

    # Learned arm skills (skill runner: RunSkill action)
    def _skill_preconditions(self, skill: str) -> str | None:
        if self.at != DOCK:
            return f"refused: {skill}: not docked (dock at the workbench first)"
        return None

    def _put_away(self, item: str) -> str:
        spec = self.catalog.items.get(item)
        if spec is None:
            return f"refused: no skill for '{item}'"
        refused = self._skill_preconditions(spec.skill)
        if refused:
            return refused
        outcome = self._scripted(f"put_away:{item}") or "succeeded"
        return self._skill_result("put_away", spec.skill, outcome,
                                  done=self.items.get(item) == "table",
                                  apply=lambda: self.items.__setitem__(item, spec.container))

    def _place_bucket(self) -> str:
        if not self.catalog.bucket_skill:
            return "refused: no bucket skill"
        refused = self._skill_preconditions(self.catalog.bucket_skill)
        if refused:
            return refused
        outcome = self._scripted("place_bucket") or "succeeded"
        return self._skill_result("place_bucket", self.catalog.bucket_skill, outcome, done=self.bucket == "table",
                                  apply=lambda: setattr(self, "bucket", "tray"))

    def _skill_result(self, tool: str, skill: str, outcome: str, done: bool, apply) -> str:
        if outcome == "succeeded" and not done:
            outcome = "timeout"                          # nothing there to grasp: policy keeps searching
        if outcome == "succeeded":
            apply()
        if outcome in ("succeeded", "false_success"):
            text = f"succeeded: {skill} in {SKILL_TIME_S[tool]} s, arms back at rest"
        elif outcome == "timeout":
            text = f"timeout: {skill} after {TIMEOUT_S[tool]} s, arms back at rest"
        elif outcome == "stalled":
            text = f"stalled: {skill} after 21 s (arm stopped away from rest), arms back at rest"
        else:
            text = f"{outcome}: {skill}"
        return f"{text}. Camera after the run: {self._look()}"

    # Dialogue
    def _ask_user(self, question: str) -> str:
        return self.replies.pop(0) if self.replies else "(no answer)"

    def describe(self) -> str:
        """Robot's situation for planner's prompt (on robot: nav_skills status and docking state)."""
        return "docked at the workbench" if self.at == DOCK else f"at {self.at}, not docked"

    def state(self) -> dict:
        return {"at": self.at, "items": dict(self.items), "bucket": self.bucket}

    def __str__(self) -> str:
        return json.dumps(self.state())
