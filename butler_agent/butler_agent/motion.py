"""Motion session on robot: planner's tools really move it, each motion step after operator confirmation.

For voice_session --motion: same planner, speech and scoring as dry run (dry_run.py), but robot does the work:
    navigate_to, undock, dock   nav_skills, as ros_executor.py (localization, Nav2, docking, nav_skills running;
                                --assume-docked for arm-only sessions without them)
    put_away, place_bucket      skill runner, then camera check (ros_executor.py);
                                afterwards person says what really happened (truth callback),
                                so a wrong camera verdict shows up as in a dry run
    look, ask_user              as ros_executor.py
Confirmation before each motion step: planner.Confirming around this executor (voice_session.py).
Each arm step is logged as dry_run.Act (hands_s = robot's time for it);
    navigation time and person's time at truth prompts are counted too, so planning time excludes them.
"""
import time

from butler_agent.dry_run import Act
from butler_agent.ros_executor import RosExecutor
from butler_agent.world import DOCK

NAV_TOOLS = ("navigate_to", "undock", "dock")


class MotionExecutor(RosExecutor):
    def __init__(self, catalog, places_file, truth=None, **kwargs):
        """Robot's executor; truth(tool, args, skill, result) -> True when task really got done (person's eyes)."""
        super().__init__(catalog, places_file, node_name="butler_agent_motion", **kwargs)
        self.truth = truth
        self.reset()

    def reset(self, at: str = DOCK, outcomes: dict | None = None) -> None:
        """Start a command: no steps yet. Place is real; at and scripted outcomes are dry run's (ignored here)."""
        self.acts: list[Act] = []
        self.nav_s = 0.0          # base moving
        self.person_s = 0.0       # person answering truth prompts
        self.last_scene = None

    def place(self) -> str:
        """Return where robot is, in mock world's terms: dock, a place name, or elsewhere."""
        where = self.describe()
        if where == "docked at the workbench":
            return DOCK
        if where.startswith("at "):
            return where[3:].split(",")[0]
        return "elsewhere"

    def call(self, name: str, args: dict) -> str:
        start = time.monotonic()
        try:
            return super().call(name, args)
        finally:
            if name in NAV_TOOLS:
                self.nav_s += time.monotonic() - start

    def skill(self, tool: str, args: dict, skill: str) -> str:
        start = time.monotonic()
        result = super().skill(tool, args, skill)
        run = self.last_run
        if run is None:                     # refused before runner started: nothing moved, nothing to log
            return result
        robot_s = time.monotonic() - start  # run, reset, and camera check
        did = False
        if run.outcome != "refused":
            asked = time.monotonic()
            did = bool(self.truth(tool, args, skill, result)) if self.truth else result.startswith("succeeded")
            self.person_s += time.monotonic() - asked
        jpeg = self.frame[1] if self.frame else b""
        self.acts.append(Act(tool, dict(args), run.outcome, did, result, robot_s, jpeg))
        return result
