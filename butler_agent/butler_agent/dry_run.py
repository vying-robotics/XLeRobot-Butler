"""Dry run on robot: real head camera and VLM, no motion; person stands in for arms, navigation is simulated.

For testing whole agentic pipeline (speech, planner, camera verdicts) at workbench, robot docked and still:
    navigate_to, undock, dock   mock world's rules and wording (world.py): docking state tracked,
                                scripted failures per command; nav_skills isn't called
    put_away, place_bucket      person asked to do task by hand, or not, and to say what runner would report
                                (hands callback); then camera checks result as after a real skill (scene.py)
    lift_tray, release_tray     lift by the person's hands as above (no camera check);
                                release asks as on the robot, but skills/return_to_rest isn't called
    lower_tray                  put down by person's hands (no camera check), refusals as on the robot
    look                        real head camera + VLM (ros_executor.py)
Each arm step is logged with what person really did, so a wrong camera verdict shows up.
"""
from dataclasses import dataclass, field
from pathlib import Path
import time

from butler_agent.catalog import Catalog
from butler_agent.ros_executor import RosExecutor
from butler_agent.scene import Scene, skill_result
from butler_agent.world import DOCK, MockWorld


@dataclass
class Act:
    tool: str
    args: dict
    outcome: str        # what person said runner would report
    did: bool           # person really did the task
    result: str         # tool result planner got (camera verdict included)
    hands_s: float
    jpeg: bytes = field(default=b"", repr=False)   # head frame the verdict came from

    @property
    def checked(self) -> bool:
        """Camera had a success to confirm or overrule (other outcomes are failures whatever it sees)."""
        return self.outcome == "succeeded"

    @property
    def verdict_ok(self) -> bool:
        """Planner was told succeeded exactly when person really did the task."""
        return self.result.startswith("succeeded") == self.did


class DryRunExecutor(RosExecutor):
    def __init__(self, catalog: Catalog, places_file: str | Path, hands=None, **kwargs):
        """Set up camera and VLM as robot's; hands(tool, args, skill) -> (runner outcome, person did the task)."""
        super().__init__(catalog, places_file, assume_docked=True, node_name="butler_agent_dry_run", **kwargs)
        self.hands = hands
        self.reset()

    def reset(self, at: str = DOCK, outcomes: dict | None = None) -> None:
        """Start a command: simulated place and scripted navigation outcomes as mock world's, no arm steps yet."""
        self.world = MockWorld(self.catalog, at=at, outcomes={k: list(v) for k, v in (outcomes or {}).items()})
        self.acts: list[Act] = []
        self.last_scene = None
        self.holding = False

    def where(self) -> str:
        return self.world.describe()

    def place(self) -> str:
        """Return simulated place in mock world's terms: dock or a place name."""
        return self.world.at

    def stop(self) -> None:
        """Nothing moves."""

    def _navigate_to(self, place: str) -> str:
        return self.world.call("navigate_to", {"place": place})

    def _undock(self) -> str:
        return self.world.call("undock", {})

    def _dock(self) -> str:
        return self.world.call("dock", {})

    def return_to_rest(self) -> tuple[bool, str]:
        return True, "arms back at rest (dry run: nothing moved)"

    def sees_missed_tray(self) -> bool:
        return False                    # person lifts it by hand: hands() says whether they did

    def skill(self, tool: str, args: dict, skill: str) -> str:
        if self.world.at != DOCK:
            return f"refused: {skill}: not docked (dock at the workbench first)"
        start = time.monotonic()
        outcome, did = self.hands(tool, args, skill)
        hands_s = time.monotonic() - start
        scene = None
        jpeg = b""
        if outcome != "refused" and tool not in ("lift_tray", "lower_tray"):
            scene = self.scene(fresh_after=time.monotonic(), check=(tool, args))
            scene = scene if isinstance(scene, Scene) else None
            self.last_scene = scene or self.last_scene
            jpeg = self.frame[1] if self.frame else b""
        detail = "arm stopped away from rest" if outcome == "stalled" else ""
        result = skill_result(tool, args, skill, outcome, hands_s, detail, self.catalog, scene)
        self.acts.append(Act(tool, dict(args), outcome, did, result, hands_s, jpeg))
        return result
