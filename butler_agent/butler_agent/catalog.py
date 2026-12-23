"""Tool catalog: what planner may call, read from robot profile (places file + skills file).

    places   nav_skills places file (place_names), less docking staging pose (STAGING_PLACES):
                 going to the workbench is dock(), which drives to staging itself (navigate_to there stops ~1 m short)
    items    skills file: tidy_<item> and handover_<item> skills, task "Put the <item> in the <container>"
    bucket   skills file: place_bucket
    tray     skills file: lift_tray (hold ending: arms keep holding small tray until skills/return_to_rest),
             lower_tray (from_hold lift_tray: sets held tray down on the workbench, arms back to rest)

Tools, as OpenAI function-calling schemas (same for local Qwen3-VL, a hosted model, or Claude):
    navigate_to(place)  undock()  dock()  look()  put_away(item)  place_bucket()  lift_tray()  release_tray()
    lower_tray()  ask_user(question)
Planner's final reply is what robot says, so there's no say tool.
Handing over: the tray only. lift_tray holds it (also while driving);
    release_tray asks the person to take it and lets go only after their yes (RELEASE_QUESTION, has_taken),
    so a planner that skips asking can't drop it.
    lower_tray (only with both tray skills) is no handover: it sets tray back down on the workbench,
        only on person's explicit put-down request, while holding and docked.
        A lower that doesn't succeed keeps holding (runner stops arms where they are),
            so release_tray still hands tray over.
    No skill hands over single items yet (handover_<item> skills pass item from left arm to right arm,
        then into its container).
"""
from dataclasses import dataclass, field
from pathlib import Path
import re

import yaml

MOTION_TOOLS = ("navigate_to", "undock", "dock", "put_away", "place_bucket", "lift_tray", "release_tray",
                "lower_tray")
SELF_CONFIRMING = ("release_tray",)   # asks the person itself: no second confirmation before it
STAGING_PLACES = ("workbench_front",)  # nav_skills' docking staging pose: where dock() starts, not a navigate_to place

RELEASE_QUESTION = "Please take the tray from my hands, and tell me when you have it."
MISSED_QUESTION = "I think I missed the tray. Are my grippers empty, so I can lower my arms?"
TAKEN = re.compile(r"\b(yes|yeah|yep|yup|ok|okay|sure|got it|have it|i've got|i got|go ahead|let go|done|ready|"
                   r"i have|i've|i got|got the|have the|taken|took|holding it|release|you can)\b")
NOT_TAKEN = re.compile(r"\b(no|not|wait|hold on|don't|dont|stop)\b")


def has_taken(answer: str | None) -> bool:
    """Person's answer to RELEASE_QUESTION says they hold the tray ("got it", "yes"; not "not yet", "wait")."""
    text = (answer or "").lower()
    return bool(TAKEN.search(text)) and not NOT_TAKEN.search(text)


@dataclass(frozen=True)
class Item:
    skill: str          # skill runner key (tidy_orange_pen, handover_glue_stick)
    container: str      # where the skill puts it (cup, bucket)


@dataclass
class Catalog:
    places: list[str]
    items: dict[str, Item] = field(default_factory=dict)
    bucket_skill: str | None = None
    tray_skill: str | None = None
    lower_skill: str | None = None

    @classmethod
    def from_files(cls, places_file: str | Path, skills_file: str | Path) -> "Catalog":
        places = yaml.safe_load(Path(places_file).read_text())["nav_skills"]["ros__parameters"]["place_names"]
        skills = yaml.safe_load(Path(skills_file).read_text())["skill_runner"]["skills"]
        return cls.from_skills(list(places), skills)

    @classmethod
    def from_skills(cls, places: list[str], skills: dict) -> "Catalog":
        """Map skills file entries to items; a one-arm tidy skill wins over a two-arm handover for the same item.

        Places: navigate_to's, without docking staging pose (STAGING_PLACES).
        """
        cat = cls(places=[p for p in places if p not in STAGING_PLACES])
        for prefix in ("tidy_", "handover_"):
            for name, spec in skills.items():
                if not name.startswith(prefix):
                    continue
                item = name[len(prefix):].replace("_", " ")
                task = spec["task"].rstrip(".")
                container = task.rsplit(" in the ", 1)[1] if " in the " in task else "its place"
                cat.items.setdefault(item, Item(skill=name, container=container))
        if "place_bucket" in skills:
            cat.bucket_skill = "place_bucket"
        if "lift_tray" in skills:
            cat.tray_skill = "lift_tray"
        if "lower_tray" in skills:
            cat.lower_skill = "lower_tray"
        return cat

    def place_refusal(self, place: str | None) -> str | None:
        """Refusal of navigate_to(place) for a place it doesn't take, else None."""
        if place in STAGING_PLACES:
            return f"refused: {place} is where docking starts, not a place to go to: call dock to go to the workbench"
        if place not in self.places:
            return f"refused: unknown place '{place}'. Known places: {', '.join(self.places)}"
        return None

    def tools(self) -> list[dict]:
        """Return tools as OpenAI function-calling schemas."""
        tools = [
            _tool("navigate_to", "Drive to a named place in the home. Refused while docked: undock first. "
                                 "Not for the workbench: dock goes there.",
                  place=("string", "Place name", self.places)),
            _tool("undock", "Back out of workbench dock into the room. Needed before navigate_to."),
            _tool("dock", "The way to go to the workbench (the dock, home): drive back to it and dock there. "
                          "Arm skills and look only work while docked."),
            _tool("look", "Look at workbench table with the head camera (only while docked). "
                          "Returns which known items are on the table and in each container, "
                          "and where the bucket is."),
        ]
        if self.items:
            dest = "; ".join(f"{name} -> {it.container}" for name, it in self.items.items())
            tools.append(_tool("put_away", "Pick up one item from workbench table and put it in its container "
                                           f"(only while docked). Items and containers: {dest}.",
                               item=("string", "Item name", list(self.items))))
        if self.bucket_skill:
            tools.append(_tool("place_bucket", "Lift the orange bucket with both hands and place it in the blue "
                                               "tray (only while docked)."))
        if self.tray_skill:
            tools.append(_tool("lift_tray", "Only for requests about the tray: lift the small tray standing on the "
                                            "workbench with both hands and keep holding it (only while docked)."
                                            "While holding it, other arm skills are refused;"
                                            "undock and navigate_to still work, to carry it to a named place."))
            tools.append(_tool("release_tray", "Give the held tray to the person. Call it as soon as you are where "
                                               "they are (the workbench unless they named a place): it asks them to "
                                               "take the tray and lets go only after their yes, then the arms go back "
                                               "to rest. Only the tray can be given; no other item."))
            if self.lower_skill:
                tools.append(_tool("lower_tray", "Only when person explicitly asks to put the tray down "
                                                 "(lower, set down or put down the tray): "
                                                 "set held tray down on the workbench and let go, then arms go back "
                                                 "to rest. Only while holding tray and docked at the workbench. "
                                                 "Never to give the tray to a person: release_tray does that."))
        tools.append(_tool("ask_user", "Ask the person a short question and wait for the spoken answer. "
                                       "Use it when the request is ambiguous, before moving.",
                           question=("string", "The question", None)))
        return tools


def _tool(name: str, description: str, **params: tuple[str, str, list[str] | None]) -> dict:
    props = {}
    for pname, (ptype, pdesc, enum) in params.items():
        props[pname] = {"type": ptype, "description": pdesc}
        if enum is not None:
            props[pname]["enum"] = list(enum)
    return {"type": "function",
            "function": {"name": name, "description": description,
                         "parameters": {"type": "object", "properties": props, "required": list(params)}}}


def default_profile() -> tuple[Path, Path]:
    """Places and skills files of butler_bringup: installed share directory, else this repo's checkout."""
    try:
        from ament_index_python.packages import get_package_share_directory
        config = Path(get_package_share_directory("butler_bringup")) / "config"
    except Exception:  # noqa: BLE001 - no ROS environment (planner evaluation on the workstation)
        config = Path(__file__).resolve().parents[2] / "butler_bringup" / "config"
    return config / "places.yaml", config / "skills.yaml"
