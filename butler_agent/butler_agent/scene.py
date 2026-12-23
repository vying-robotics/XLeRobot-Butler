"""What head camera sees on workbench, and skill verdicts checked against it.

Same scene for mock world (from its state) and robot (from VLM's answer about head image), so planner reads
    same look() text and same verdicts in evaluation and on robot.
A skill's "succeeded" only means arms came back to rest (no done check configured yet):
    executor looks after run, and the camera's view decides.
    Only a positive contradiction overrules runner (item still seen on table, bucket not in tray):
        an item VLM doesn't see stays runner's call.
vlm_scene():
    head camera JPEG -> Scene,
    one targeted question per item ("Where is the <item>?") to same OpenAI-compatible server as planner (Qwen3-VL);
    look-alikes (two items of one kind reported in one place, looks.yaml colours) kept only if that place's colour
    list names their color: "where is the pink pen?" answered with purple pen's place.
    Only items and containers of the bench scene now (looks.yaml `scene`) are asked about: an absent pink pen was
    "seen" on the table (the pink eraser answered for it, Dec 13).
    An item reported in the tray gets a second question, tray or table: items lying right next to the tray were
    reported in it (6 of 15 test frames); the either-or question got all 11 tray reports right, yes / no 9.
    Every item reported anywhere gets "can you see one?": "where is it?" placed absent items (14 on 15 frames with
    27 real ones); the yes / no question dropped all 14 and kept all 27.
"""
import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
import re

from butler_agent.catalog import Catalog
import yaml

LOCATIONS = ("table", "cup", "bucket", "tray")
BUCKET = "__bucket__"                                     # answers key for the bucket question

WHERE = """This is a robot's head camera, looking down at a workbench with {containers} on it.
Small items may lie on the table: {items}.
Where is the {item}? Answer with one word: table (lying on the table top outside the containers, also when right \
next to one), {options}, or none (not visible)."""

# One option per container in the scene, in this order
OPTIONS = {"cup": "cup (inside {cup}, maybe sticking out)", "bucket": "bucket (inside {bucket})",
           "tray": "tray (lying inside {tray}, within its walls, outside the bucket)"}

ON_TRAY = """This is a robot's head camera, looking down at a workbench. Look closely at {thing}. Is it lying inside \
{tray}, on the tray's bottom between its walls, or on {table} beside the tray? Answer tray or table."""

PRESENT = """This is a robot's head camera, looking down at a workbench. Look carefully for {thing}. Can you see one \
in the picture? Answer yes or no."""

INSIDE = """This is a robot's head camera, looking down at a workbench. Look at {container}. Is {thing} inside it, \
maybe sticking out? Answer yes or no."""

WHERE_BUCKET = """This is a robot's head camera, looking down at a workbench with {tray} and {bucket}. \
Is the bucket standing inside the tray, with the tray's walls around its base, or outside it (in front of or beside \
the tray, on {table})? Answer inside, outside, or none (no bucket visible)."""

BUCKET_ANSWERS = {"inside": "tray", "outside": "table"}  # bucket in front of tray overlaps it in image: "where?"

COLOURS = """This is a robot's head camera, looking down at a workbench. Look at the {kind} {place}. \
List the colour of each one. Answer with colour words only, separated by commas, or none."""

PLACES = {"table": "lying on {table}, outside {cup}, {bucket} and {tray}", "cup": "inside {cup}",
          "bucket": "inside {bucket}", "tray": "lying in {tray}, outside {bucket}"}


@dataclass
class Looks:
    """Descriptions for VLM questions (config/looks.yaml)."""

    containers: dict[str, str] = field(
        default_factory=lambda: {"cup": "a cup", "bucket": "an orange bucket", "tray": "a blue tray",
                                 "table": "the table top"})
    items: dict[str, str] = field(default_factory=dict)
    colours: dict[str, dict] = field(default_factory=dict)  # kind: {describe, items: {item: colour}}
    scenes: dict[str, dict] = field(default_factory=dict)   # name: {items: [...], containers: [...]}
    scene: str | None = None                                # bench scene now; None: every catalog item

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Looks":
        data = yaml.safe_load(Path(path or default_looks()).read_text()) or {}
        looks = cls()
        looks.containers.update(data.get("containers") or {})
        looks.items.update(data.get("items") or {})
        looks.colours.update(data.get("colours") or {})
        looks.scenes.update(data.get("scenes") or {})
        looks.scene = data.get("scene")
        if looks.scene is not None and looks.scene not in looks.scenes:
            raise ValueError(f"looks.yaml: scene '{looks.scene}' isn't one of scenes: {', '.join(looks.scenes)}")
        return looks

    def in_scene(self, catalog: Catalog) -> tuple[list[str], list[str]]:
        """Items to ask about (catalog order) and containers standing on the bench (cup, bucket, tray order)."""
        present = ({it.container for it in catalog.items.values()}
                   | ({"bucket", "tray"} if catalog.bucket_skill else set()))
        if self.scene is None:
            return list(catalog.items), [k for k in OPTIONS if k in present]
        spec = self.scenes[self.scene]
        items = [n for n in catalog.items if n in (spec.get("items") or [])]
        return items, [k for k in OPTIONS if k in (spec.get("containers") or [])]

    def listing(self, names) -> str:
        return ", ".join(f"a {n} ({self.items[n]})" if n in self.items else f"a {n}" for n in names)


def default_looks() -> Path:
    """Find looks.yaml: installed share directory, else this package's source checkout."""
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory("butler_agent")) / "config" / "looks.yaml"
    except Exception:  # noqa: BLE001 - no ROS environment
        return Path(__file__).resolve().parent.parent / "config" / "looks.yaml"


@dataclass
class Scene:
    items: dict[str, str] = field(default_factory=dict)   # item -> table | cup | bucket | tray (items seen)
    bucket: str | None = None                             # table | tray | None (not seen)
    confirmed: set[str] = field(default_factory=set)      # items the tray-or-table question placed (not in text())

    def text(self) -> str:
        where: dict[str, list[str]] = {}
        for item, loc in self.items.items():
            where.setdefault(loc, []).append(item)
        parts = [f"on the table: {', '.join(where.get('table', [])) or 'none of the known items'}"]
        parts += [f"in the {loc}: {', '.join(names)}" for loc, names in where.items() if loc != "table"]
        if self.bucket is not None:
            parts.append(f"the bucket is {'in the blue tray' if self.bucket == 'tray' else 'on the table'}")
        else:
            parts.append("the bucket isn't in view")
        return "; ".join(parts)


def contradiction(tool: str, args: dict, catalog: Catalog, scene: Scene) -> str | None:
    """Camera evidence that a skill reported as succeeded didn't do its job, else None."""
    if tool == "put_away":
        item = args.get("item", "")
        if scene.items.get(item) == "table":
            return f"the camera still sees the {item} on the table"
    if tool == "place_bucket" and scene.bucket == "table":
        return "the camera still sees the bucket on the table, not in the tray"
    return None


def unseen(item: str, scene: Scene | None) -> str | None:
    """Refusal for put_away of an item latest camera view didn't see anywhere; None: go ahead (or no look yet).

    The prompt's rule (don't run a skill for an item look didn't see) didn't hold: on the robot planner
    called put_away twice for an absent pink pen in both bench sessions, then claimed it was still on the table.
    """
    if scene is None or item in scene.items:
        return None
    return (f"refused: the camera didn't see the {item} at the last look ({scene.text()}). Don't run its skill: tell "
            f"the person, or look again if it was just put there")


def skill_result(tool: str, args: dict, skill: str, outcome: str, duration_s: float, detail: str,
                 catalog: Catalog, scene: Scene | None) -> str:
    """Tool result for a finished arm skill: runner's outcome, overruled by camera when it contradicts a success."""
    took = f"after {duration_s:.0f} s" if outcome != "succeeded" else f"in {duration_s:.0f} s"
    view = f" Camera after the run: {scene.text()}" if scene is not None else ""

    if tool == "lift_tray" and outcome == "succeeded":
        return (f"succeeded: {skill} {took}: the arms are holding the tray up. Other arm skills are refused until "
                f"release_tray, which asks the person to take it; undock and navigate_to work while holding it.")
    stopped = outcome in ("timeout", "stalled", "canceled") and "never left rest" not in (detail or "")
    if tool == "lift_tray" and stopped:
        # Hold skills stop where the arms are on every ending (skill runner): no return move to put the tray down.
        return (f"{outcome}: {skill} {took}" + (f" ({detail})" if detail else "") + ": the arms stopped where they "
                "are and may still hold the tray. release_tray asks the person to take it, then the arms go back "
                "to rest.")
    if tool == "lower_tray":
        # From lift_tray's hold: on every ending but success runner stops the arms where they are, still holding.
        if outcome == "succeeded":
            return f"succeeded: {skill} {took}: the tray is set down on the workbench, arms back at rest."
        if outcome == "refused":
            return f"refused: {skill}: {detail}. The arms still hold the tray."
        return (f"{outcome}: {skill} {took}" + (f" ({detail})" if detail else "") + ": the arms stopped where they "
                "are and still hold the tray. release_tray asks the person to take it, then the arms go back to rest.")

    if outcome == "succeeded":
        problem = contradiction(tool, args, catalog, scene) if scene is not None else None
        if problem:
            return f"failed: {skill} ran {duration_s:.0f} s and the arms are back at rest, but {problem}.{view}"
        return f"succeeded: {skill} {took}, arms back at rest.{view}"
    if outcome == "refused":
        return f"refused: {skill}: {detail}"
    if outcome in ("stalled", "timeout") and "never left rest" in (detail or ""):
        # Runner's "arms never left rest": the policy didn't move.
        #   A camera view showing goal already reached is not the robot's doing.
        done = goal_seen(tool, args, catalog, scene) if scene is not None else None
        note = f" The camera shows {done} already: it was like that before, the robot didn't do it." if done else ""
        return f"{outcome}: {skill} never moved the arms ({detail}): the robot did nothing.{note}{view}"
    rest = ", arms back at rest" if outcome in ("timeout", "stalled", "canceled") else ""
    return f"{outcome}: {skill} {took}{rest}" + (f" ({detail})" if detail else "") + f".{view}"


def holds_after(tool: str, result: str) -> bool:
    """Whether a skill result leaves the arms holding.

    lift_tray: success, or stopped away from rest; lower_tray: anything but success (runner keeps its hold).
    """
    if tool == "lower_tray":
        return not result.startswith("succeeded")
    stopped = result.startswith(("timeout", "stalled", "canceled")) and "may still hold" in result
    return tool == "lift_tray" and (result.startswith("succeeded") or stopped)


HOLDING = ("refused: {skill}: the arms are holding after lift_tray: call release_tray first "
           "(it asks the person to take the tray)")


def holding_status(where: str, lower: bool) -> str:
    """Robot's situation while arms hold tray, holding first: planner trusts its own earlier replies otherwise.

    lower: catalog has lower_tray.
    """
    hint = ("release_tray hands it to the person; lower_tray sets it down on the workbench, only when they ask for that"
            if lower else "only release_tray lowers the arms")
    return (f"HOLDING THE TRAY right now (lifted again after any earlier put-down or hand-over; earlier replies about "
            f"releasing it are out of date); {where}; {hint}")


# lower_tray without a lifted tray: nothing to put down
NOT_HOLDING_LOWER = "refused: {skill}: arms aren't holding the tray, so there's nothing to put down"


# release_tray without a lifted tray. Not a success: planner told person they had a tray it never lifted
NOT_HOLDING = ("refused: the arms aren't holding the tray, so nothing was handed over. Tell the person they didn't get "
               "it and why")


def after_failed_lift(result: str) -> str:
    """Add to a lift_tray result that left arms empty that there's nothing to deliver (planner drove off without it)."""
    if holds_after("lift_tray", result):
        return result
    return (f"{result.rstrip('.')}. The tray wasn't lifted: it's still on the workbench. Don't undock or drive to "
            f"deliver it: tell the person it didn't work.")


def goal_seen(tool: str, args: dict, catalog: Catalog, scene: Scene) -> str | None:
    """Return what camera shows of a skill's goal already reached ("the bucket in the tray"), else None."""
    if tool == "put_away" and args.get("item") in catalog.items:
        item = args["item"]
        container = catalog.items[item].container
        return f"the {item} in the {container}" if scene.items.get(item) == container else None
    if tool == "place_bucket" and scene.bucket == "tray":
        return "the bucket in the tray"
    return None


def ask_vlm(client, model: str, jpeg: bytes, question: str, max_tokens: int = 5) -> str:
    """One-word VLM answer about a head camera JPEG, lower case; "error: ..." when server fails."""
    words = ask_vlm_words(client, model, jpeg, question, max_tokens)
    return words if isinstance(words, str) else (words[0] if words else "")


def ask_vlm_words(client, model: str, jpeg: bytes, question: str, max_tokens: int = 20) -> list[str] | str:
    """VLM answer as lower-case words; "error: ..." when server fails."""
    url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
    try:
        response = client.chat.completions.create(
            model=model, temperature=0.0, max_tokens=max_tokens,
            messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                   {"type": "text", "text": question}]}])
    except Exception as e:  # noqa: BLE001 - server down: planner gets the error as the tool result
        return f"error: vision model failed: {e}"
    return re.findall(r"[a-z]+", (response.choices[0].message.content or "").lower())


def confirm_colours(client, model: str, jpeg: bytes, looks: Looks, scene: Scene) -> Scene:
    """Drop look-alike sightings: two or more items of one kind in one place each need their colour in its list."""
    groups: dict[tuple[str, str], list[str]] = {}
    for kind, spec in looks.colours.items():
        for item in spec.get("items", {}):
            if scene.items.get(item) in PLACES:
                groups.setdefault((kind, scene.items[item]), []).append(item)

    groups = {key: names for key, names in groups.items() if len(names) > 1}
    if not groups:
        return scene

    c = looks.containers
    questions = {key: COLOURS.format(kind=looks.colours[key[0]].get("describe", key[0]),
                                     place=PLACES[key[1]].format(**c)) for key in groups}

    with ThreadPoolExecutor(max_workers=len(questions)) as pool:
        answers = dict(zip(questions, pool.map(lambda q: ask_vlm_words(client, model, jpeg, q), questions.values())))

    for (kind, place), names in groups.items():
        named = answers[(kind, place)]
        if isinstance(named, str):                       # VLM error: keep the sightings
            continue
        for item in names:
            if looks.colours[kind]["items"][item] not in named:
                del scene.items[item]
    return scene


TRAY_HELD = ("Look at {tray}. Is a robot gripper holding it up above the table (tilted, close to the camera), or is "
             "the tray resting flat on the table? Answer with one word: held or table.")


def tray_missed(client, model: str, jpeg: bytes, looks: Looks) -> bool:
    """Whether camera shows tray still on the table after lift_tray (runner only knows that arms hold still).

    Unclear or no answer: not missed.
    """
    tray = looks.containers.get("tray", "a blue tray").replace("a ", "the ", 1)
    return ask_vlm(client, model, jpeg, TRAY_HELD.format(tray=tray)) == "table"


def vlm_scene(client, model: str, jpeg: bytes, catalog: Catalog, looks: Looks, items=None) -> Scene | str:
    """Return scene from a head camera JPEG: one "where is it?" question per bench scene item, asked in parallel.

    Items reported in the tray get the tray-or-table question.
    """
    names, present = looks.in_scene(catalog)
    names = list(items) if items is not None else names
    c = looks.containers
    shown = [c[k] for k in present] or [c["cup"]]
    containers = shown[0] if len(shown) == 1 else ", ".join(shown[:-1]) + " and " + shown[-1]
    options = ", ".join(OPTIONS[k].format(**c) for k in present)
    questions = {n: WHERE.format(containers=containers, options=options, items=looks.listing(names), item=n)
                 for n in names}
    if catalog.bucket_skill and "bucket" in present:
        questions[BUCKET] = WHERE_BUCKET.format(bucket=c["bucket"], tray=c["tray"], table=c["table"])

    with ThreadPoolExecutor(max_workers=max(1, len(questions))) as pool:
        answers = dict(zip(questions, pool.map(lambda q: ask_vlm(client, model, jpeg, q), questions.values())))

    errors = [a for a in answers.values() if a.startswith("error")]
    if errors and len(errors) == len(answers):
        return errors[0]

    bucket = BUCKET_ANSWERS.get(answers.pop(BUCKET, ""))
    scene = Scene(items={n: a for n, a in answers.items() if a in LOCATIONS}, bucket=bucket)
    scene = confirm_tray(client, model, jpeg, looks, confirm_present(client, model, jpeg, looks, scene))
    return confirm_colours(client, model, jpeg, looks, scene)


def confirm_present(client, model: str, jpeg: bytes, looks: Looks, scene: Scene) -> Scene:
    """Items reported anywhere: can the VLM see one at all? A "no" drops the item (an error keeps it)."""
    if not scene.items:
        return scene
    questions = {n: PRESENT.format(thing=f"a {n} ({looks.items[n]})" if n in looks.items else f"a {n}")
                 for n in scene.items}
    with ThreadPoolExecutor(max_workers=len(questions)) as pool:
        answers = dict(zip(questions, pool.map(lambda q: ask_vlm(client, model, jpeg, q), questions.values())))
    for n, a in answers.items():
        if a == "no":
            del scene.items[n]
    return scene


def confirm_tray(client, model: str, jpeg: bytes, looks: Looks, scene: Scene) -> Scene:
    """Items reported in the tray: tray or table? A "table" answer moves the item to the table."""
    in_tray = [n for n, loc in scene.items.items() if loc == "tray"]
    if not in_tray:
        return scene
    c = looks.containers
    questions = {n: ON_TRAY.format(thing=f"the {n} ({looks.items[n]})" if n in looks.items else f"the {n}",
                                   tray=c["tray"], table=c["table"]) for n in in_tray}
    with ThreadPoolExecutor(max_workers=len(questions)) as pool:
        answers = dict(zip(questions, pool.map(lambda q: ask_vlm(client, model, jpeg, q), questions.values())))
    for n, a in answers.items():
        if a in ("tray", "table"):                       # VLM error or other word: keep the first answer
            scene.items[n] = a
            scene.confirmed.add(n)
    return scene


def checked_scene(client, model: str, jpeg: bytes, catalog: Catalog, looks: Looks, tool: str,
                  args: dict) -> Scene | str:
    """Scene after a skill; an item seen "on the table" gets a second question: is it inside its container.

    Look-alike distractors (pink pen for orange pen, pink eraser for white) fool "where is it?" now and then.
    The inside question never said yes for an item still on the table,
    so a yes overrules "on the table" without hiding real failures.
    """
    scene = vlm_scene(client, model, jpeg, catalog, looks)
    if not isinstance(scene, Scene):
        return scene
    c = looks.containers

    if (tool == "put_away" and scene.items.get(args.get("item")) == "table" and args["item"] in catalog.items
            and args["item"] not in scene.confirmed):     # tray-or-table already said table: don't overrule it
        item, container = args["item"], catalog.items[args["item"]].container
        desc = f"the {item} ({looks.items[item]})" if item in looks.items else f"the {item}"
        question = INSIDE.format(container=c.get(container, f"the {container}"), thing=desc)
        if ask_vlm(client, model, jpeg, question) == "yes":
            scene.items[item] = container
    return scene
