"""What head camera sees on workbench, and skill verdicts checked against it.

Same scene for mock world (from its state) and robot (from VLM's answer about head image), so planner reads
    same look() text and same verdicts in evaluation and on robot.
A skill's "succeeded" only means arms came back to rest (no done check configured yet):
    executor looks after run, and the camera's view decides.
    Only a positive contradiction overrules runner (item still seen on table, bucket not in tray):
        an item VLM doesn't see stays runner's call.
vlm_scene():
    head camera JPEG -> Scene,
    one targeted question per item ("Where is the <item>?") to same OpenAI-compatible server as planner (Qwen3-VL).
"""
import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
import re

from butler_agent.catalog import Catalog
import yaml

LOCATIONS = ("table", "cup", "bucket")
BUCKET = "__bucket__"                                     # answers key for the bucket question

WHERE = """This is a robot's head camera, looking down at a workbench with {cup} on it.
Small items may lie on the table: {items}.
Where is the {item}? Answer with one word: table (lying on the table top, outside the containers), \
cup (inside the cup, maybe sticking out), bucket (inside {bucket}), or none (not visible)."""

INSIDE = """This is a robot's head camera, looking down at a workbench. Look at {container}. Is {thing} inside it, \
maybe sticking out? Answer yes or no."""

WHERE_BUCKET = """This is a robot's head camera, looking down at a workbench with {tray} and {bucket}. \
Is the bucket standing inside the tray, with the tray's walls around its base, or outside it (in front of or beside \
the tray, on {table})? Answer inside, outside, or none (no bucket visible)."""

BUCKET_ANSWERS = {"inside": "tray", "outside": "table"}  # bucket in front of tray overlaps it in image: "where?"


@dataclass
class Looks:
    """Descriptions for VLM questions (config/looks.yaml)."""

    containers: dict[str, str] = field(
        default_factory=lambda: {"cup": "a cup", "bucket": "an orange bucket", "tray": "a blue tray",
                                 "table": "the table top"})
    items: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Looks":
        data = yaml.safe_load(Path(path or default_looks()).read_text()) or {}
        looks = cls()
        looks.containers.update(data.get("containers") or {})
        looks.items.update(data.get("items") or {})
        return looks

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
    items: dict[str, str] = field(default_factory=dict)   # item -> table | cup | bucket (items seen)
    bucket: str | None = None                             # table | tray | None (not seen)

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


def skill_result(tool: str, args: dict, skill: str, outcome: str, duration_s: float, detail: str,
                 catalog: Catalog, scene: Scene | None) -> str:
    """Tool result for a finished arm skill: runner's outcome, overruled by camera when it contradicts a success."""
    took = f"after {duration_s:.0f} s" if outcome != "succeeded" else f"in {duration_s:.0f} s"
    view = f" Camera after the run: {scene.text()}" if scene is not None else ""

    if outcome == "succeeded":
        problem = contradiction(tool, args, catalog, scene) if scene is not None else None
        if problem:
            return f"failed: {skill} ran {duration_s:.0f} s and the arms are back at rest, but {problem}.{view}"
        return f"succeeded: {skill} {took}, arms back at rest.{view}"
    if outcome == "refused":
        return f"refused: {skill}: {detail}"
    rest = ", arms back at rest" if outcome in ("timeout", "stalled", "canceled") else ""
    return f"{outcome}: {skill} {took}{rest}" + (f" ({detail})" if detail else "") + f".{view}"


def ask_vlm(client, model: str, jpeg: bytes, question: str) -> str:
    """One-word VLM answer about a head camera JPEG, lower case; "error: ..." when server fails."""
    url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
    try:
        response = client.chat.completions.create(
            model=model, temperature=0.0, max_tokens=5,
            messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                   {"type": "text", "text": question}]}])
    except Exception as e:  # noqa: BLE001 - server down: planner gets the error as the tool result
        return f"error: vision model failed: {e}"
    words = re.findall(r"[a-z]+", (response.choices[0].message.content or "").lower())
    return words[0] if words else ""


def vlm_scene(client, model: str, jpeg: bytes, catalog: Catalog, looks: Looks, items=None) -> Scene | str:
    """Scene from a head camera JPEG: one "where is it?" question per item, asked in parallel."""
    names = list(items if items is not None else catalog.items)
    c = looks.containers
    questions = {n: WHERE.format(cup=c["cup"], bucket=c["bucket"], items=looks.listing(catalog.items), item=n)
                 for n in names}
    if catalog.bucket_skill:
        questions[BUCKET] = WHERE_BUCKET.format(bucket=c["bucket"], tray=c["tray"], table=c["table"])

    with ThreadPoolExecutor(max_workers=max(1, len(questions))) as pool:
        answers = dict(zip(questions, pool.map(lambda q: ask_vlm(client, model, jpeg, q), questions.values())))
    errors = [a for a in answers.values() if a.startswith("error")]
    if errors and len(errors) == len(answers):
        return errors[0]
    bucket = BUCKET_ANSWERS.get(answers.pop(BUCKET, ""))
    return Scene(items={n: a for n, a in answers.items() if a in LOCATIONS}, bucket=bucket)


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

    if tool == "put_away" and scene.items.get(args.get("item")) == "table" and args["item"] in catalog.items:
        item, container = args["item"], catalog.items[args["item"]].container
        desc = f"the {item} ({looks.items[item]})" if item in looks.items else f"the {item}"
        question = INSIDE.format(container=c.get(container, f"the {container}"), thing=desc)
        if ask_vlm(client, model, jpeg, question) == "yes":
            scene.items[item] = container
    return scene
