"""Look-alike colour check (scene.confirm_colours) against a fake VLM: no server."""
import re
from types import SimpleNamespace

from butler_agent.catalog import Catalog
from butler_agent.scene import holds_after, Looks, skill_result, vlm_scene

PENS = {"pens": {"describe": "pens (thin sticks)",
                 "items": {"orange pen": "orange", "purple pen": "purple", "pink pen": "pink"}}}


class FakeVlm:
    """Answers "where is it?" from a scene and color lists from per-place text; counts colour questions.

    Follow-ups: "can you see one?" yes for items the scene places; "tray or table?" tray only for items in the tray.
    """

    def __init__(self, where: dict, colours: dict):
        self.where, self.colours, self.colour_questions = where, colours, 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        text = kw["messages"][0]["content"][1]["text"]
        if "List the colour" in text:
            self.colour_questions += 1
            place = "cup" if "inside a cup" in text else "table"
            answer = self.colours[place]
            if answer is None:
                raise ConnectionError("server down")
        elif "Is the bucket standing" in text:
            answer = "outside"
        elif "Can you see one" in text:
            item = re.search(r"Look carefully for an? (.+?)(?: \(.*?\))?\. Can you see one", text).group(1)
            answer = "yes" if self.where.get(item, "none") != "none" else "no"
        elif "Answer tray or table" in text:
            item = re.search(r"Look closely at the (.+?)(?: \(.*?\))?\. Is it lying inside", text).group(1)
            answer = "tray" if self.where.get(item) == "tray" else "table"
        else:
            answer = self.where.get(re.search(r"Where is the (.+?)\?", text).group(1), "none")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answer))])


def scene_with(where: dict, colours: dict):
    catalog = Catalog.from_skills(["bedroom"], {f"tidy_{n.replace(' ', '_')}": {"task": f"Put the {n} in the cup"}
                                                for n in ("orange pen", "purple pen", "pink pen", "spoon")})
    looks = Looks(containers={"cup": "a cup", "bucket": "a bucket", "tray": "a tray", "table": "the table"},
                  colours=PENS)
    vlm = FakeVlm(where, colours)
    return vlm_scene(vlm, "fake", b"\xff\xd8", catalog, looks), vlm


def test_look_alike_dropped_when_its_colour_isnt_named() -> None:
    scene, vlm = scene_with({"orange pen": "table", "purple pen": "table", "pink pen": "table", "spoon": "table"},
                            {"table": "purple, orange, white"})
    assert scene.items == {"orange pen": "table", "purple pen": "table", "spoon": "table"}
    assert vlm.colour_questions == 1


def test_single_pen_per_place_not_questioned() -> None:
    scene, vlm = scene_with({"orange pen": "table", "purple pen": "cup"}, {"table": "none", "cup": "none"})
    assert scene.items == {"orange pen": "table", "purple pen": "cup"} and vlm.colour_questions == 0


def test_colour_question_error_keeps_sightings() -> None:
    scene, _ = scene_with({"orange pen": "cup", "pink pen": "cup"}, {"cup": None})
    assert scene.items == {"orange pen": "cup", "pink pen": "cup"}


def test_tray_scene_question_and_answer() -> None:
    """Erasers into the tray, screwdriver into the bucket (located in the tray): tray is an answer."""
    skills = {"tidy_pink_eraser": {"task": "Put the pink eraser in the tray"},
              "tidy_screwdriver": {"task": "Put the screwdriver in the bucket"},
              "place_bucket": {"task": "Lift bucket with both hands and place it in the blue tray"}}
    catalog = Catalog.from_skills(["bedroom"], skills)
    looks = Looks(containers={"cup": "a cup", "bucket": "a bucket", "tray": "a tray", "table": "the table"})
    vlm = FakeVlm({"pink eraser": "tray", "screwdriver": "bucket"}, {})
    asked = []
    create = vlm.chat.completions.create
    vlm.chat.completions.create = lambda **kw: (asked.append(kw["messages"][0]["content"][1]["text"]), create(**kw))[1]
    scene = vlm_scene(vlm, "fake", b"\xff\xd8", catalog, looks)
    where = next(q for q in asked if "Where is the pink eraser?" in q)

    assert "with a bucket and a tray on it" in where
    assert "tray (lying inside a tray, within its walls, outside the bucket)" in where
    assert "cup" not in where
    assert scene.items == {"pink eraser": "tray", "screwdriver": "bucket"}
    assert "in the tray: pink eraser" in scene.text() and "in the bucket: screwdriver" in scene.text()


def test_lower_tray_results_and_hold() -> None:
    """lower_tray from lift_tray's hold: only a success lets go; every other ending keeps holding tray."""
    cat = Catalog.from_skills([], {"lift_tray": {"task": "Lift the tray"}, "lower_tray": {"task": "Put the tray down"}})
    done = skill_result("lower_tray", {}, "lower_tray", "succeeded", 16, "", cat, None)
    assert done == "succeeded: lower_tray in 16 s: the tray is set down on the workbench, arms back at rest."
    assert not holds_after("lower_tray", done)

    for outcome in ("stalled", "timeout", "canceled"):
        result = skill_result("lower_tray", {}, "lower_tray", outcome, 45, "", cat, None)
        assert result.startswith(f"{outcome}: lower_tray after 45 s: the arms stopped where they are and still hold")
        assert holds_after("lower_tray", result)

    refused = skill_result("lower_tray", {}, "lower_tray", "refused", 0, "not docked: 40 cm from the dock", cat, None)
    assert refused == "refused: lower_tray: not docked: 40 cm from the dock. The arms still hold the tray."
    assert holds_after("lower_tray", refused) and holds_after("lower_tray", "timeout: lower_tray gave no result")
