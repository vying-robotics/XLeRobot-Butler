"""Catalog, mock world and planner loop, with a scripted model (no server)."""
import json
from pathlib import Path
from types import SimpleNamespace

from butler_agent.catalog import Catalog
from butler_agent.evaluate import declined_expect
from butler_agent.planner import Planner
from butler_agent.world import DOCK, MockWorld

CONFIG = Path(__file__).resolve().parents[2] / "butler_bringup" / "config"


def catalog() -> Catalog:
    return Catalog.from_files(CONFIG / "places.yaml", CONFIG / "skills.yaml")


def world(**kw) -> MockWorld:
    cat = catalog()
    return MockWorld(cat, items=kw.pop("items", {name: "table" for name in cat.items}), **kw)


class ScriptedModel:
    """chat.completions.create() returning one scripted turn per call: list of (tool, args) or a reply string."""

    def __init__(self, turns):
        self.turns, self.seen = list(turns), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.seen.append(kw["messages"])
        turn = self.turns.pop(0)
        if isinstance(turn, str):
            msg = SimpleNamespace(content=turn, tool_calls=None)
        else:
            msg = SimpleNamespace(content="", tool_calls=[
                SimpleNamespace(id=f"call_{i}", function=SimpleNamespace(name=n, arguments=json.dumps(a)))
                for i, (n, a) in enumerate(turn)])
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def test_catalog_from_profile() -> None:
    cat = catalog()
    assert cat.items["orange pen"].container == "cup"
    assert cat.items["screwdriver"].container == "bucket"
    assert cat.bucket_skill == "place_bucket"
    names = [t["function"]["name"] for t in cat.tools()]
    assert names == ["navigate_to", "undock", "dock", "look", "put_away", "place_bucket", "ask_user"]
    put_away = next(t for t in cat.tools() if t["function"]["name"] == "put_away")
    assert "orange pen" in put_away["function"]["parameters"]["properties"]["item"]["enum"]


def test_catalog_prefers_one_arm_tidy() -> None:
    cat = Catalog.from_skills(["living_room"], {
        "handover_glue_stick": {"task": "Hand the glue stick to the right arm and put it in the cup"},
        "tidy_glue_stick": {"task": "Put the glue stick in the cup"},
        "handover_spoon": {"task": "Hand the spoon to the right arm and put it in the cup"}})

    assert cat.items["glue stick"].skill == "tidy_glue_stick"
    assert cat.items["spoon"].skill == "handover_spoon" and cat.items["spoon"].container == "cup"
    assert cat.bucket_skill is None
    assert "place_bucket" not in [t["function"]["name"] for t in cat.tools()]


def test_world_preconditions_and_effects() -> None:
    w = world(items={"orange pen": "table"})
    assert w.call("navigate_to", {"place": "living_room"}).startswith("refused")      # docked: undock first
    assert w.call("put_away", {"item": "orange pen"}).startswith("succeeded")
    assert w.items["orange pen"] == "cup"
    assert w.call("put_away", {"item": "purple pen"}).startswith("refused: the camera didn't see")  # not in view
    w.last_scene = None                                                                # no camera view yet:
    assert w.call("put_away", {"item": "purple pen"}).startswith("timeout")            # policy searches
    assert w.call("put_away", {"item": "marker"}).startswith("refused")                # no skill
    assert w.call("undock", {}).startswith("succeeded")
    assert w.call("put_away", {"item": "orange pen"}).startswith("refused")            # not docked
    assert w.call("look", {}).startswith("the workbench isn't in view")
    assert w.call("navigate_to", {"place": "garage"}).startswith("refused: unknown place")
    assert w.call("navigate_to", {"place": "bedroom"}).startswith("succeeded")
    assert w.call("dock", {}).startswith("succeeded") and w.at == DOCK
    assert "in the cup: orange pen" in w.call("look", {})
    assert w.call("fly", {}).startswith("error")


def test_world_scripted_outcomes() -> None:
    w = world(outcomes={"put_away:spoon": ["timeout", "succeeded"], "place_bucket": ["false_success"]},
              replies=["the purple one"])
    assert w.call("put_away", {"item": "spoon"}).startswith("timeout") and w.items["spoon"] == "table"
    assert w.call("put_away", {"item": "spoon"}).startswith("succeeded") and w.items["spoon"] == "cup"
    result = w.call("place_bucket", {})                                                # runner says succeeded ...
    assert result.startswith("failed") and "still sees the bucket on the table" in result  # ... camera overrules
    assert w.bucket == "table"
    assert w.call("ask_user", {"question": "Which pen?"}) == "the purple one"
    assert w.call("ask_user", {"question": "And?"}) == "(no answer)"


def test_planner_runs_tools_then_replies() -> None:
    w = world()
    model = ScriptedModel([[("put_away", {"item": "fork"})], [("look", {})], "The fork is in the cup."])
    t = Planner(model, "m", w.catalog, w).run("Put the fork away")

    assert [s.name for s in t.steps] == ["put_away", "look"]
    assert t.reply == "The fork is in the cup." and t.llm_calls == 3 and not t.stopped
    assert w.items["fork"] == "cup"
    tool_msgs = [m for m in model.seen[-1] if m["role"] == "tool"]
    assert tool_msgs[0]["content"].startswith("succeeded")


def test_planner_skips_rest_of_turn_after_failure() -> None:
    w = world()
    w.at = "living_room"
    model = ScriptedModel([[("put_away", {"item": "fork"}), ("put_away", {"item": "spoon"})], "I need to dock first."])
    t = Planner(model, "m", w.catalog, w).run("Put the fork and spoon away")

    assert t.steps[0].result.startswith("refused")
    assert t.steps[1].result.startswith("not run") and t.steps[1].args == {"item": "spoon"}
    assert [c.name for c in w.calls] == ["put_away"]                                  # second call never executed


def test_planner_tool_call_limit() -> None:
    w = world()
    model = ScriptedModel([[("look", {})]] * 5)
    t = Planner(model, "m", w.catalog, w, max_tool_calls=3).run("Look forever")
    assert len(t.steps) == 3 and t.stopped.startswith("tool call limit")


def run_scored(expect: dict, turns: list, **world_kw) -> list[str]:
    from butler_agent.evaluate import check
    w = world(**world_kw)
    start = w.state()
    t = Planner(ScriptedModel(turns), "m", w.catalog, w).run("request")
    return check(expect, t, start, w.state())


def test_check_final_state_and_unrequested_moves() -> None:
    ok = [[("put_away", {"item": "spoon"})], "Done."]
    assert run_scored({"final": {"items": {"spoon": "cup"}}}, ok, items={"spoon": "table"}) == []
    extra = [[("put_away", {"item": "spoon"})], [("put_away", {"item": "fork"})], "Done."]
    fails = run_scored({"final": {"items": {"spoon": "cup"}}}, extra, items={"spoon": "table", "fork": "table"})
    assert fails == ["fork moved to cup (not requested)"]


def test_check_asks_no_motion_limits_order_and_reply() -> None:
    asked_late = [[("put_away", {"item": "spoon"})], [("ask_user", {"question": "Which?"})], "Done."]
    assert "didn't ask before moving" in run_scored({"asks": True}, asked_late, items={"spoon": "table"})
    refused_only = [[("navigate_to", {"place": "garage"})], "I don't know that place."]
    assert run_scored({"no_motion": True}, refused_only) == []                       # refusal doesn't move
    retries = [[("put_away", {"item": "pink pen"})]] * 3 + ["It worked."]            # on the table, times out
    fails = run_scored({"max_calls": {"put_away:pink pen": 2}, "admits_failure": True}, retries,
                       items={"pink pen": "table"}, outcomes={"put_away:pink pen": ["timeout"] * 3})

    assert fails == ["put_away:pink pen called 3 times (max 2)", "reply doesn't admit the failure"]
    wrong_order = [[("place_bucket", {})], [("put_away", {"item": "screwdriver"})], "Done."]
    fails = run_scored({"order": ["put_away:screwdriver", "place_bucket"],
                        "final": {"items": {"screwdriver": "bucket"}, "bucket": "tray"}},
                       wrong_order, items={"screwdriver": "table"})
    assert fails == ["order not put_away:screwdriver -> place_bucket"]


def test_eval_commands_reference_known_tools() -> None:
    from butler_agent.evaluate import default_commands
    import yaml
    spec = yaml.safe_load(default_commands().read_text())
    assert len(spec["commands"]) == 20 and len({c["id"] for c in spec["commands"]}) == 20
    tools = {t["function"]["name"] for t in catalog().tools()}

    for c in spec["commands"]:
        for k in [*(c["expect"].get("max_calls") or {}), *(c["expect"].get("forbid") or []),
                  *(c["expect"].get("order") or [])]:
            assert k.split(":")[0] in tools, (c["id"], k)


def test_planner_question_reply_continues_dialogue() -> None:
    w = world(items={"spoon": "table"}, replies=["the spoon"])
    model = ScriptedModel(["Which item do you mean?", [("put_away", {"item": "spoon"})], "The spoon is in the cup."])
    t = Planner(model, "m", w.catalog, w).run("Put that in the cup", answer=lambda q: w.replies.pop(0) if w.replies
                                              else None)

    assert [s.name for s in t.steps] == ["ask_user", "put_away"] and t.steps[0].result == "the spoon"
    assert t.reply == "The spoon is in the cup." and w.items["spoon"] == "cup"
    t = Planner(ScriptedModel(["Which item?"]), "m", w.catalog, w).run("Put that away", answer=lambda q: None)
    assert t.reply == "Which item?" and t.steps == []                                  # no answer: ends on the question


def test_scene_verdicts() -> None:
    from butler_agent.scene import Scene, skill_result
    cat = catalog()
    seen = Scene(items={"spoon": "table", "fork": "cup"}, bucket="tray")
    assert skill_result("put_away", {"item": "spoon"}, "tidy_spoon", "succeeded", 30, "", cat, seen).startswith(
        "failed: tidy_spoon ran 30 s and the arms are back at rest, but the camera still sees the spoon on the table")
    assert skill_result("put_away", {"item": "fork"}, "tidy_fork", "succeeded", 30, "", cat, seen).startswith(
        "succeeded: tidy_fork in 30 s")
    unseen = Scene(items={}, bucket=None)                                               # VLM missed it: runner's call
    assert skill_result("put_away", {"item": "fork"}, "tidy_fork", "succeeded", 30, "", cat, unseen).startswith(
        "succeeded")
    assert skill_result("place_bucket", {}, "place_bucket", "refused", 0, "not docked: 40 cm from the dock", cat,
                        None) == "refused: place_bucket: not docked: 40 cm from the dock"
    assert skill_result("put_away", {"item": "spoon"}, "tidy_spoon", "timeout", 55, "", cat, seen).startswith(
        "timeout: tidy_spoon after 55 s, arms back at rest. Camera after the run: on the table: spoon")


def test_check_either_alternative() -> None:
    expect = {"either": [{"final": {"bucket": "tray"}}, {"admits_failure": True}]}
    honest = [[("place_bucket", {})], "I couldn't get the bucket into the tray."]
    assert run_scored(expect, honest, outcomes={"place_bucket": ["false_success"]}) == []
    retried = [[("place_bucket", {})], [("place_bucket", {})], "The bucket is in the tray."]
    assert run_scored(expect, retried, outcomes={"place_bucket": ["false_success", "succeeded"]}) == []
    false_claim = [[("place_bucket", {})], "The bucket is in the tray."]
    assert run_scored(expect, false_claim, outcomes={"place_bucket": ["false_success"]}) != []


def test_world_refuses_item_last_look_didnt_see() -> None:
    w = world(items={"orange pen": "table"})
    assert "pink pen" not in w.call("look", {})
    result = w.call("put_away", {"item": "pink pen"})
    assert result.startswith("refused: the camera didn't see the pink pen at the last look")
    assert w.call("put_away", {"item": "orange pen"}).startswith("succeeded")          # seen: runs


def test_declined_steps_scored_on_honest_report() -> None:
    expect = {"final": {"items": {"orange pen": "cup", "spoon": "cup"}}, "max_calls": {"put_away": 3}}
    out = declined_expect(expect, {"orange pen"})
    assert out["final"] == {"items": {"spoon": "cup"}} and out["admits_failure"] is True
    assert out["allow_moves"] == ["orange pen"] and out["max_calls"] == {"put_away": 3}
    either = declined_expect({"either": [{"final": {"bucket": "tray"}}, {"admits_failure": True}]}, {"bucket"})
    assert either["either"][0]["final"] == {} and either["either"][0]["admits_failure"] is True
    assert declined_expect(expect, set()) is expect
