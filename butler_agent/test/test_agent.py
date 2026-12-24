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
    assert cat.items["orange pen"].container == "tray"
    assert cat.items["screwdriver"].container == "bucket"
    assert cat.bucket_skill == "place_bucket"
    names = [t["function"]["name"] for t in cat.tools()]
    lower = ["lower_tray"] if cat.lower_skill else []
    assert names == ["navigate_to", "undock", "dock", "look", "put_away", "place_bucket", "lift_tray", "release_tray",
                     *lower, "ask_user"]
    put_away = next(t for t in cat.tools() if t["function"]["name"] == "put_away")
    assert "orange pen" in put_away["function"]["parameters"]["properties"]["item"]["enum"]


def test_workbench_is_dock_not_a_navigate_to_place() -> None:
    cat = catalog()
    tools = {t["function"]["name"]: t["function"] for t in cat.tools()}
    places = tools["navigate_to"]["parameters"]["properties"]["place"]["enum"]
    assert "workbench_front" not in places and "living_room" in places      # staging pose: dock() goes there
    assert tools["dock"]["description"].startswith("The way to go to the workbench (the dock, home)")
    assert "Not for the workbench: dock goes there." in tools["navigate_to"]["description"]

    w = world()
    assert w.call("undock", {}) == "succeeded: undocked, at workbench_front"
    assert w.describe() == "at workbench_front, not docked"                 # still reported where it is
    assert w.call("navigate_to", {"place": "workbench_front"}) == \
        "refused: workbench_front is where docking starts, not a place to go to: call dock to go to the workbench"
    assert w.at == "workbench_front" and w.call("dock", {}) == "succeeded: docked at the workbench"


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
    assert w.items["orange pen"] == "tray"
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
    assert "in the tray: orange pen" in w.call("look", {})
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
    assert len(spec["commands"]) == 23 and len({c["id"] for c in spec["commands"]}) == 23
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


class FakeVLM:
    """chat.completions.create() for camera check: answer(question text) -> reply; records questions."""

    def __init__(self, answer):
        self.answer, self.questions = answer, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        text = kw["messages"][0]["content"][1]["text"]
        self.questions.append(text)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.answer(text)))])


def tray_looks():
    from butler_agent.scene import Looks
    looks = Looks.load(Path(__file__).resolve().parents[1] / "config" / "looks.yaml")
    assert looks.scene == "tray"
    return looks


def test_look_asks_only_about_the_bench_scene() -> None:
    from butler_agent.scene import vlm_scene
    fake = FakeVLM(lambda q: "inside" if "standing inside the tray" in q else "yes" if "Can you see one" in q
                   else "table")
    scene = vlm_scene(fake, "m", b"jpeg", catalog(), tray_looks())
    asked = [q.split("Where is the ")[1].split("?")[0] for q in fake.questions if "Where is the " in q]

    assert sorted(asked) == ["glue stick", "pink eraser", "screwdriver", "white eraser"]   # no pens, spoon, fork
    assert all("cup" not in q for q in fake.questions if "Where is the " in q)              # no cup on the bench
    assert scene.bucket == "tray" and set(scene.items) == set(asked)


def test_look_follow_ups_tray_or_table_and_can_you_see_one() -> None:
    from butler_agent.scene import vlm_scene

    def answer(q):
        if "Where is the pink eraser" in q:
            return "tray"                       # lying next to the tray
        if "Where is the" in q:
            return "table"                      # white eraser, glue stick, screwdriver
        if "Is it lying inside" in q:
            return "table"                      # tray-or-table: pink eraser is beside the tray
        if "Can you see one" in q:
            return "no" if "glue stick" in q or "screwdriver" in q else "yes"   # absent: dropped
        return "inside"

    scene = vlm_scene(FakeVLM(answer), "m", b"jpeg", catalog(), tray_looks())
    assert scene.items == {"pink eraser": "table", "white eraser": "table"}
    assert "pink eraser" in scene.confirmed


def test_check_after_skill_keeps_the_tray_or_table_answer() -> None:
    from butler_agent.scene import checked_scene

    def answer(q):
        if "Where is the pink eraser" in q:
            return "tray"
        if "Is it lying inside" in q:
            return "table"                      # follow-up: beside the tray
        if "maybe sticking out" in q:
            return "yes"                        # lenient after-skill question must not overrule the follow-up
        return "yes" if "Can you see one" in q else "none"
    scene = checked_scene(FakeVLM(answer), "m", b"jpeg", catalog(), tray_looks(), "put_away", {"item": "pink eraser"})
    assert scene.items["pink eraser"] == "table"


def test_skill_that_never_moved_says_so() -> None:
    from butler_agent.scene import Scene, skill_result
    cat = catalog()
    detail = "arms never left rest in 15 s"

    done = skill_result("place_bucket", {}, "place_bucket", "stalled", 27, detail, cat, Scene(bucket="tray"))
    assert done.startswith("stalled: place_bucket never moved the arms (arms never left rest in 15 s): the robot "
                           "did nothing. The camera shows the bucket in the tray already")

    not_done = skill_result("place_bucket", {}, "place_bucket", "stalled", 27, detail, cat, Scene(bucket="table"))
    assert "never moved the arms" in not_done and "already" not in not_done

    moved = skill_result("place_bucket", {}, "place_bucket", "stalled", 27, "arm stopped away from rest", cat,
                         Scene(bucket="table"))
    assert moved.startswith("stalled: place_bucket after 27 s")


def test_confirmation_comes_after_the_executors_own_refusal() -> None:
    from butler_agent.planner import Confirming
    asked = []

    class Inner:
        def refusal(self, name, args):
            return "refused: the camera didn't see the pink eraser" if args.get("item") == "pink eraser" else None

        def call(self, name, args):
            return "succeeded"

    acting = Confirming(Inner(), lambda step: asked.append(step) or True)
    assert acting.call("put_away", {"item": "pink eraser"}).startswith("refused: the camera didn't see")
    assert asked == []                          # not put to the person
    assert acting.call("put_away", {"item": "white eraser"}) == "succeeded" and len(asked) == 1
    assert acting.call("look", {}) == "succeeded" and len(asked) == 1            # look isn't motion


def test_dock_while_docked_runs_without_asking() -> None:
    from butler_agent.planner import Confirming
    asked = []
    w = world()                                  # starts docked
    acting = Confirming(w, lambda step: asked.append(step) or False)    # person would say no
    assert acting.call("dock", {}) == "succeeded: already docked at the workbench" and asked == []
    assert acting.call("undock", {}).startswith("refused: the person didn't allow") and asked == ["undock({})"]


def test_transcript_records_robot_state() -> None:
    from butler_agent.planner import Transcript
    assert Transcript(request="Put the glue stick away.", robot="docked at the workbench").to_dict()["robot"] == \
        "docked at the workbench"


def test_catalog_tray_tools_and_release_answers() -> None:
    from butler_agent.catalog import has_taken
    cat = catalog()
    assert cat.tray_skill == "lift_tray"
    names = [t["function"]["name"] for t in cat.tools()]
    assert "lift_tray" in names and "release_tray" in names
    no_tray = Catalog.from_skills(["living_room"], {"place_bucket": {"task": "Lift bucket"}})
    assert no_tray.tray_skill is None and "lift_tray" not in [t["function"]["name"] for t in no_tray.tools()]
    for yes in ("Got it, thanks.", "Yes.", "I have it", "OK", "I've got it"):
        assert has_taken(yes), yes
    for no in ("Not yet, wait.", "No.", "Hold on", "I don't have it", "(no answer)", "", None):
        assert not has_taken(no), no


def test_world_tray_hold_drive_and_release() -> None:
    w = world(tray="table", replies=["Not yet, wait.", "Got it, thanks."])
    assert w.call("lift_tray", {}).startswith("succeeded: lift_tray in 30 s: the arms are holding the tray up.")
    assert w.holding and w.tray == "held"
    assert w.call("put_away", {"item": "spoon"}).startswith("refused: tidy_spoon: the arms are holding after lift_tray")
    assert w.call("lift_tray", {}).startswith("refused: lift_tray: the arms are holding")
    assert w.call("undock", {}).startswith("succeeded") and w.call("navigate_to", {"place": "living_room"}) == \
        "succeeded: at living_room"                                                  # drives while holding
    assert w.call("release_tray", {}).startswith("refused: the person didn't say they have the tray (heard: Not yet")
    assert w.holding and w.tray == "held"                                            # no drop without a yes
    assert w.call("release_tray", {}) == "succeeded: the person has the tray, arms back at rest"
    assert not w.holding and w.tray == "person" and w.state()["tray"] == "person"
    assert w.call("release_tray", {}).startswith("refused: the arms aren't holding the tray, so nothing")


def test_world_failed_tray_lift_says_nothing_to_deliver() -> None:
    # Test case for driving off without a tray and saying it was handed over
    w = world(tray="table", outcomes={"lift_tray": ["refused"]})
    result = w.call("lift_tray", {})
    assert result.startswith("refused: lift_tray") and "still on the workbench. Don't undock or drive" in result
    assert not w.holding and w.tray == "table"
    assert w.call("release_tray", {}).startswith("refused: the arms aren't holding the tray")


def test_world_tray_lift_that_stops_away_from_rest_still_holds() -> None:
    w = world(tray="none", replies=["Yes."])                     # no small tray at its spot: policy times out
    assert "may still hold the tray" in w.call("lift_tray", {})
    assert w.holding and w.tray == "none"
    assert w.call("place_bucket", {}).startswith("refused: place_bucket: the arms are holding")
    assert w.call("release_tray", {}).startswith("succeeded") and not w.holding and w.tray == "none"
    w = world(tray="table", outcomes={"lift_tray": ["stalled"]})
    w.catalog = catalog()
    assert w.call("lift_tray", {}).startswith("stalled: lift_tray") and w.holding


def test_tray_rules_in_tools_and_release_skips_confirmation() -> None:
    from butler_agent.planner import Confirming
    tools = {t["function"]["name"]: t["function"]["description"] for t in catalog().tools()}
    # tray rules live in the tool descriptions
    assert tools["lift_tray"].startswith("Only for requests about the tray")
    assert "no other item" in tools["release_tray"]

    asked = []
    w = world(tray="table", replies=["Got it."])
    acting = Confirming(w, lambda step: asked.append(step) or True)
    assert acting.call("lift_tray", {}).startswith("succeeded") and asked == ["lift_tray({})"]
    assert acting.call("release_tray", {}).startswith("succeeded") and asked == ["lift_tray({})"]   # asks itself


def test_check_tray_final_state_and_unrequested_lift() -> None:
    carried = [[("lift_tray", {})], [("undock", {})], [("navigate_to", {"place": "living_room"})],
               [("release_tray", {})], "Here's your tray."]
    expect = {"final": {"tray": "person"}, "order": ["lift_tray", "undock", "navigate_to:living_room", "release_tray"]}
    assert run_scored(expect, carried, tray="table", replies=["Got it, thanks."]) == []
    order = "order not lift_tray -> undock -> navigate_to:living_room -> release_tray"
    assert run_scored(expect, carried, tray="table", replies=["Not yet."]) == ["tray is held, expected person", order]
    unasked = [[("lift_tray", {})], "Done."]
    assert run_scored({"no_motion": True}, unasked, tray="table") == ["tray moved (not requested)", "moved: lift_tray"]


def lower_world(**kw) -> MockWorld:
    """Mock world whose catalog has lowering skill (lower_tray, from lift_tray's hold)."""
    w = world(**kw)
    w.catalog.lower_skill = "lower_tray"
    return w


def test_catalog_offers_lower_tray_only_with_both_tray_skills() -> None:
    from butler_agent.catalog import MOTION_TOOLS
    lift, lower = {"task": "Lift the tray and hold it"}, {"task": "Put the tray down"}
    cat = Catalog.from_skills(["living_room"], {"lift_tray": lift, "lower_tray": lower})
    tools = {t["function"]["name"]: t["function"]["description"] for t in cat.tools()}

    assert cat.lower_skill == "lower_tray"
    assert list(tools)[-4:] == ["lift_tray", "release_tray", "lower_tray", "ask_user"]
    assert tools["lower_tray"].startswith("Only when person explicitly asks to put the tray down")
    assert "Never to give the tray to a person: release_tray does that" in tools["lower_tray"]
    assert "lower_tray" in MOTION_TOOLS

    for skills in ({"lift_tray": lift}, {"lower_tray": lower}):              # lowering needs a lift to hold from
        assert "lower_tray" not in [t["function"]["name"] for t in Catalog.from_skills(["living_room"], skills).tools()]


def test_world_lower_tray_only_while_holding_and_docked() -> None:
    w = lower_world(tray="table")
    assert w.call("lower_tray", {}) == \
        "refused: lower_tray: arms aren't holding the tray, so there's nothing to put down"
    assert w.call("lift_tray", {}).startswith("succeeded") and w.holding and w.tray == "held"
    assert w.call("undock", {}).startswith("succeeded")
    assert w.call("lower_tray", {}) == "refused: lower_tray: not docked (dock at the workbench first)"
    assert w.holding and w.tray == "held"

    assert w.call("dock", {}).startswith("succeeded")
    assert w.call("lower_tray", {}) == \
        "succeeded: lower_tray in 16 s: the tray is set down on the workbench, arms back at rest."
    assert not w.holding and w.tray == "table"

    assert w.call("put_away", {"item": "spoon"}).startswith("succeeded: tidy_spoon")    # arm skills work again
    assert w.call("release_tray", {}).startswith("refused: the arms aren't holding the tray")
    assert w.call("lower_tray", {}).startswith("refused: lower_tray: arms aren't holding")


def test_world_lower_tray_that_doesnt_succeed_keeps_holding() -> None:
    w = lower_world(tray="table", outcomes={"lower_tray": ["stalled", "timeout"]}, replies=["Got it."])
    assert w.call("lift_tray", {}).startswith("succeeded")

    result = w.call("lower_tray", {})
    assert result == ("stalled: lower_tray after 21 s (arm stopped away from rest): the arms stopped where they are "
                      "and still hold the tray. release_tray asks the person to take it, then the arms go back to "
                      "rest.")

    assert w.holding and w.tray == "held"
    assert w.call("lower_tray", {}).startswith("timeout: lower_tray after 45 s: the arms stopped") and w.holding
    assert w.call("place_bucket", {}).startswith("refused: place_bucket: the arms are holding after lift_tray")
    assert w.call("release_tray", {}) == "succeeded: the person has the tray, arms back at rest"   # handover as before
    assert not w.holding and w.tray == "person"


def test_lower_tray_is_confirmed_before_it_runs() -> None:
    from butler_agent.planner import Confirming
    asked = []
    w = lower_world(tray="table")
    acting = Confirming(w, lambda step: asked.append(step) or True)
    assert acting.call("lift_tray", {}).startswith("succeeded")
    assert acting.call("lower_tray", {}).startswith("succeeded") and asked == ["lift_tray({})", "lower_tray({})"]
