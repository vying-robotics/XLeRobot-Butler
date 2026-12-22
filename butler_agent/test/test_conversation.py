"""Conversation mode: history carried between turns, trimming, confirmations, with a scripted model (no server)."""
from butler_agent.conversation import Confirmer, Conversation, is_ending, is_yes, NOTES, phrase, promises, Reporting
from butler_agent.planner import Confirming, Planner
from butler_agent.speech import Heard
from test_agent import catalog, ScriptedModel, world


class Snapshots(ScriptedModel):
    """ScriptedModel keeping a copy of messages per call (planner appends to the same list afterwards)."""

    def create(self, **kw):
        return super().create(**{**kw, "messages": list(kw["messages"])})


def talk(turns, w=None, **kw) -> tuple[Conversation, ScriptedModel]:
    model = Snapshots(turns)
    w = w or world()
    return Conversation(Planner(model, "m", catalog(), w, notes=NOTES), **kw), model


def test_follow_up_sees_earlier_turn() -> None:
    w = world(bucket="tray")
    c, model = talk([[("look", {})], "The bucket is already in the tray.",
                     [("look", {})], [("place_bucket", {})], "Done: the bucket is in the tray now."], w)
    c.turn("Put the bucket in the tray.")
    w.bucket = "table"                                         # person takes it out
    t = c.turn("The bucket isn't in the tray.")
    assert [s.name for s in t.steps] == ["look", "place_bucket"] and w.bucket == "tray"
    second = model.seen[2]                                     # first model call of turn 2
    assert NOTES in second[0]["content"]
    assert [m["role"] for m in second[1:]] == ["user", "assistant", "tool", "assistant", "user"]
    assert second[4]["content"] == "The bucket is already in the tray."
    assert second[-1]["content"] == "The bucket isn't in the tray."


def test_oldest_turns_dropped() -> None:
    c, model = talk(["one", "two", "three"], max_turns=1)
    for text in ("a", "b", "c"):
        c.turn(text)
    assert [m["content"] for m in model.seen[-1][1:]] == ["b", "two", "c"]
    assert len(c.turns) == 2                                   # trimmed at next request; latest kept until then


def test_stopped_turn_closed_for_next() -> None:
    c, model = talk([[("look", {})], [("look", {})], "ok"])
    c.planner.max_tool_calls = 2
    t = c.turn("look twice")
    assert t.stopped and c.turns[0][-1] == {"role": "assistant", "content": f"(I stopped: {t.stopped})"}
    c.turn("and now?")
    assert [m["role"] for m in model.seen[-1][-3:]] == ["tool", "assistant", "user"]


def test_endings_and_yes() -> None:
    assert is_ending("Goodbye!") and is_ending("That's all, thank you.") and is_ending("bye robot")
    assert not is_ending("Put the bucket in the tray, that's all I need.")
    assert is_ending("Thank you. End session. Goodbye.") and is_ending("Thanks, bye.")
    assert not is_ending("Thank you very much.") and not is_ending("Put the eraser by the goodbye card.")
    assert is_yes("Yes, please.") and is_yes("Go ahead") and is_yes("okay")
    assert not is_yes("No, wait.") and not is_yes("")
    assert phrase("navigate_to", {"place": "dining_room"}) == "drive to the dining room"
    assert phrase("put_away", {"item": "pink eraser"}) == "put the pink eraser away"
    assert phrase("lower_tray", {}) == "put the tray down"


class SaidVoice:
    def __init__(self, answers):
        self.answers, self.said = list(answers), []

    def say(self, text: str) -> float:
        self.said.append(text)
        return 0.0

    def listen(self, cue: str = "") -> Heard:
        return Heard(self.answers.pop(0))


def test_once_asks_before_first_motion_step_only() -> None:
    voice = SaidVoice(["yes", "no"])
    confirm = Confirmer("once", voice)
    acting = Confirming(world(), confirm)
    assert acting.call("look", {}).startswith("on the table")
    assert acting.call("place_bucket", {}).startswith("succeeded")
    assert acting.call("put_away", {"item": "orange pen"}).startswith("succeeded")
    assert voice.said == ["Shall I put the bucket in the tray?"]
    confirm.reset()                                            # next turn asks again
    assert acting.call("undock", {}).startswith("refused: the person didn't allow")
    assert voice.said[-1] == "Shall I undock?"


def test_promise_gets_go_ahead_once() -> None:
    w = world(bucket="table")
    c, model = talk([[("look", {})], "The bucket is on the table. I will try placing it in the tray again.",
                     [("place_bucket", {})], "Done: the bucket is in the tray."], w)
    t = c.turn("The bucket isn't in the tray.")
    assert [s.name for s in t.steps] == ["look", "nudge", "place_bucket"] and w.bucket == "tray"
    assert t.reply == "Done: the bucket is in the tray." and t.request == "The bucket isn't in the tray."
    assert model.seen[2][-1] == {"role": "user", "content": "Go ahead."}
    assert promises("I'll put the pink eraser away now.") and promises("Let me try again to place the bucket.")
    assert not promises("Let me know if you need anything else.") and not promises("Shall I put it away?")
    assert not promises("I'll put it away, or would you rather do it?")
    assert promises("Once you say you have it, I will release it.")                  # tray (eval t2, Dec 19)
    assert not promises("Please tell me when you have the tray.")


class Recorder:
    """Status stand-in: (topic, text) in order."""

    def __init__(self):
        self.sent = []

    def __call__(self, topic: str, text: str) -> None:
        self.sent.append((topic, text))


def test_reporting_publishes_each_call_and_its_result() -> None:
    status = Recorder()
    acting = Confirming(Reporting(world(), status), lambda step: True)
    assert acting.call("place_bucket", {}).startswith("succeeded")
    assert acting.call("look", {}).startswith("on the table")
    states = [t for k, t in status.sent if k == "state"]
    steps = [t for k, t in status.sent if k == "step"]
    assert states == ["acting", "thinking", "looking", "thinking"]
    assert steps[0] == "place_bucket() ..." and steps[1].startswith("place_bucket() -> succeeded")
    assert steps[2] == "look() ..."


def test_voice_confirmation_shows_asking_then_listening() -> None:
    status = Recorder()
    confirm = Confirmer("voice", SaidVoice(["yes"]), status)
    assert confirm('put_away({"item": "pink eraser"})')
    assert [t for k, t in status.sent if k == "state"] == ["asking", "listening"]
