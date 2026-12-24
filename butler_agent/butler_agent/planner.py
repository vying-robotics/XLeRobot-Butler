"""Planner: language model turns a request into tool calls, reads each result, and ends with a spoken reply.

    python3 -m butler_agent.planner "Put the orange pen in the cup"          # mock world
    ros2 run butler_agent planner "Put the orange pen in the cup" --executor ros \
        --base-url http://<workstation>:8000/v1                              # robot: asks before each motion step

Any OpenAI-compatible server: vLLM with Qwen3-VL on the workstation (serve_planner.sh), or a hosted model by URL.
Executor:
    mock world (world.py), or robot / twin through ROS (ros_executor.py:
        RunSkill goals, nav_skills services, head camera + VLM).
    On robot, each motion step waits for person's yes unless --no-confirm
Tool calls run one at a time, in order:
    after one that doesn't succeed, the rest of that turn is skipped
    and model is told so (robot actions depend on each other's results).
A reply with question in it continues dialogue when an answer comes back (speech, or scripted in evaluation):
    logged as an ask_user step, as if model had called the tool.
Conversation mode (conversation.py): run() takes earlier turns' messages (history), and notes add to system prompt.
Tray guard: while arms hold tray, a reply without motion that says tray was released or put down isn't spoken:
    model is asked once more with HELD_NOTE (false reply left out of conversation), then STILL_HOLDING replaces it.
"""
import argparse
from dataclasses import dataclass, field
import json
import os
import re
import time

from butler_agent.catalog import Catalog, default_profile, MOTION_TOOLS, SELF_CONFIRMING

SYSTEM = """You are the planner of a two-armed mobile robot butler in a home. You act only through the \
tools. The person can't see your tool calls; they hear your final reply.

How the robot works:
- Arm skills (put_away, place_bucket) and look only work while robot is docked at the workbench.
- To drive anywhere, undock first, then navigate_to. To come back, dock.
- put_away moves one item from workbench table into its own container (listed in the tool). One call per item.
- If look shows that an item isn't on the table, don't run its skill: tell the person you don't see it.
- navigate_to only takes the listed places. If the person names another place, don't drive anywhere and don't \
substitute a listed place: say which places you know.
- A skill's "succeeded" only means the arms came back to rest; it doesn't prove the item moved. Before you tell \
the person that items were put away, call look to check.

Rules:
- Call one tool at a time and read its result before the next.
- If a skill times out or stalls, you may retry it once. Don't retry a refusal: fix its cause (for example dock) \
or report it.
- If request is ambiguous (which item, which place), ask before moving: call ask_user, or end your reply \
with the question. A kind of item ("the eraser", "the pen") while more than one of that kind is on the table \
is ambiguous: ask which one; don't pick one or do them all.
- If request needs something you have no tool, item or place for, don't move: say what you can't do and \
what you can do instead.
- Never invent items, places or results.
- Finish with one or two short sentences for the person: what you did, and anything that failed."""


@dataclass
class Step:
    name: str
    args: dict
    result: str


@dataclass
class Transcript:
    request: str
    steps: list[Step] = field(default_factory=list)
    reply: str = ""
    llm_calls: int = 0
    llm_s: float = 0.0
    stopped: str = ""                       # why loop ended early (tool call limit, model error)
    robot: str = ""                         # "Robot now" the planner was given (location, holding)
    messages: list[dict] = field(default_factory=list, repr=False)   # sent to model, system prompt first

    def to_dict(self) -> dict:
        return {"request": self.request, "robot": self.robot, "reply": self.reply, "llm_calls": self.llm_calls,
                "llm_s": round(self.llm_s, 2), "stopped": self.stopped,
                "steps": [{"name": s.name, "args": s.args, "result": s.result} for s in self.steps]}


FAILED = ("refused", "failed", "timeout", "stalled", "aborted", "canceled", "error")

HELD_NOTE = ("(Robot status, not the person.) You are holding the tray; nothing released it. Call release_tray to hand "
             "it over, or lower_tray only if docked and asked to put it down.")
STILL_HOLDING = "I'm still holding the tray. Shall I hand it to you?"
TRAY = r"\s+(?:you\s+)?(?:the\s+(?:small\s+)?tray|your\s+tray|it)\b"     # object of a release claim
TRAY_GONE = re.compile(
    r"\b(?:I|we)\s+(?:already\s+|just\s+)?(?:released|lowered|handed|gave|placed|dropped)" + TRAY +  # I released it
    r"|\b(?:I've|I have|I had|we've|already|just)\s+(?:already\s+|just\s+)?"                  # I've already put
    r"(?:released|let go of|lowered|handed|given|placed|dropped|put|set)" + TRAY +              # the tray down
    r"|\btray(?:\s+is|\s+was|'s|\s+has been)\s+(?:already\s+|now\s+|back\s+)*"                  # tray is already
    r"(?:on|down|released|handed|given|placed|put|set|with you|in your hands)\b"               # on the workbench
    r"|\byou(?:'ve|\s+have|\s+now\s+have|\s+already\s+have|\s+got|\s+took)\s+(?:the|your)\s+tray\b"
    r"|\bhere(?:'s| is) your tray\b", re.IGNORECASE)
QUESTION = re.compile(r"^(?:do|does|did|have|has|shall|should|can|could|would|will|is|are|may)\b.*\?$", re.IGNORECASE)


def claims_tray_gone(reply: str) -> bool:
    """Reply states tray was released, put down or handed over, or is on the workbench (not "Do you have the tray?")."""
    sentences = re.split(r"(?<=[.!?])\s+", reply.replace("\u2019", "'").strip())
    return any(TRAY_GONE.search(s) for s in sentences if not QUESTION.match(s))


class Planner:
    def __init__(self, client, model: str, catalog: Catalog, executor, max_tool_calls: int = 24,
                 temperature: float = 0.0, max_questions: int = 3, notes: str = ""):
        self.client, self.model, self.executor, self.notes = client, model, executor, notes
        self.tools = catalog.tools()
        self.max_tool_calls, self.temperature, self.max_questions = max_tool_calls, temperature, max_questions

    def run(self, request: str, answer=None, history: list[dict] | None = None) -> Transcript:
        """Plan and act on one request. answer(question) -> person's reply, or None to end on the question.

        history: earlier turns' messages (no system prompt), sent between system prompt and this request.
        """
        t = Transcript(request=request, robot=self.executor.describe() if hasattr(self.executor, "describe") else "")
        system = SYSTEM + (f"\n\n{self.notes}" if self.notes else "") + (f"\n\nRobot now: {t.robot}." if t.robot else "")
        messages = [{"role": "system", "content": system}, *(history or []), {"role": "user", "content": request}]
        t.messages = messages
        corrected = False                   # tray guard asked model again (HELD_NOTE)
        while True:
            start = time.monotonic()
            try:
                response = self.client.chat.completions.create(model=self.model, messages=messages, tools=self.tools,
                                                               tool_choice="auto", temperature=self.temperature)
            except Exception as e:  # noqa: BLE001 - server down or rejected request: end the run, keep transcript
                t.stopped = f"model error: {e}"
                return t
            finally:
                t.llm_calls += 1
                t.llm_s += time.monotonic() - start
            msg = response.choices[0].message
            calls = msg.tool_calls or []
            messages.append({"role": "assistant", "content": msg.content or "",
                             **({"tool_calls": [{"id": c.id, "type": "function",
                                                 "function": {"name": c.function.name,
                                                              "arguments": c.function.arguments}}
                                                for c in calls]} if calls else {})})
            if not calls:
                reply = (msg.content or "").strip()
                if self.false_release(reply, t.steps):
                    if not corrected:
                        corrected = True
                        messages.pop()              # false claim out of conversation: model trusts its replies
                        t.steps.append(Step("tray_guard", {"reply": reply}, HELD_NOTE))
                        messages.append({"role": "user", "content": HELD_NOTE})
                        continue
                    t.steps.append(Step("tray_guard", {"reply": reply}, STILL_HOLDING))
                    reply = messages[-1]["content"] = STILL_HOLDING
                asked = sum(s.name == "ask_user" for s in t.steps)
                if answer is not None and "?" in reply and asked < self.max_questions:
                    heard = answer(reply)
                    if heard:
                        t.steps.append(Step("ask_user", {"question": reply}, heard))
                        messages.append({"role": "user", "content": heard})
                        continue
                t.reply = reply
                return t
            skip = False
            for c in calls:
                try:
                    args, bad = json.loads(c.function.arguments or "{}"), False
                except json.JSONDecodeError:
                    args, bad = {}, True
                if skip:
                    result = "not run: an earlier call in the same turn didn't succeed. Call one tool at a time."
                elif bad:
                    result = "error: arguments aren't valid JSON"
                else:
                    result = self.executor.call(c.function.name, args)
                    skip = len(calls) > 1 and result.startswith(FAILED)
                t.steps.append(Step(c.function.name, args, result))
                messages.append({"role": "tool", "tool_call_id": c.id, "content": result})
            if len(t.steps) >= self.max_tool_calls:
                t.stopped = f"tool call limit ({self.max_tool_calls})"
                return t


    def false_release(self, reply: str, steps: list[Step]) -> bool:
        """Reply of a turn without motion says tray was released or put down while arms still hold it."""
        moved = any(s.name in MOTION_TOOLS for s in steps)
        return not moved and bool(getattr(self.executor, "holding", False)) and claims_tray_gone(reply)


def make_client(base_url: str, api_key: str | None = None):
    from openai import OpenAI
    return OpenAI(base_url=base_url, api_key=api_key or os.environ.get("PLANNER_API_KEY", "none"))


def add_model_args(parser: argparse.ArgumentParser) -> None:
    places, skills = default_profile()
    parser.add_argument("--base-url", default=os.environ.get("PLANNER_BASE_URL", "http://localhost:8000/v1"))
    parser.add_argument("--model", default=os.environ.get("PLANNER_MODEL", "qwen3-vl-8b"))
    parser.add_argument("--places", default=str(places), help="nav_skills places file")
    parser.add_argument("--skills", default=str(skills), help="skill runner skills file")


class Confirming:
    """Executor wrapper: each motion tool call waits for the person's yes (confirmation before motion).

    release_tray asks the person itself (catalog.SELF_CONFIRMING): no second question before it.
    A call the executor says won't move robot (noop: dock while docked) runs without the question.
    """

    def __init__(self, inner, confirm):
        self.inner, self.confirm = inner, confirm

    def call(self, name: str, args: dict) -> str:
        if name in MOTION_TOOLS and name not in SELF_CONFIRMING:
            refusal = getattr(self.inner, "refusal", None)    # checks that need no person come first
            refused = refusal(name, args) if refusal else None
            if refused:
                return refused
            noop = getattr(self.inner, "noop", None)
            if noop and noop(name, args):                      # nothing would move: no question
                return self.inner.call(name, args)
            if not self.confirm(f"{name}({json.dumps(args)})"):
                return "refused: the person didn't allow this step"
        return self.inner.call(name, args)

    def describe(self) -> str:
        return self.inner.describe()

    @property
    def holding(self) -> bool:
        """Arms hold the tray (planner's tray guard)."""
        return bool(getattr(self.inner, "holding", False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("request")
    parser.add_argument("--executor", choices=["mock", "ros"], default="mock",
                        help="mock world, or the robot / twin through ROS (nav_skills, skill runner, head camera)")
    parser.add_argument("--no-confirm", action="store_true", help="ros: run motion steps without asking first")
    parser.add_argument("--assume-docked", action="store_true",
                        help="ros: no localization (bench session), take the robot as docked at the workbench")
    parser.add_argument("--vision-model", default="", help="model for look() (default: --model)")
    add_model_args(parser)
    args = parser.parse_args()

    catalog = Catalog.from_files(args.places, args.skills)
    client = make_client(args.base_url)

    def ask(question: str) -> str | None:
        return input(f"{question}\nanswer> ").strip() or None

    if args.executor == "mock":
        from butler_agent.world import MockWorld
        executor = world = MockWorld(catalog, items={name: "table" for name in catalog.items})
    else:
        from butler_agent.ros_executor import RosExecutor
        import rclpy
        rclpy.init()
        world = None
        executor = RosExecutor(catalog, args.places, vlm=client, vlm_model=args.vision_model or args.model, ask=ask,
                               assume_docked=args.assume_docked)
        print(f"robot: {executor.describe()}")
        if not args.no_confirm:
            executor = Confirming(executor, lambda step: input(f"run {step}? [y/N] ").strip().lower() == "y")

    planner = Planner(client, args.model, catalog, executor)
    try:
        t = planner.run(args.request, answer=ask)
    except KeyboardInterrupt:
        print("\nstopping: skill canceled (arms back to rest), navigation goals canceled")
        getattr(executor, "inner", executor).stop()
        raise SystemExit(130)
    finally:
        if world is None:
            getattr(executor, "inner", executor).close()

    for s in t.steps:
        print(f"  {s.name}({json.dumps(s.args)}) -> {s.result}")

    print(f"reply: {t.reply}" + (f"  [{t.stopped}]" if t.stopped else ""))
    print(f"{t.llm_calls} model calls, {t.llm_s:.1f} s" + (f"; world: {world}" if world is not None else ""))


if __name__ == "__main__":
    main()
