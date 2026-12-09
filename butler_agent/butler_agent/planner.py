"""Planner: language model turns a request into tool calls, reads each result, and ends with a spoken reply.

    ros2 run butler_agent planner "Put the orange pen in the cup" --mock
    python3 -m butler_agent.planner "..." --mock --base-url http://localhost:8000/v1 --model qwen3-vl-8b

Any OpenAI-compatible server: vLLM with Qwen3-VL on the workstation (serve_planner.sh), or a hosted model by URL.
Executor: mock world (--mock) for now; ROS executor handles RunSkill goals and nav_skills services.
Tool calls run one at a time, in order: after one that doesn't succeed, the rest of that turn is skipped
    and model is told so (robot actions depend on each other's results).
A reply with a question in it continues the dialogue when an answer comes back (speech, or scripted in evaluation):
    logged as an ask_user step, as if model had called the tool.
"""
import argparse
from dataclasses import dataclass, field
import json
import os
import time

from butler_agent.catalog import Catalog, default_profile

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
with the question.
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

    def to_dict(self) -> dict:
        return {"request": self.request, "reply": self.reply, "llm_calls": self.llm_calls,
                "llm_s": round(self.llm_s, 2), "stopped": self.stopped,
                "steps": [{"name": s.name, "args": s.args, "result": s.result} for s in self.steps]}


FAILED = ("refused", "failed", "timeout", "stalled", "aborted", "canceled", "error")


class Planner:
    def __init__(self, client, model: str, catalog: Catalog, executor, max_tool_calls: int = 24,
                 temperature: float = 0.0, max_questions: int = 3):
        self.client, self.model, self.executor = client, model, executor
        self.tools = catalog.tools()
        self.max_tool_calls, self.temperature, self.max_questions = max_tool_calls, temperature, max_questions

    def run(self, request: str, answer=None) -> Transcript:
        """Plan and act on one request. answer(question) -> person's reply, or None to end on the question."""
        t = Transcript(request=request)
        system = SYSTEM + (f"\n\nRobot now: {self.executor.describe()}." if hasattr(self.executor, "describe") else "")
        messages = [{"role": "system", "content": system}, {"role": "user", "content": request}]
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


def make_client(base_url: str, api_key: str | None = None):
    from openai import OpenAI
    return OpenAI(base_url=base_url, api_key=api_key or os.environ.get("PLANNER_API_KEY", "none"))


def add_model_args(parser: argparse.ArgumentParser) -> None:
    places, skills = default_profile()
    parser.add_argument("--base-url", default=os.environ.get("PLANNER_BASE_URL", "http://localhost:8000/v1"))
    parser.add_argument("--model", default=os.environ.get("PLANNER_MODEL", "qwen3-vl-8b"))
    parser.add_argument("--places", default=str(places), help="nav_skills places file")
    parser.add_argument("--skills", default=str(skills), help="skill runner skills file")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("request")
    parser.add_argument("--mock", action="store_true", help="mock world (default until the ROS executor exists)")
    add_model_args(parser)
    args = parser.parse_args()

    from butler_agent.world import MockWorld
    catalog = Catalog.from_files(args.places, args.skills)
    world = MockWorld(catalog, items={name: "table" for name in catalog.items})
    planner = Planner(make_client(args.base_url), args.model, catalog, world)
    t = planner.run(args.request, answer=lambda question: input(f"{question}\nanswer> ").strip() or None)
    for s in t.steps:
        print(f"  {s.name}({json.dumps(s.args)}) -> {s.result}")
    print(f"reply: {t.reply}" + (f"  [{t.stopped}]" if t.stopped else ""))
    print(f"{t.llm_calls} model calls, {t.llm_s:.1f} s; world: {world}")


if __name__ == "__main__":
    main()
