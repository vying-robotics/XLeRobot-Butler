"""Conversation mode: talk with robot; each turn goes to planner with conversation so far.

    ros2 run butler_agent converse
        --base-url http://<workstation>:8000/v1
        --speech-url http://<workstation>:8001/v1
        [--confirm typed|voice|once|none] [--push-to-talk] [--silence-s 1.6] [--greeting "Hi, what can I do?"]

    ros2 run butler_agent converse --mock --typed --confirm none      # desk test: mock world, keyboard, and screen

Loop: listen -> planner plans and acts (tools, as planner CLI) -> reply spoken -> listen again.
    Planner keeps conversation: earlier requests, tool calls, results, and replies go with each new request,
        so a follow-up ("the bucket isn't in the tray", "now the glue stick too") is read in context.
    Oldest turns are dropped past --max-turns, or past ~20k characters (model context is 16k tokens).
    Question in a reply ends turn; person's next words answer it.
    Reply that only promises a robot action ("I will try placing it in the tray again";
        Qwen3-VL-8B does this after a look) gets "Go ahead." once, as person would say it;
        reply after that is the one spoken.

Hands-free by default: listening starts again after each reply, recording ends at a pause (--silence-s);
    --push-to-talk: Enter before each turn, as voice_session.

Motion steps (navigate_to, undock, dock, put_away, place_bucket, lift_tray, lower_tray) and --confirm
    (release_tray asks the person to take the tray itself, whatever --confirm says):
    typed (default): y on keyboard before each, as voice_session --motion;
    voice: robot asks before each ("Shall I put the bucket in the tray?"), spoken yes goes;
    once: robot asks before turn's first motion step, rest of turn goes on;
    none: no confirmation (person watching, Ctrl-C at hand).

No scoring prompts: arm results are runner's outcome plus camera check (ros_executor.py), as planner sees them.
Ends on "goodbye" / "that's all" or Ctrl-C (Ctrl-C cancels running skill and navigation goals).
Log: <out>/conversation.jsonl, one line per turn (heard, steps, reply, times).
Foxglove (demo layout, butler_bringup/config/foxglove_demo_layout.json): latched std_msgs/String topics
    agent/state  listening | thinking | looking | asking | acting | speaking | ended
    agent/heard  what person said (transcript);  agent/reply  what robot says
    agent/step   tool call running ("place_bucket() ...") or done ("place_bucket() -> succeeded: ...")
    Robot: on executor's node. --mock: own node when rclpy is there (layout test without arms).
"""
import argparse
import json
from pathlib import Path
import re
import time

from butler_agent.catalog import Catalog, MOTION_TOOLS
from butler_agent.planner import add_model_args, Confirming, make_client, Planner, Step
from butler_agent.speech import Heard, read_line, TypedVoice, Voice

NOTES = """This is a spoken conversation that goes on after your reply: earlier requests, your tool calls, their \
results and your replies are above. The person may follow up, change their mind, correct you, or answer your \
question. If they say something didn't work (an item or the bucket isn't where you said), call look to see the \
table now, then act on what you see. Act in the same turn: when the person's words call for an action, call the \
tools now, and never end a reply saying what you will do next. A greeting, or a question about what you can do or \
see, gets a short answer without motion; call look first if the answer depends on the table."""

ENDINGS = {"goodbye", "good bye", "bye", "bye bye", "thats all", "that is all", "thats all thanks",
           "thats all thank you", "were done", "we are done", "stop listening", "good night"}
PROMISE = re.compile(r"\b(?:I will|I'll|I am going to|I'm going to|let me)\s+(?:now\s+)?(?:try\s+)?(?:again\s+)?"
                     r"(?:to\s+)?(?:place|put|move|drive|go|dock|undock|navigate|pick|tidy|retry|try|lift|release|give|"
                     r"hand|bring|carry)", re.IGNORECASE)
YES = {"yes", "yeah", "yep", "yup", "sure", "ok", "okay", "go", "please", "correct", "affirmative"}


def normalized(text: str) -> str:
    """Lowercase words only: "That's all." -> "thats all"."""
    return " ".join(re.sub(r"[^a-z ]", "", text.lower().replace("-", " ")).split())


def is_ending(text: str) -> bool:
    """Check whether text ends session ("goodbye", "that's all", "... end session. Goodbye.").

    Not mid-request words: "that's all I need" goes on.
    """
    n = normalized(text)
    return (n in ENDINGS or n.startswith(("goodbye", "bye ")) or n.endswith((" goodbye", " good bye", " bye"))
            or any(p in n for p in ("end session", "end the session", "end conversation", "end the conversation")))


def is_yes(text: str) -> bool:
    n = normalized(text)
    return bool(n) and (n.split()[0] in YES or n.startswith(("go ahead", "do it")))


def promises(reply: str) -> bool:
    """Reply announces a robot action instead of doing it (and doesn't ask a question)."""
    return bool(PROMISE.search(reply)) and not reply.rstrip().endswith("?")


def phrase(name: str, args: dict) -> str:
    """Motion step as words: "put the pink eraser away"."""
    if name == "navigate_to":
        return f"drive to the {str(args.get('place', '')).replace('_', ' ')}"
    if name == "put_away":
        return f"put the {args.get('item', 'item')} away"
    return {"undock": "undock", "dock": "drive back to the dock", "place_bucket": "put the bucket in the tray",
            "lift_tray": "lift the tray", "release_tray": "hand you the tray",
            "lower_tray": "put the tray down"}.get(name, name.replace("_", " "))


class Conversation:
    """Planner with memory: each turn's messages are kept and sent with next request."""

    def __init__(self, planner: Planner, max_turns: int = 8, max_chars: int = 20000):
        self.planner, self.max_turns, self.max_chars = planner, max_turns, max_chars
        self.turns: list[list[dict]] = []

    def history(self) -> list[dict]:
        """Earlier turns' messages, oldest dropped first past max_turns or max_chars."""
        while self.turns and (len(self.turns) > self.max_turns or
                              sum(len(json.dumps(m)) for turn in self.turns for m in turn) > self.max_chars):
            self.turns.pop(0)
        return [m for turn in self.turns for m in turn]

    def turn(self, request: str, answer=None):
        """One request with conversation so far; returns planner's Transcript (with nudge's steps, if any)."""
        t = self.run(request, answer)
        if not t.stopped and promises(t.reply):
            go = self.run("Go ahead.", answer)
            go.request, go.steps = request, t.steps + [Step("nudge", {"reply": t.reply}, "Go ahead.")] + go.steps
            go.llm_calls, go.llm_s = go.llm_calls + t.llm_calls, go.llm_s + t.llm_s
            return go
        return t

    def run(self, request: str, answer=None):
        past = self.history()
        t = self.planner.run(request, answer=answer, history=past)
        new = t.messages[1 + len(past):]
        last = new[-1] if new else {}
        if last.get("role") != "assistant" or last.get("tool_calls"):    # stopped early: close turn for next one
            new.append({"role": "assistant", "content": t.reply or f"(I stopped: {t.stopped})"})
        self.turns.append(new)
        return t


class Confirmer:
    """Confirmation before motion steps, per --confirm; reset() at each turn's start (for once)."""

    def __init__(self, mode: str, voice, status=None):
        self.mode, self.voice, self.asked = mode, voice, False
        self.status = status or Status()

    def reset(self) -> None:
        self.asked = False

    def __call__(self, step: str) -> bool:
        name, _, rest = step.partition("(")
        try:
            args = json.loads(rest[:-1] or "{}")
        except json.JSONDecodeError:
            args = {}
        if self.mode == "typed":
            return read_line(f"  MOTION: {step}  y = go, anything else = refuse > ").strip().lower() == "y"
        if self.mode == "once" and self.asked:
            return True
        self.asked = True
        self.status("state", "asking")
        self.voice.say(f"Shall I {phrase(name, args)}?")
        self.status("state", "listening")
        return is_yes(hear(self.voice, "  yes / no ").text)


class Status:
    """Conversation's state on latched std_msgs/String topics agent/<state|heard|reply|step>; no node: no-op."""

    TOPICS = ("state", "heard", "reply", "step")

    def __init__(self, node=None):
        self.pubs, self.msg = {}, None
        if node is not None:
            from rclpy.qos import DurabilityPolicy, QoSProfile
            from std_msgs.msg import String
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.msg = String
            self.pubs = {k: node.create_publisher(String, f"agent/{k}", latched) for k in self.TOPICS}

    def __call__(self, topic: str, text: str) -> None:
        pub = self.pubs.get(topic)
        if pub is not None:
            pub.publish(self.msg(data=text))


class Reporting:
    """Executor wrapper: each tool call on agent/step (running, then its result) and agent/state."""

    def __init__(self, inner, status: Status):
        self.inner, self.status = inner, status

    def __getattr__(self, name: str):
        return getattr(self.inner, name)           # refusal, describe, ... when inner has them

    def call(self, name: str, args: dict) -> str:
        what = f"{name}({json.dumps(args) if args else ''})"
        self.status("state", "acting" if name in MOTION_TOOLS else "looking" if name == "look" else
                    "asking" if name == "ask_user" else "thinking")
        self.status("step", f"{what} ...")
        result = self.inner.call(name, args)
        self.status("step", f"{what} -> {result}")
        self.status("state", "thinking")
        return result


def hear(voice, cue: str) -> Heard:
    """Listen until something with words in it is heard (hands-free: silence keeps listening)."""
    while True:
        heard = voice.listen(cue=cue)
        if re.search(r"[A-Za-z]", heard.text):
            return heard


def sorry(t) -> str:
    """Spoken reply when planner stopped without one."""
    if t.stopped.startswith("model error"):
        return "Sorry, my planner isn't answering right now."
    return "Sorry, I had to stop there: that took too many steps." if t.stopped else ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--speech-url", default="http://localhost:8001/v1", help="serve_speech.py on workstation")
    parser.add_argument("--typed", action="store_true", help="keyboard and screen instead of microphone and speaker")
    parser.add_argument("--mock", action="store_true", help="mock world (every item on table) instead of robot")
    parser.add_argument("--confirm", choices=["typed", "voice", "once", "none"], default="typed",
                        help="before motion steps: y on keyboard, spoken yes each step or once per turn, or none")
    parser.add_argument("--push-to-talk", action="store_true", help="press Enter before speaking")
    parser.add_argument("--silence-s", type=float, default=1.0, help="pause that ends what person says (s)")
    parser.add_argument("--vad-db", type=float, default=-47.0, help="speech threshold on array channel 1, dBFS")
    parser.add_argument("--greeting", default="", help="spoken at start")
    parser.add_argument("--max-turns", type=int, default=8, help="earlier turns kept in conversation")
    parser.add_argument("--assume-docked", action="store_true", help="robot: no localization (arm-only session)")
    parser.add_argument("--vision-model", default="", help="model for look() (default: --model)")
    parser.add_argument("--out", default=str(Path.home() / "skill_runner_logs" /
                                             f"converse_{time.strftime('%m%d_%H%M')}"))
    add_model_args(parser)
    args = parser.parse_args()

    catalog = Catalog.from_files(args.places, args.skills)
    client = make_client(args.base_url)
    if args.typed:
        voice = TypedVoice()
    else:
        from butler_agent.voice_session import vocabulary
        voice = Voice(make_client(args.speech_url), prompt=vocabulary(catalog), vad_db=args.vad_db,
                      silence_s=args.silence_s, wait_s=60.0, push_to_talk=args.push_to_talk)

    status = Status()                                               # node set below (robot, or mock with rclpy)

    def ask(question: str) -> str:                                  # ask_user tool
        status("state", "asking")
        status("reply", question)
        voice.say(question)
        status("state", "listening")
        heard = hear(voice, "  answer ").text
        status("heard", heard)
        return heard

    robot = node = None
    if args.mock:
        from butler_agent.world import MockWorld
        executor = MockWorld(catalog, items={name: "table" for name in catalog.items}, tray="table", ask=ask)
        try:                                                        # topics for a layout test without arms
            import rclpy
            rclpy.init()
            node = rclpy.create_node("butler_agent_converse_mock")
        except ImportError:
            pass
    else:
        from butler_agent.ros_executor import RosExecutor
        import rclpy
        rclpy.init()
        executor = robot = RosExecutor(catalog, args.places, vlm=client, vlm_model=args.vision_model or args.model,
                                       ask=ask, assume_docked=args.assume_docked, node_name="butler_agent_converse")
        print(f"robot: {executor.describe()}")
        node = executor.node
    status.__init__(node)
    confirmer = Confirmer(args.confirm, voice, status)
    reporting = Reporting(executor, status)
    acting = reporting if args.confirm == "none" else Confirming(reporting, confirmer)
    talk = Conversation(Planner(client, args.model, catalog, acting, notes=NOTES), max_turns=args.max_turns)
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    print(f"conversation mode: {'mock world' if args.mock else 'robot'}, confirm {args.confirm}, "
          f"{'typed' if args.typed else 'push to talk' if args.push_to_talk else 'hands-free'}; "
          f'say "goodbye" or Ctrl-C to end. Log: {out}')

    try:
        for topic in Status.TOPICS[1:]:
            status(topic, "")
        if args.greeting:
            status("state", "speaking")
            status("reply", args.greeting)
            voice.say(args.greeting)
        with open(out / "conversation.jsonl", "a") as log:
            for n in range(1, 10000):
                status("state", "listening")
                heard = hear(voice, f"\n[{n}] ")
                status("heard", heard.text)
                if is_ending(heard.text):
                    status("state", "speaking")
                    status("reply", "Goodbye.")
                    voice.say("Goodbye.")
                    break
                status("state", "thinking")
                confirmer.reset()
                began = time.monotonic()
                t = talk.turn(heard.text)
                think_s = time.monotonic() - began
                for s in t.steps:
                    print(f"    {s.name}({json.dumps(s.args)}) -> {s.result[:150]}")
                status("state", "speaking")
                status("reply", t.reply or sorry(t))
                tts_s = voice.say(t.reply or sorry(t))
                log.write(json.dumps({"turn": n, "heard": heard.text, "speech_s": round(heard.speech_s, 1),
                                      "stt_s": round(heard.stt_s, 2), "turn_s": round(think_s, 1),
                                      "tts_s": round(tts_s, 1), "kept_turns": len(talk.turns),
                                      **t.to_dict()}) + "\n")
                log.flush()
                if args.mock:
                    print(f"    world: {executor}")
    except KeyboardInterrupt:
        if robot is not None:
            robot.stop()
        print("\nstopped" + (": running skill and navigation canceled" if robot is not None else ""))
    finally:
        status("state", "ended")
        if robot is not None:
            import rclpy
            robot.close()
            rclpy.shutdown()
        elif node is not None:
            import rclpy
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
