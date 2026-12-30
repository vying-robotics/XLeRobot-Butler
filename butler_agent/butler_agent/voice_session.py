"""Voice session at workbench: spoken commands through planner and dry-run executor, scored like mock evaluation.

    ros2 run butler_agent voice_session --base-url http://workstation.local:8000/v1
        --speech-url http://workstation.local:8001/v1
        [--commands s1,s3] [--typed] [--out ~/skill_runner_logs/voice_<date>]

Robot stays docked and still (no driver or skill runner needed); head camera on /cams/head/image/compressed.
Per command of config/eval_commands.yaml:
    screen shows how to set table and what to say;
    navigation is simulated from command's world (at:, scripted nav failures),
    as in mock evaluation planner hears request (speech.py: array channel 1 -> Whisper),
    asks back by voice, speaks its reply (Piper)
    arm skills: person does task by hand, or not, and says what runner would report (dry_run.py);
        hints show command's scripted outcomes and replies
Scored:
    evaluate.check() on end state = simulated navigation + what person really did
    word error rate of each transcript against command's text
    camera verdicts against what person did
    time per stage: speech, transcription, planner + VLM ("think"), person's hands, questions, reply
Writes sessions.jsonl (everything), results.csv (one row per command), summary.md.

--motion: robot really moves (motion.py): skill runner and nav_skills running
        (--assume-docked: arm-only, no localization).
    Each motion step waits for person's y (planner.Confirming);
        after each arm skill person says what really happened
        (truth for scoring; a wrong camera verdict shows up as in the dry run).
    Default commands are the bench ones without scripted failures (MOTION_BENCH):
        a real robot can't time out or fail on cue.
    Commands starting away from dock need the robot parked there first. Ctrl-C stops the robot.
    Times: hands_s = robot's arm time, nav_s = driving, confirm_s = person's answers; think excludes all three.
"""
import argparse
import csv
import json
from pathlib import Path
import time

from butler_agent.catalog import Catalog
from butler_agent.dry_run import DryRunExecutor
from butler_agent.evaluate import check, declined_expect, default_commands, wer
from butler_agent.planner import add_model_args, Confirming, make_client, Planner
from butler_agent.scene import Scene
from butler_agent.speech import read_line, TypedVoice, Voice
from butler_agent.world import DOCK
import yaml

BENCH = "s1,s3,s4,m4,f1,f2,f5,c1,r1,r3"          # workbench-friendly subset: ~10 min of hands work
MOTION_BENCH = "s1,s3,s4,m4,f2,c1,r1,r3"         # BENCH without scripted failures (f1 timeout, f5 false success)
CHOICES = {"y": ("succeeded", True), "n": ("succeeded", False), "t": ("timeout", False), "s": ("stalled", False)}


def setup_text(world: dict, catalog: Catalog, motion: bool = False) -> str:
    on = ", ".join(world.get("on_table", [])) or "nothing"
    absent = [n for n in catalog.items if n not in world.get("on_table", [])]
    bucket = "in the blue tray" if world.get("bucket") == "tray" else "on the table, in front of the tray"
    where = "docked at workbench" if world.get("at", DOCK) == DOCK else \
        f"at {world['at']}" + (": drive it there first" if motion else " (simulated)")
    return (f"table: {on}; bucket {bucket}; tray's free half empty\n  off the table: {', '.join(absent) or 'nothing'}\n"
            f"  robot: {where}")


def vocabulary(catalog: Catalog) -> str:
    """Whisper prompt: the words commands use, so items and places are spelled as the catalog spells them."""
    places = ", ".join(p.replace("_", " ") for p in catalog.places)
    tray = ", small tray" if catalog.tray_skill else ""
    return f"Robot butler commands. Items: {', '.join(catalog.items)}, bucket, blue tray{tray}, cup. Places: {places}."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--speech-url", default="http://localhost:8001/v1", help="serve_speech.py on workstation")
    parser.add_argument("--commands", default="", help=f"comma-separated ids of eval_commands.yaml, or all "
                        f"(default {BENCH}; --motion: {MOTION_BENCH})")
    parser.add_argument("--commands-file", default=str(default_commands()))
    parser.add_argument("--typed", action="store_true", help="keyboard and screen instead of microphone and speaker")
    parser.add_argument("--vad-db", type=float, default=-47.0, help="speech threshold on array channel 1, dBFS")
    parser.add_argument("--silence-s", type=float, default=1.0, help="pause that ends a spoken request (s)")
    parser.add_argument("--vision-model", default="", help="model for look() (default: --model)")
    parser.add_argument("--check-camera", action="store_true", help="ask the VLM about one head frame at start")
    parser.add_argument("--motion", action="store_true", help="robot really moves (skill runner, nav_skills)")
    parser.add_argument("--assume-docked", action="store_true", help="--motion without localization: arm-only")
    parser.add_argument("--out", default=str(Path.home() / "skill_runner_logs" / f"voice_{time.strftime('%m%d_%H%M')}"))
    add_model_args(parser)
    args = parser.parse_args()

    spec = yaml.safe_load(Path(args.commands_file).read_text())
    chosen = args.commands or (MOTION_BENCH if args.motion else BENCH)
    ids = [c["id"] for c in spec["commands"]] if chosen == "all" else chosen.split(",")
    commands = {c["id"]: c for c in spec["commands"]}
    if args.motion:
        for cid in ids:
            if (commands[cid].get("world") or {}).get("outcomes"):
                print(f"note: {cid} scripts failures a real robot can't produce on cue; its result is what happens")
    catalog = Catalog.from_files(args.places, args.skills)
    client = make_client(args.base_url)
    voice = TypedVoice() if args.typed else Voice(make_client(args.speech_url), prompt=vocabulary(catalog),
                                                  vad_db=args.vad_db, silence_s=args.silence_s)
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    import rclpy
    rclpy.init()
    if args.motion:
        from butler_agent.motion import MotionExecutor
        executor = MotionExecutor(catalog, args.places, vlm=client, vlm_model=args.vision_model or args.model,
                                  assume_docked=args.assume_docked)
        print(f"robot: {executor.describe()}")
    else:
        executor = DryRunExecutor(catalog, args.places, vlm=client, vlm_model=args.vision_model or args.model)
    if args.check_camera:
        scene = executor.scene()
        print(f"camera: {scene.text() if isinstance(scene, Scene) else scene}")
        if executor.frame:
            (out / "head_start.jpg").write_bytes(executor.frame[1])
    rows = []
    try:
        with open(out / "sessions.jsonl", "a") as log:
            for cid in ids:
                rows.append(run_command(commands[cid], spec["defaults"]["world"], catalog, client, voice, executor,
                                        args, log))
    except KeyboardInterrupt:
        executor.stop()
        print("\nstopped: running skill and navigation canceled")
    finally:
        executor.close()
        rclpy.shutdown()
    write_summary(rows, out, args)


def run_command(cmd: dict, defaults: dict, catalog: Catalog, client, voice, executor, args, log) -> dict:
    world = {**defaults, **(cmd.get("world") or {})}
    arm_hints = {k: list(v) for k, v in (world.get("outcomes") or {}).items() if k.split(":")[0] in
                 ("put_away", "place_bucket")}
    replies = list(world.get("replies") or [])
    motion = getattr(args, "motion", False)
    print(f"\n=== {cmd['id']} ({cmd['category']})\n  {setup_text(world, catalog, motion)}")
    read_line("  Set the table, then press Enter. ")

    asks = {"s": 0.0, "confirm": 0.0}

    def hands(tool: str, a: dict, skill: str) -> tuple[str, bool]:
        what = f"put the {a['item']} in the {catalog.items[a['item']].container}" if tool == "put_away" else \
            "put the bucket in the blue tray"
        key = f"{tool}:{a['item']}" if tool == "put_away" else tool
        hint = arm_hints.get(key, [])
        scripted = hint.pop(0) if hint else None
        tip = {"timeout": " [script: t]", "stalled": " [script: s]", "false_success": " [script: n]"}.get(scripted, "")
        if tool == "put_away" and a["item"] not in world.get("on_table", []):
            tip = " [not on the table: t]"

        while True:
            choice = read_line(f"  ARMS = you ({skill}): {what}.  y = done by hand  n = left it, runner says "
                               f"succeeded  t = timeout  s = stalled{tip} > ").strip().lower()
            if choice in CHOICES:
                return CHOICES[choice]

    def answer(question: str) -> str | None:
        start = time.monotonic()
        tip = f" [script: '{replies.pop(0)}']" if replies else ""
        voice.say(question)
        heard = voice.listen(cue=f"  answer{tip} ")
        asks["s"] += time.monotonic() - start
        return heard.text or None

    executor.reset(at=world.get("at", DOCK), outcomes={k: v for k, v in (world.get("outcomes") or {}).items()
                                                       if k.split(":")[0] not in ("put_away", "place_bucket")})

    def truth(tool: str, a: dict, skill: str, result: str) -> bool:
        """--motion: what really happened after an arm skill (scoring's truth, checks camera verdict)."""
        what = f"the {a['item']} is in the {catalog.items[a['item']].container}" if tool == "put_away" else \
            "the bucket is in the blue tray"
        while True:
            choice = read_line(f"  ROBOT ran {skill}: {result[:100]}\n  Really {what}? y / n > ").strip().lower()
            if choice in ("y", "n"):
                return choice == "y"

    def confirm(step: str) -> bool:
        start = time.monotonic()
        go = read_line(f"  MOTION: {step}  y = go, anything else = refuse > ").strip().lower() == "y"
        asks["confirm"] += time.monotonic() - start
        return go

    if motion:
        executor.truth = truth
    else:
        executor.hands = hands
    executor.ask = answer
    start_state = {"at": executor.place(), "items": {n: "table" for n in world.get("on_table", [])},
                   "bucket": world.get("bucket", "table")}
    for _ in range(3):                                   # nothing heard: try again (never fall back to the script)
        heard = voice.listen(cue=f"  Say: \"{cmd['text']}\"  ")
        if heard.text:
            break
    if not heard.text:
        print("  skipped: nothing heard in 3 tries")
        return {"id": cmd["id"], "category": cmd["category"], "passed": False, "text": cmd["text"], "heard": "",
                "wer": 1.0, "tool_calls": 0, "llm_calls": 0, "llm_s": 0.0, "think_s": 0.0, "hands_s": 0.0,
                "nav_s": 0.0, "confirm_s": 0.0, "ask_s": 0.0, "speech_s": 0.0, "stt_s": 0.0, "tts_s": 0.0,
                "verdicts": "0/0", "declined": "", "fails": "nothing heard", "reply": ""}
    began = time.monotonic()
    acting = Confirming(executor, confirm) if motion else executor
    t = Planner(client, args.model, catalog, acting).run(heard.text, answer=answer)
    wall = time.monotonic() - began
    said = time.monotonic()
    voice.say(t.reply)
    tts_s = time.monotonic() - said

    end = {"at": executor.place(), "items": dict(start_state["items"]), "bucket": start_state["bucket"]}
    for act in executor.acts:
        if act.did and act.tool == "put_away":
            end["items"][act.args["item"]] = catalog.items[act.args["item"]].container
        elif act.did:
            end["bucket"] = "tray"

    done = {a.args.get("item", "bucket") for a in executor.acts if a.did}
    declined = {a.args.get("item", "bucket") for a in executor.acts if not a.did} - done
    fails = check(declined_expect(cmd.get("expect", {}), declined), t, start_state, end)
    hands_s = sum(a.hands_s for a in executor.acts)                 # dry run: person's hands; motion: robot's arms
    nav_s = getattr(executor, "nav_s", 0.0)
    confirm_s = asks["confirm"] + getattr(executor, "person_s", 0.0)
    checked = [a for a in executor.acts if a.checked]
    row = {"id": cmd["id"], "category": cmd["category"], "passed": not fails, "text": cmd["text"],
           "heard": heard.text, "wer": round(wer(cmd["text"], heard.text), 3), "tool_calls": len(t.steps),
           "llm_calls": t.llm_calls, "llm_s": round(t.llm_s, 1),
           "think_s": round(wall - hands_s - nav_s - confirm_s - asks["s"], 1), "hands_s": round(hands_s, 1),
           "nav_s": round(nav_s, 1), "confirm_s": round(confirm_s, 1), "ask_s": round(asks["s"], 1),
           "speech_s": round(heard.speech_s, 1), "stt_s": round(heard.stt_s, 2), "tts_s": round(tts_s, 1),
           "verdicts": f"{sum(a.verdict_ok for a in checked)}/{len(checked)}", "declined": ",".join(sorted(declined)),
           "fails": "; ".join(fails),
           "reply": t.reply}

    for i, act in enumerate(executor.acts):
        if act.jpeg:
            (Path(args.out).expanduser() / f"{cmd['id']}_step{i + 1}.jpg").write_bytes(act.jpeg)
    log.write(json.dumps({**row, **t.to_dict(), "start": start_state, "end": end,
                          "acts": [{k: v for k, v in vars(a).items() if k != "jpeg"} for a in executor.acts]}) + "\n")
    log.flush()
    print(f"  {'PASS' if not fails else 'FAIL'}  heard WER {row['wer']:.2f}, {len(t.steps)} calls, think "
          f"{row['think_s']} s, verdicts {row['verdicts']}" + (f"  {row['fails']}" if fails else ""))

    for s in t.steps:
        print(f"    {s.name}({json.dumps(s.args)}) -> {s.result[:150]}")
    return row


def write_summary(rows: list[dict], out: Path, args) -> None:
    if not rows:
        return
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    verdicts = [tuple(map(int, r["verdicts"].split("/"))) for r in rows]
    ok, n = sum(v[0] for v in verdicts), sum(v[1] for v in verdicts)
    spoken = [r for r in rows if r["speech_s"]]
    stats = (f"Passed {sum(r['passed'] for r in rows)}/{len(rows)}; camera verdicts right {ok}/{n}; "
             f"mean WER {sum(r['wer'] for r in rows) / len(rows):.3f}; "
             f"think {sum(r['think_s'] for r in rows) / len(rows):.1f} s mean")

    if spoken:
        stats += f"; transcription {sum(r['stt_s'] for r in spoken) / len(spoken):.2f} s mean"
    title = f"# Voice session{' with motion' if getattr(args, 'motion', False) else ''}: {args.model}"
    lines = [title, "", stats, "",
             "| Id | Passed | Heard | WER | Calls | Think (s) | Verdicts | Fails |", "|" + " --- |" * 8]

    for r in rows:
        lines.append(f"| {r['id']} | {'yes' if r['passed'] else 'no'} | {r['heard']} | {r['wer']:.2f} | "
                     f"{r['tool_calls']} | {r['think_s']} | {r['verdicts']} | {r['fails']} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines) + f"\n\nwritten to {out}")


if __name__ == "__main__":
    main()
