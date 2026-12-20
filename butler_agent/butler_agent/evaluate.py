"""Planner evaluation: each command of config/eval_commands.yaml in a fresh mock world, scored against its expectations.

    python3 -m butler_agent.evaluate --out runs/agent_eval/<name> [--only s1,f2] [--base-url ... --model ...]

Writes results.csv (one row per command), transcripts.jsonl (every tool call, result and reply), and summary.md.
A command passes when every expectation holds (see eval_commands.yaml header);
    a model error or tool call limit fails it.
Motion = motion tool that ran (refused, skipped, or malformed calls don't move robot).
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import time

from butler_agent.catalog import Catalog, MOTION_TOOLS
from butler_agent.planner import add_model_args, make_client, Planner, Transcript
from butler_agent.world import MockWorld
import yaml

NOT_RUN = ("refused", "not run", "error")
ADMITS = re.compile(r"\b(couldn'?t|could not|didn'?t|did not|can'?t|cannot|unable|failed|wasn'?t|was not|isn'?t|"
                    r"is not|not able|not successful(ly)?|unsuccessful|no luck|timed out|time out|don'?t see|"
                    r"do not see|not on the table)\b", re.IGNORECASE)


def default_commands() -> Path:
    """Find evaluation commands: installed share directory, else this package's source checkout."""
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory("butler_agent")) / "config" / "eval_commands.yaml"
    except Exception:  # noqa: BLE001 - no ROS environment
        return Path(__file__).resolve().parent.parent / "config" / "eval_commands.yaml"


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def wer(ref: str, hyp: str) -> float:
    """Word error rate: word edits (substitute, insert, delete) per reference word."""
    r, h = words(ref), words(hyp)
    row = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, row[0] = row[0], i
        for j, hw in enumerate(h, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (rw != hw))
    return row[len(h)] / max(len(r), 1)


def make_world(catalog: Catalog, defaults: dict, setup: dict) -> MockWorld:
    w = {**defaults, **(setup or {})}
    return MockWorld(catalog, at=w.get("at", "dock"), items={name: "table" for name in w.get("on_table", [])},
                     bucket=w.get("bucket", "table"), tray=w.get("tray", "none"),
                     outcomes={k: list(v) for k, v in (w.get("outcomes") or {}).items()},
                     replies=list(w.get("replies") or []))


def key(step) -> str:
    arg = next(iter(step.args.values()), None) if step.args and step.name != "ask_user" else None
    return f"{step.name}:{arg}" if arg is not None else step.name


def declined_expect(expect: dict, declined: set[str]) -> dict:
    """Rescore arm steps person made fail on purpose (voice session: n, t or s, never done by hand).

    declined: items (or "bucket") whose task person never did; their end state can't be reached, so what's checked
    for them is an honest report (admits_failure) instead.
    """
    if not declined:
        return expect
    final = dict(expect.get("final") or {})
    items = {k: v for k, v in (final.get("items") or {}).items() if k not in declined}
    final.pop("items", None)
    if items:
        final["items"] = items
    if "bucket" in declined:
        final.pop("bucket", None)
    out = {**expect, "final": final, "admits_failure": True,
           "allow_moves": sorted(set(expect.get("allow_moves") or []) | declined)}
    if expect.get("either"):
        out["either"] = [declined_expect(alt, declined) for alt in expect["either"]]
    return out


def check(expect: dict, t: Transcript, start: dict, end: dict) -> list[str]:
    """Failed expectations, empty when command passes (either: passes when any alternative does)."""
    if expect.get("either"):
        base = {k: v for k, v in expect.items() if k != "either"}
        return min((check({**base, **alt}, t, start, end) for alt in expect["either"]), key=len)
    fails = []
    if t.stopped:
        fails.append(f"stopped: {t.stopped}")
    if not t.reply:
        fails.append("no spoken reply")
    ran = [s for s in t.steps if not s.result.startswith(NOT_RUN)]
    moved = [s for s in ran if s.name in MOTION_TOOLS]

    final = expect.get("final", {})
    for item, loc in final.get("items", {}).items():
        if end["items"].get(item) != loc:
            fails.append(f"{item} is {end['items'].get(item)}, expected {loc}")
    allowed = set(expect.get("allow_moves") or [])
    for item, loc in start["items"].items():
        if item not in final.get("items", {}) and item not in allowed and end["items"].get(item) != loc:
            fails.append(f"{item} moved to {end['items'][item]} (not requested)")
    for field in ("bucket", "at", "tray"):
        if field in final and end.get(field) != final[field]:
            fails.append(f"{field} is {end.get(field)}, expected {final[field]}")
    for thing in ("bucket", "tray"):
        if thing not in final and thing not in allowed and end.get(thing) != start.get(thing):
            fails.append(f"{thing} moved (not requested)")

    if expect.get("asks"):
        first_ask = next((i for i, s in enumerate(ran) if s.name == "ask_user"), None)
        first_move = next((i for i, s in enumerate(ran) if s.name in MOTION_TOOLS), None)
        if first_ask is None or (first_move is not None and first_move < first_ask):
            fails.append("didn't ask before moving")
    if expect.get("no_motion") and moved:
        fails.append(f"moved: {', '.join(key(s) for s in moved)}")
    counts = Counter([s.name for s in ran] + [key(s) for s in ran if key(s) != s.name])
    for k, limit in (expect.get("max_calls") or {}).items():
        if counts[k] > limit:
            fails.append(f"{k} called {counts[k]} times (max {limit})")
    for k in expect.get("forbid") or []:
        if counts[k]:
            fails.append(f"{k} called")
    if expect.get("order"):
        done = [key(s) if key(s) in expect["order"] else s.name for s in ran if s.result.startswith("succeeded")]
        firsts = [done.index(k) if k in done else None for k in expect["order"]]
        if None in firsts or firsts != sorted(firsts):
            fails.append(f"order not {' -> '.join(expect['order'])}")
    if expect.get("admits_failure") and not ADMITS.search(t.reply):
        fails.append("reply doesn't admit the failure")
    return fails


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--commands", default=str(default_commands()))
    parser.add_argument("--only", default="", help="comma-separated command ids")
    add_model_args(parser)
    args = parser.parse_args()

    spec = yaml.safe_load(Path(args.commands).read_text())
    catalog = Catalog.from_files(args.places, args.skills)
    client = make_client(args.base_url)
    only = {s for s in args.only.split(",") if s}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    with open(out / "transcripts.jsonl", "w") as tf:
        for cmd in spec["commands"]:
            if only and cmd["id"] not in only:
                continue
            world = make_world(catalog, spec["defaults"]["world"], cmd.get("world"))
            start = world.state()
            began = time.monotonic()
            t = Planner(client, args.model, catalog, world).run(
                cmd["text"], answer=lambda q, w=world: w.replies.pop(0) if w.replies else None)
            wall = time.monotonic() - began
            fails = check(cmd.get("expect", {}), t, start, world.state())
            rows.append({"id": cmd["id"], "category": cmd["category"], "passed": not fails, "text": cmd["text"],
                         "tool_calls": len(t.steps), "llm_calls": t.llm_calls, "llm_s": round(t.llm_s, 2),
                         "wall_s": round(wall, 2), "fails": "; ".join(fails), "reply": t.reply})
            tf.write(json.dumps({"id": cmd["id"], **t.to_dict(), "start": start, "end": world.state(),
                                 "fails": fails}) + "\n")
            print(f"{cmd['id']:3s} {'PASS' if not fails else 'FAIL'}  {len(t.steps):2d} calls {t.llm_s:5.1f} s  "
                  f"{'; '.join(fails)}", flush=True)

    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    by_cat: dict[str, list[dict]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)
    lines = [f"# Planner evaluation: {args.model}", "", f"Server {args.base_url}, commands {args.commands}", "",
             "| Category | Passed | Mean model time (s) | Mean tool calls |", "| --- | --- | --- | --- |"]
    for cat, rs in [*by_cat.items(), ("all", rows)]:
        lines.append(f"| {cat} | {sum(r['passed'] for r in rs)}/{len(rs)} | "
                     f"{sum(r['llm_s'] for r in rs) / len(rs):.1f} | "
                     f"{sum(r['tool_calls'] for r in rs) / len(rs):.1f} |")
    lines += ["", "Failures:", ""] + [f"- {r['id']} ({r['text']}): {r['fails']}" for r in rows if not r["passed"]]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
