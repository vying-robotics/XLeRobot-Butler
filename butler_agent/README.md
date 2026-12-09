# butler_agent

Agentic layer of the butler. A language model plans a request into tool calls, reads each result, and finishes with
one or two sentences that the robot speaks. The tools are skills that run today.

| Tool | Runs | Notes |
| --- | --- | --- |
| `navigate_to(place)` | nav_skills `go_to_<place>` | Places from `butler_bringup/config/places.yaml`; refused while docked |
| `undock()`, `dock()` | nav_skills | Arm skills (need to be docked) |
| `look()` | Head camera | Items on the table, in the cup and bucket, where the bucket is |
| `put_away(item)` | Skill runner `RunSkill` (`tidy_<item>`, else `handover_<item>`) | Items and containers from the skills file's task texts |
| `place_bucket()` | Skill runner `RunSkill` (`place_bucket`) | |
| `ask_user(question)` | Speech | A reply with a question in it also asks |

There's no tool to hand an item to a person or take one back: no skill is trained for that yet.
`handover_<item>` skills pass the item from left arm to right, then into its container.

## Layout

| File | Contents |
| --- | --- |
| `butler_agent/catalog.py` | Tool catalog from the profile (places file + skills file), as OpenAI function-calling schemas |
| `butler_agent/planner.py` | Planner loop over any OpenAI-compatible server; CLI |
| `butler_agent/world.py` | Mock world: the tools without robot, with the runner's and nav_skills' wording and refusals |
| `butler_agent/evaluate.py` | Runs `config/eval_commands.yaml` in the mock world and scores it |
| `config/eval_commands.yaml` | 20 commands: single skill, multi-step, failure handling, clarification, refusal |
| `scripts/serve_planner.sh` | vLLM server for Qwen3-VL-8B (FP8) with tool calling, on workstation's 5090 |

ROS executor sends `RunSkill` goals and nav_skills calls behind the same tools. Until
then, planner runs in the mock world only.

## Run

Server runs in conda env `agent` (vLLM 0.35, Python 3.12). It takes about 1.5 min to start and uses about 16 GB:

```bash
butler_agent/scripts/serve_planner.sh                  # http://127.0.0.1:8000/v1, model name qwen3-vl-8b
cd butler_agent
PYTHONPATH=. ~/anaconda3/envs/agent/bin/python -m butler_agent.planner "Put the orange pen in the cup." --mock
PYTHONPATH=. ~/anaconda3/envs/agent/bin/python -m butler_agent.evaluate --out <runs>/agent_eval/<name>
```

`--base-url` and `--model` (or `PLANNER_BASE_URL`, `PLANNER_MODEL`, `PLANNER_API_KEY`) switch to another
OpenAI-compatible server, such as a hosted model. `--places` and `--skills` take another profile.

## Design

- **One tool call at a time.** If the model sends several calls in one turn, they run in order. After one that
  doesn't succeed, rest are skipped and the model is told why.
- **Planner knows where the robot is.** The prompt says whether it's docked or at which place; on the robot, this
  comes from nav_skills and docking.
- **Every arm skill result ends with camera's view after the run.** The runner's "succeeded" only means arms
  came back to rest.
- **Ambiguous requests get a question**, through `ask_user` or reply with a question in it. The answer continues
  same dialogue.
- **Unknown places, items, and actions aren't substituted:** planner says what it can do instead.

## Evaluation

Each command starts from a fresh mock world, with scripted failures where the command needs them. It's scored on:
- final state
- no unrequested moves
- asking before moving, when request is ambiguous
- no motion when it should refuse
- at most one retry
- spoken reply admitting a failure

Results: `runs/agent_eval/` in project folder.
