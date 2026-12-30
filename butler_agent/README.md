# butler_agent

Agentic layer of the butler. A language model plans a request into tool calls, reads each result, and finishes with
one or two sentences that the robot speaks. The tools are skills that run today.

| Tool | Runs | Notes |
| --- | --- | --- |
| `navigate_to(place)` | nav_skills `go_to_<place>` | Places from `butler_bringup/config/places.yaml`; refused while docked |
| `undock()`, `dock()` | nav_skills | Arm skills (need to be docked) |
| `look()` | Head camera (`/cams/head/image/compressed`) + VLM | Items of the bench scene (`config/looks.yaml` `scene`) on the table or in their container, where the bucket is |
| `put_away(item)` | Skill runner `RunSkill` (`tidy_<item>`, else `handover_<item>`) | Items and containers from the skills file's task texts |
| `place_bucket()` | Skill runner `RunSkill` (`place_bucket`) | |
| `lift_tray()` | Skill runner `RunSkill` (`lift_tray`, hold ending) | Small tray arms keep holding, also while driving; other arm skills refused until `release_tray` |
| `release_tray()` | Asks person, then skill runner's `skills/return_to_rest` | Asks "Please take the tray ..." itself and lets go only on a yes; no confirmation before it |
| `lower_tray()` | Skill runner `RunSkill` (`lower_tray`, from `lift_tray` hold) | Offered when skills file has `lower_tray`. Only on explicit put-down request, while holding and docked: sets tray down on the workbench, arms back to rest. Any other ending keeps holding, so `release_tray` still hands it over. Not a handover |
| `ask_user(question)` | Speech | A reply with a question in it also asks |

Only the tray can be handed over: no skill hands over a single item yet. `handover_<item>` skills pass item from left arm to right, then into its container. A tray lift that stops away from rest (timeout, stall, cancel) leaves arms where they are, like a success, so agent treats arms as holding after it too. Tray rules live in the tray tool descriptions: a tray block in the system prompt cost three of the other 20 evaluation commands (runs/agent_eval)

## Layout

| File | Contents |
| --- | --- |
| `butler_agent/catalog.py` | Tool catalog from the profile (places file + skills file), as OpenAI function-calling schemas |
| `butler_agent/planner.py` | Planner loop over any OpenAI-compatible server; CLI |
| `butler_agent/world.py` | Mock world: the tools without robot, with the runner's and nav_skills' wording and refusals |
| `butler_agent/ros_executor.py` | Same tools on robot or twin: nav_skills services and status, skill runner's `RunSkill`, head camera |
| `butler_agent/scene.py` | What the head camera sees (VLM questions) and skill verdicts checked against it |
| `butler_agent/evaluate.py` | Runs `config/eval_commands.yaml` in the mock world and scores it |
| `butler_agent/speech.py` | Push-to-talk or hands-free on the mic array (channel 1) and the speaker, through the speech server |
| `butler_agent/dry_run.py` | Executor with no motion: simulated navigation, person does arm skills, camera checks |
| `butler_agent/voice_session.py` | Spoken evaluation commands through planner and dry run, scored |
| `butler_agent/conversation.py` | Conversation mode: talk freely, planner keeps the conversation across turns |
| `config/eval_commands.yaml` | 23 commands: single skill, multi-step, failure handling, clarification, refusal, tray |
| `config/looks.yaml` | What items and containers look like, for VLM questions; bench scenes (items and containers set up) |
| `scripts/serve_planner.sh` | vLLM server for Qwen3-VL-8B (FP8) with tool calling, on workstation's 5090 |
| `scripts/serve_speech.py` | Whisper transcription and Piper voice as OpenAI audio routes, on workstation's CPU |


## Run

Server runs in conda env `agent` (vLLM 0.35, Python 3.12). It takes about 1.5 min to start and uses about 16 GB:

```bash
butler_agent/scripts/serve_planner.sh                  # http://127.0.0.1:8000/v1, model name qwen3-vl-8b
cd butler_agent
PYTHONPATH=. ~/anaconda3/envs/agent/bin/python -m butler_agent.planner "Put the orange pen in the cup."   # mock world
PYTHONPATH=. ~/anaconda3/envs/agent/bin/python -m butler_agent.evaluate --out <runs>/agent_eval/<name>
```

`--base-url` and `--model` (or `PLANNER_BASE_URL`, `PLANNER_MODEL`, `PLANNER_API_KEY`) switch to another OpenAI-compatible server, such as a hosted model. `--places` and `--skills` take another profile.`workstation.local` in examples is the GPU workstation serving the planner and speech: use its hostname or IP.

On robot (Jetson, with `pip install openai`): driver and skill runner running, plus localization, Nav2, docking and nav_skills (`ui.launch.py`) for the navigation tools. Serve model to the LAN with `PLANNER_HOST=0.0.0.0 scripts/serve_planner.sh`, then:

```bash
ros2 run butler_agent planner "Put the orange pen in the cup." --executor ros --base-url http://workstation.local:8000/v1
```

Each motion step waits for `y` (`--no-confirm` to skip); a step the executor refuses anyway (item the camera didn't see, unknown place) is refused before person is asked. Ctrl-C cancels running skill (arms back to rest) and every navigation goal. `--assume-docked` is for arm-only sessions without localization (runner's `check_docked` off): robot counts as docked.

## Voice session (no motion)

The whole pipeline at workbench with the robot docked and still: spoken request, plan, questions back by voice, camera verdicts, spoken reply. Navigation is simulated (mock world's rules and wording). Arm skills ask person to do the task by hand, or not, and to say what the runner would report, so the camera verdict can be checked against what really happened. No driver or skill runner is needed, only the head camera on `/cams/head/image/compressed`.

```bash
# workstation (conda env agent; faster-whisper, piper-tts, voice in ~/.local/share/piper)
PLANNER_HOST=0.0.0.0 butler_agent/scripts/serve_planner.sh
SPEECH_HOST=0.0.0.0 ~/anaconda3/envs/agent/bin/python butler_agent/scripts/serve_speech.py
# Jetson
ros2 run butler_agent voice_session --base-url http://workstation.local:8000/v1 --speech-url http://workstation.local:8001/v1
```

Defaults to 10 workbench-friendly commands (`--commands s1,c1` or `all`); `--typed` uses keyboard and screen. For each command it shows how to set the table and what to say. Press Enter, speak, and recording stops at a pause; the screen shows "listening... recording...". Recording starts after 150 ms of sound above `--vad-db` (-47 dBFS), and under 0.3 s of sound counts as noise. At an arm step, answer `y` (done by hand), `n` (left it, runner says succeeded), `t` (timeout) or `s` (stalled); a bare Enter asks again.

Results go to `~/skill_runner_logs/voice_<date>`: `sessions.jsonl`, `results.csv`, `summary.md`. They cover mock evaluation's checks (end state = simulated place + what the person did), word error rate, camera verdicts right, and time per stage.

Microphone is array channel 1: both channels cancel the robot's own sound, but channel 0 shuts the room out
while robot talks.

## Conversation mode

Talk with robot instead of running scripted commands: listen, plan and act, speak reply, listen again. Each request goes to planner with the conversation so far (earlier requests, tool calls, results, replies), so a follow-up or correction is read in context: "now the glue stick too", "the pink one", "the bucket isn't in the tray". Oldest turns are dropped past `--max-turns` (8). No scoring prompts: an arm skill's result is the runner's outcome plus camera check.

```bash
# robot: skill runner and nav stack for navigation tools
ros2 run butler_agent converse \
    --base-url http://<workstation>:8000/v1 \
    --speech-url http://<workstation>:8001/v1 \
    --confirm once --silence-s 1.6 --greeting "Hi! What can I do for you?"

# desk test: mock world (every item on table), keyboard, and screen
ros2 run butler_agent converse --mock --typed --confirm none --base-url http://<workstation>:8000/v1
```

- **Hands-free** by default: listening starts again after each reply, and a pause of `--silence-s` ends what was said. `--push-to-talk` waits for Enter first, as the voice session does.
- **`--confirm`** before motion steps:
  - `typed` (default, `y` on keyboard before each)
  - `voice` (robot asks "Shall I put the bucket in the tray?" before each, a spoken yes goes)\
  - `once` (asked before each request's first motion step only)
  - `none`
  - In every mode, `release_tray` isn't confirmed: it asks the person to take tray itself
- **A promise gets "Go ahead."** Qwen3-VL-8B sometimes ends a turn announcing an action instead of calling it ("I will try placing it in the tray again"). Such a reply, without a question, gets "Go ahead" once, as the person would say it, and the reply after action is the one spoken (logged as a `nudge` step)
- "Goodbye" or "that's all" ends it; Ctrl-C cancels a running skill and every navigation goal
- Log: `~/skill_runner_logs/converse_<date>/conversation.jsonl`, one line per turn (heard, steps, reply, times)
- Foxglove: latched `std_msgs/String` topics `agent/state` (listening, thinking, looking, asking, acting, speaking, ended), `agent/heard`, `agent/reply`, and `agent/step` (tool call running, then its result). The demo layout `butler_bringup/config/foxglove_demo_layout.json` shows them under the three cameras; `--mock` publishes them too when rclpy is installed, to try layout without the arms

Mock check with live planner: 6 two-turn scripts (follow-up, clarification, correction, chit-chat, change of mind, demo request), 36 / 36 turns over 3 repeats (`runs/agent_eval/conversation_mock/`)

## Design

- **One tool call at a time.** If the model sends several calls in one turn, they run in order. After one that doesn't succeed, rest are skipped and the model is told why.
- **Planner knows where the robot is.** The prompt says whether it's docked or at which place; on the robot, this comes from nav_skills and docking.
- **Camera decides a skill's success, not planner.** The runner's "succeeded" only means arms came back to rest. After each arm skill, executor asks VLM about the head image: a success camera contradicts (item still on table, bucket not in tray) comes back as failed. The planner model alone didn't catch this: it believed "succeeded" over a contradicting camera view.
- **One short question per item** ("Where is the orange pen?"), asked in parallel, not one inventory prompt: the inventory found item on the table in 7/24 demo frames, targeted questions in 24/24. An item seen on table after its skill gets a second question (inside its container?) before it counts as a failure.
- **Only bench scene's items are asked about** (`config/looks.yaml` `scene`: tray scene = two erasers, glue stick, screwdriver, bucket, and tray). Asked about every catalog item, VLM placed absent ones: e.g. "pink pen on the table" was the pink eraser.
- **Two follow-up questions catch what "where is it?" gets wrong.** Every item reported gets "can you see one?" (no drops it), and an item reported in the tray gets "in the tray or on the table beside it?". Same time per look (0.3 s): fewer items, two more rounds.
- **A skill whose arms never moved says so.** Runner's "arms never left rest" comes back as "the robot did nothing", plus "already like that before" if camera shows the goal: planner told person "I placed the bucket" for a bucket that was in the tray from the start.
- **No skill for an item camera didn't see.** `put_away` is refused when latest camera view (look, or the check after a skill) didn't see the item. The prompt rule alone didn't hold on robot: planner ran the skill for an absent pen, then claimed it was still on the table.
- **Look-alike pens get a colour check.** When two or more pens are reported in one place, one question lists that place's pen colours, and a pen whose colour isn't named is dropped: "where is the pink pen?" was answered with the purple pen's place on the robot. Pens only (`config/looks.yaml` `colours`): for erasers it hid real failures.
- **Ambiguous requests get a question**, through `ask_user` or reply with a question in it. The answer continues same dialogue.
- **Unknown places, items, and actions aren't substituted:** planner says what it can do instead.

## Evaluation

Each command starts from a fresh mock world, with scripted failures where the command needs them. It's scored on:
- final state
- no unrequested moves
- asking before moving, when request is ambiguous
- no motion when it should refuse
- at most one retry
- spoken reply admitting a failure

Results: `runs/agent_eval/` in project folder, with camera check on recorded demos (`look_check.py`).
