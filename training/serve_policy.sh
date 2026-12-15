#!/usr/bin/env bash
# Serve a trained policy from workstation GPU to the robot (LeRobot remote inference over Zenoh)
#   Robot side: INFERENCE=remote ./training/rollout_real.sh <policy name>   (Jetson)
#   Server config is written next to the run ($RUNS/<name>_server.yaml):
#       XLeRobot schema (12 arm joints in degrees, grippers 0-100, 2 base velocities; 3 cameras)
#       with the checkpoint's own camera names.
#
#   Policy type comes from checkpoint's config.json.
#   GR00T runs in the lerobot-groot env
#
#   ./training/serve_policy.sh ../runs/pi05_real_v8                     # listens on all interfaces, port 7447
#   SERVER_IP=127.0.0.1 ./training/serve_policy.sh ../runs/act_real_v8  # local test only
#
# Settings (environment variables):
#   SERVER_IP (0.0.0.0: all interfaces; trusted LAN only, no authentication), PORT (7447), DEPLOYMENT (xlerobot),
#   RTC (1 for SmolVLA and π0.5, else 0): also offer guided Real-Time Chunking (rollout_real.sh RTC=1),
#     same settings as local RTC (execution horizon 10, guidance weight 10)
#   LEROBOT_ENV, GROOT_ENV, RUNS
#
# Training on same GPU makes inference latency jitter: pause training while running scored trials
set -euo pipefail
ARG=${1:?usage: serve_policy.sh <run folder or pretrained_model folder> [lerobot-policy-server args...]}
shift
CKPT="$ARG"
[ -f "$CKPT/config.json" ] || CKPT="$ARG/checkpoints/last/pretrained_model"
[ -f "$CKPT/config.json" ] || { echo "no config.json under $ARG" >&2; exit 1; }
CKPT="$(cd "$CKPT" && pwd)"

NAME="$(basename "$(echo "$CKPT" | sed 's|/checkpoints/.*||; s|/pretrained_model$||')")"
TYPE="$(sed -n 's/.*"type": *"\([a-z0-9_]*\)".*/\1/p' "$CKPT/config.json" | head -1)"
RUNS=${RUNS:-$(cd "$(dirname "$0")/../.." && pwd)/runs}

LEROBOT_ENV=${LEROBOT_ENV:-$HOME/anaconda3/envs/lerobot}
GROOT_ENV=${GROOT_ENV:-$HOME/anaconda3/envs/lerobot-groot}
ENV=$LEROBOT_ENV
[ "$TYPE" = groot ] && ENV=$GROOT_ENV
CONFIG="$RUNS/${NAME}_server.yaml"

# Server checks observation.state against robot's 14 values;
# SmolVLA checkpoints say 6 (a base-model leftover, it pads the state):
#   serve a copy with shape 14, same weights, other files linked (serve_model, skills)
SERVE_DIR="$RUNS/$NAME/serve_model"; [ -d "$RUNS/$NAME" ] || SERVE_DIR="$(dirname "$CKPT")/serve_model"
CKPT="$("$ENV/bin/python" - "$CKPT" "$SERVE_DIR" <<'EOF'
import json, sys
from pathlib import Path
src, out = Path(sys.argv[1]), Path(sys.argv[2])
config = json.loads((src / "config.json").read_text())
state = config.get("input_features", {}).get("observation.state")
if state is None or state.get("shape") == [14]:
    print(src); sys.exit()
state["shape"] = [14]
out.mkdir(parents=True, exist_ok=True)
(out / "config.json").write_text(json.dumps(config, indent=4) + "\n")
for f in src.iterdir():
    if f.name != "config.json":
        (out / f.name).unlink(missing_ok=True)
        (out / f.name).symlink_to(f.resolve())
print(out)
EOF
)"

# Camera names checkpoint was trained with (rollout_real.sh renames robot's cameras to match)
case $TYPE in
    smolvla) CAMS="camera1 camera2 camera3" ;;
    pi05)    CAMS="base_0_rgb left_wrist_0_rgb right_wrist_0_rgb" ;;
    *)       CAMS="head left_wrist right_wrist" ;;
esac

# Guided RTC: new chunk continues queued one (smooth seams for sampled policies). No retraining needed
case $TYPE in smolvla|pi05) RTC=${RTC:-1} ;; *) RTC=${RTC:-0} ;; esac

"$ENV/bin/python" - "$CONFIG" "$CKPT" "$CAMS" "${SERVER_IP:-0.0.0.0}" "${PORT:-7447}" "${DEPLOYMENT:-xlerobot}" "$RTC" <<'EOF'
import sys
config, ckpt, cams, ip, port, deployment, rtc = sys.argv[1:]

joints = [f"{side}_arm_{j}.pos" for side in ("left", "right")
          for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")]
names = joints + ["x.vel", "theta.vel"]
semantics = "xlerobot-2wheels-degrees-gripper-percent-basevel-v1"

lines = [f"deployment: {deployment}", "model:", f"  repo_or_path: {ckpt}", "  revision: null", "  device: cuda",
         "execution:", f"  supported_modes: [{'chunk, rtc_guided' if rtc == '1' else 'chunk'}]", "  action_fps: 30.0",
         "  action_deadline_s: 5.0",
         "  idle_timeout_s: 10.0", "  warmup_calls: 2"]

if rtc == "1":
    lines += ["  rtc:", "    enabled: true", "    mode: guided", "    execution_horizon: 10", "    max_guidance_weight: 10.0"]
lines += ["language:", "  enabled: false", "zenoh:", "  mode: peer",
         f"  listen_endpoints: [tcp/{ip}:{port}]", f"semantics: {semantics}", "robot_type: xlerobot_2wheels", "features:",
         "  - name: observation.state", "    shape: [14]", "    dtype: float32", f"    names: [{', '.join(names)}]",
         f"    semantics: {semantics}"]

for cam, view in zip(cams.split(), ("head", "left-wrist", "right-wrist")):
    lines += [f"  - name: observation.images.{cam}", "    shape: [480, 640, 3]", "    dtype: uint8", "    kind: rgb",
              f"    semantics: rgb-{view}-v1"]

lines += ["action_feature:", "  name: action", "  shape: [14]", "  dtype: float32", f"  names: [{', '.join(names)}]",
          f"  semantics: {semantics}"]
open(config, "w").write("\n".join(lines) + "\n")
EOF

echo "== serving $NAME ($TYPE) on tcp/${SERVER_IP:-0.0.0.0}:${PORT:-7447}, deployment ${DEPLOYMENT:-xlerobot}, RTC $RTC (config $CONFIG)"
echo "   Pause training while running scored trials: shared GPU makes latency jitter"
exec "$ENV/bin/lerobot-policy-server" --config_path="$CONFIG" "$@"
