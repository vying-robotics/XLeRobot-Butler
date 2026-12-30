#!/usr/bin/env bash
# Serve live skill profile's policies from workstation GPU
#   (butler_bringup/config/skills.yaml, served sessions; runs/smooth_motion/README.md):
#     bucket smolvla_butler_v2 on 7461,
#     erasers smolvla_tidy_zones_round4_nobench_dagger on 7462,
#     glue stick smolvla_tidy_zones_glue_nobucket_ext2 on 7463,
#     tray lift + lowering smolvla_tray_lift_lower on 7464,
#     screwdriver + orange pen smolvla_tidy_zones_round4 on 7465,
#     all offering guided RTC (profile picks RTC or plain chunks).
# Keep runs and ports in step with skills.yaml's endpoints.
# Pause training while robot runs skills (shared GPU).
#   ./training/serve_skills.sh        # tmux session serve_skills, one window per policy; logs runs/<run>_server.log
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
RUNS=${RUNS:-$(cd "$D/../.." && pwd)/runs}
tmux new -d -s serve_skills -n shell
for spec in bucket:smolvla_butler_v2:7461 erasers:smolvla_tidy_zones_round4_nobench_dagger:7462 glue:smolvla_tidy_zones_glue_nobucket_ext2:7463 \
    tray:smolvla_tray_lift_lower:7464 tidy_r4:smolvla_tidy_zones_round4:7465; do
  IFS=: read -r name run port <<< "$spec"
  tmux new-window -t serve_skills: -n "$name" \
    "bash -c 'PORT=$port RTC=1 RUNS=$RUNS $D/serve_policy.sh $RUNS/$run 2>&1 | tee $RUNS/${run}_server.log'"
done
tmux list-windows -t serve_skills
