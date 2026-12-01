#!/usr/bin/env bash
# Merge LeRobot datasets into a new one, e.g. real + simulated demos for training on both
# (LeRobot 0.7 trains on one dataset at a time; datasets must share fps, robot type and features)
#
#   ./training/merge_datasets.sh local/bucket_real_sim local/xlerobot_bucket_tray_trimmed local/xlerobot_sim_bucket_tray_v8
set -euo pipefail
NEW=${1:?usage: merge_datasets.sh <new repo id> <dataset> <dataset> [...]}
shift
[ $# -ge 2 ] || { echo "need at least two datasets to merge" >&2; exit 1; }
LEROBOT_ENV=${LEROBOT_ENV:-$HOME/anaconda3/envs/lerobot}
LIST=$(printf "'%s', " "$@"); LIST="[${LIST%, }]"
"$LEROBOT_ENV/bin/lerobot-edit-dataset" --new_repo_id "$NEW" --operation.type merge --operation.repo_ids "$LIST"
