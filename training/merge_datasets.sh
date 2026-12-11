#!/usr/bin/env bash
# Merge LeRobot datasets into a new one, e.g. real + simulated demos for training on both
# (LeRobot 0.7 trains on one dataset at a time; datasets must share fps, robot type and features)
#
#   ./training/merge_datasets.sh local/bucket_real_sim local/xlerobot_bucket_tray_trimmed local/xlerobot_sim_bucket_tray_v8
#   ./training/merge_datasets.sh local/tidy_zones_dagger2 local/xlerobot_tidy_zones 'local/dagger_tidy_zones*3'
#                                                   # <dataset>*N: that dataset N times (weights DAgger corrections up)
#
# Video files are kept per source (CONCATENATE_VIDEOS=false, default): LeRobot's concatenation failed with
#   PyAV "Invalid argument" on Dec 10's DAgger merge
set -euo pipefail
NEW=${1:?usage: merge_datasets.sh <new repo id> <dataset>[*N] <dataset>[*N] [...]}
shift
LEROBOT_ENV=${LEROBOT_ENV:-$HOME/anaconda3/envs/lerobot}
sources=()
for arg in "$@"; do
  if [[ "$arg" =~ ^(.+)\*([0-9]+)$ ]]; then
    for ((i = 0; i < BASH_REMATCH[2]; i++)); do sources+=("${BASH_REMATCH[1]}"); done
  else
    sources+=("$arg")
  fi
done
[ ${#sources[@]} -ge 2 ] || { echo "need at least two datasets (or one with *N, N >= 2) to merge" >&2; exit 1; }
echo "merging into $NEW: ${sources[*]}"
LIST=$(printf "'%s', " "${sources[@]}"); LIST="[${LIST%, }]"
"$LEROBOT_ENV/bin/lerobot-edit-dataset" --new_repo_id "$NEW" --operation.type merge --operation.repo_ids "$LIST" \
  --operation.concatenate_videos "${CONCATENATE_VIDEOS:-false}"
