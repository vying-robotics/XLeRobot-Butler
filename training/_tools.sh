# Sourced by the training scripts: finds a script of xlerobot-tools (the robot's diagnostic tools repo)
#   tools_script servo/check_voltage.py   ->   path, or an error
# Looks in $XLEROBOT_TOOLS, then next to this repo (workspace from butler.repos: src/xlerobot-tools), then ~/xlerobot-tools,
# then this repo's tools/ (before the repo split, flat)
tools_script() {
  local here d
  here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  for d in "${XLEROBOT_TOOLS:-}" "$here/../../xlerobot-tools" "$HOME/xlerobot-tools"; do
    if [ -n "$d" ] && [ -f "$d/$1" ]; then echo "$d/$1"; return 0; fi
  done
  if [ -f "$here/../tools/$(basename "$1")" ]; then echo "$here/../tools/$(basename "$1")"; return 0; fi
  echo "xlerobot-tools not found for $1: clone it next to this repo or set XLEROBOT_TOOLS" >&2
  return 1
}
