# Sourced by the training scripts: finds other repos' files, from a workspace (butler.repos clones them side by side
#   into src/) or side by side in any folder
#   tools_script servo/check_voltage.py   ->   path of an xlerobot-tools script, or an error
#   sim_package                           ->   xlerobot_sim's source folder (its scripts/ aren't installed), or an error
# Looks in $XLEROBOT_TOOLS / $XLEROBOT_SIM_DIR, then next to this repo, then in home folder
tools_script() {
  local here d
  here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  for d in "${XLEROBOT_TOOLS:-}" "$here/../../xlerobot-tools" "$HOME/xlerobot-tools"; do
    if [ -n "$d" ] && [ -f "$d/$1" ]; then echo "$d/$1"; return 0; fi
  done
  echo "xlerobot-tools not found for $1: clone it next to this repo or set XLEROBOT_TOOLS" >&2
  return 1
}

sim_package() {
  local here d
  here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  for d in "${XLEROBOT_SIM_DIR:-}" "$here/../../xlerobot-sim/xlerobot_sim" "$HOME/xlerobot-sim/xlerobot_sim"; do
    if [ -n "$d" ] && [ -f "$d/package.xml" ]; then (cd "$d" && pwd); return 0; fi
  done
  echo "xlerobot_sim not found: clone xlerobot-sim next to this repo or set XLEROBOT_SIM_DIR" >&2
  return 1
}
