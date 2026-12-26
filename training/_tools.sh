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

# buses_free [port ...]:
#   fail fast when another process holds follower servo buses (default /dev/xlerobot_left, /dev/xlerobot_right):
#     ros2_control_node (robot.launch.py / real_hardware.launch.py / run_hardware.sh),
#     xlerobot_driver (run_driver.sh) or another LeRobot session.
#   One process per serial port: a second one corrupts both sides' packets.
#   Prints who holds a port and returns 1; a missing port only warns.
buses_free() {
  local port real holder cmd busy=0
  [ "$#" -gt 0 ] || set -- /dev/xlerobot_left /dev/xlerobot_right
  for port in "$@"; do
    real="$(readlink -f "$port" 2>/dev/null)"
    if [ -z "$real" ] || [ ! -e "$real" ]; then echo "note: $port not present" >&2; continue; fi
    # one find pass (no fork per fd); each holder once; not this shell, not processes gone by now (find itself)
    for holder in $(find /proc/[0-9]*/fd -maxdepth 1 -lname "$real" 2>/dev/null | cut -d/ -f3 | sort -u); do
      [ "$holder" = "$$" ] && continue
      cmd="$({ tr '\0' ' ' < "/proc/$holder/cmdline"; } 2>/dev/null | cut -c1-120)"
      [ -n "$cmd" ] || continue
      echo "$port ($real) is held by pid $holder: $cmd" >&2
      busy=1
    done
  done
  [ "$busy" = 0 ] || echo "stop it first (Ctrl-C in its window; tmux sessions robot / nav)" >&2
  return "$busy"
}
