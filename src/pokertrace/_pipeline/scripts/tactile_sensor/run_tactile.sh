#!/usr/bin/env bash
# Starts xela_server (vendor binary, wrapped here since it's not a catkin build target) plus
# xela_bridge_node.py, and tears xela_server down again on exit.
#
# Not a roslaunch .launch file: xela_bridge_node.py and this script live under catkin_ws/scripts/,
# not inside a catkin package's src tree, and roslaunch's <node pkg=".." type=".."> resolution
# (roslib.packages.find_node) only searches within a named package's own directories -- it cannot
# reach a script that isn't part of some package. Requires a roscore already running (this script
# does not start one), matching how other scripts/ tools in this workspace are invoked directly
# with python3 rather than through roslaunch.
#
# Usage: scripts/tactile_sensor/run_tactile.sh [--label <OBJ>] [--restart] [--log <path>]
#                                              [--print-log-path] [xela_server extra args, e.g. -to]
#
# LOGGING (2026-11-09): this script writes its own log, to
# logs/<YYYYMMDD>/<label>_run_tactile.log, and tees to the terminal as before.
#
# It did not used to. Callers redirected stdout themselves, which put the log name outside the
# per-object prefix rule (CLAUDE.md "Standing capture protocol" #5) -- and the failure mode is
# not a cosmetic one. xela_server runs for the whole session and prints a TIMER line ~10x a
# second, so a run_tactile.sh left running from the PREVIOUS object keeps appending to that
# object's log file for hours. On 2026-11-09 the BrownSandwich session's server was still
# writing into logs/20261109/bs_run_tactile.log while the CheeseBlock session was being
# captured, and only stopped when a later --restart killed it. The log then reads as though
# BrownSandwich's tactile sensor was live during another object's capture.
#
# --label is therefore how you name the session's log. Without it the script writes
# logs/<DATE>/run_tactile.log and warns, which is unprefixed but at least not another
# object's file.
#
# --restart (Phase 5 addendum, 2026-08-21): whenever the tactile sensor's USB/CAN link has
# been unplugged and replugged, an already-running xela_server keeps serving its old (now
# stale) websocket connection indefinitely -- it has no retry/reconnect logic of its own, and
# this script's default "reuse if already listening" behavior (see existing_ip below) means a
# server started hours or days ago silently gets reused instead of picking up the replugged
# sensor. The C9 breakpoint (2026-08-21) lost live tracking to exactly this for two separate
# incidents before it was diagnosed. --restart kills any existing xela_server AND
# xela_bridge_node.py first, then falls through to the normal start-fresh path below -- server
# first, bridge after, matching the order a manual restart needs (restarting the server drops
# the bridge's connection too, so the bridge must come back up after the server, not before or
# simultaneously).
set -euo pipefail

XELA_SERVER_BIN="${XELA_SERVER_BIN:-}"
XELA_CONFIG="${XELA_CONFIG:-}"
XELA_PORT="${XELA_PORT:-5000}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# ------------------------------------------------------------------ teardown helpers
# Defined before any work so the test can source this file with RUN_TACTILE_LIB_ONLY=1.

# `xela_server` is an AppImage: it re-execs itself out of /tmp/.mount_xela_*/usr/bin/, so the
# processes that actually hold $XELA_PORT do NOT live at $XELA_SERVER_BIN. Matching only the
# install path kills the launcher and leaves the port owner running. That is what broke
# --restart on 2026-11-21: the teardown "succeeded", the port stayed bound, the script fell
# through to its reuse path, and the bridge got ConnectionResetError from a half-killed
# server. Match by executable NAME as well as by install path.
xela_server_pids() {
  { pgrep -x xela_server || true
    pgrep -f "(^|/)xela_server([[:space:]]|\$)" || true
    if [[ -n "$XELA_SERVER_BIN" ]]; then pgrep -f "$XELA_SERVER_BIN" || true; fi
  } | sort -un | grep -vx "$$" || true
}

port_bound_ip() {
  if [[ -n "${RUN_TACTILE_FORCE_PORT_BOUND:-}" ]]; then   # tests only
    echo "$RUN_TACTILE_FORCE_PORT_BOUND"
    return 0
  fi
  ss -tlnp 2>/dev/null | grep ":$XELA_PORT " \
    | grep -oP '\d+\.\d+\.\d+\.\d+(?=:'"$XELA_PORT"')' | head -1 || true
}

# SIGTERM, grace, SIGKILL, then confirm the PORT is free -- the port is the decisive condition,
# not an empty process list, because the thing that matters is whether a NEW server can bind.
# Returns non-zero if the port is still held; the caller must treat that as fatal.
stop_existing_xela() {
  local timeout_s="${1:-10}" pids i
  pkill -f "xela_bridge_node.py" 2>/dev/null || true

  pids="$(xela_server_pids | tr '\n' ' ')"
  if [[ -n "${pids// /}" ]]; then
    echo "run_tactile: terminating xela_server pid(s): $pids"
    kill -TERM $pids 2>/dev/null || true
  fi

  for ((i = 0; i < timeout_s * 2; i++)); do
    if [[ -z "$(xela_server_pids | tr -d '[:space:]')" ]]; then break; fi
    sleep 0.5
  done

  pids="$(xela_server_pids | tr '\n' ' ')"
  if [[ -n "${pids// /}" ]]; then
    echo "run_tactile: still alive after SIGTERM, sending SIGKILL: $pids"
    kill -KILL $pids 2>/dev/null || true
    sleep 0.5
  fi

  for ((i = 0; i < timeout_s * 2; i++)); do
    if [[ -z "$(port_bound_ip)" ]]; then return 0; fi
    sleep 0.5
  done
  [[ -z "$(port_bound_ip)" ]]
}

# Sourcing with RUN_TACTILE_LIB_ONLY=1 yields the helpers above and nothing else -- no
# argument parsing, no logging, no hardware. Without this, `source run_tactile.sh` in a test
# runs the whole script: on 2026-11-21 that silently tore down a live tactile session.
if [[ -n "${RUN_TACTILE_LIB_ONLY:-}" ]]; then
  return 0 2>/dev/null || exit 0
fi

started_server=0
server_pid=""
bridge_pid=""

restart=0
label=""
log_path=""
print_log_path=0

# Options may appear in any order and before or after xela_server's own args; anything not
# recognised here is passed through to xela_server unchanged (that is the documented contract
# for e.g. -to).
server_args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --restart)        restart=1; shift ;;
    --label)          label="${2:?--label needs a value}"; shift 2 ;;
    --label=*)        label="${1#*=}"; shift ;;
    --log)            log_path="${2:?--log needs a value}"; shift 2 ;;
    --log=*)          log_path="${1#*=}"; shift ;;
    --print-log-path) print_log_path=1; shift ;;
    *)                server_args+=("$1"); shift ;;
  esac
done
set -- "${server_args[@]+"${server_args[@]}"}"

if [[ -z "$log_path" ]]; then
  log_dir="$REPO_ROOT/logs/$(date +%Y%m%d)"
  if [[ -n "$label" ]]; then
    log_path="$log_dir/${label}_run_tactile.log"
  else
    log_path="$log_dir/run_tactile.log"
  fi
fi

if [[ "$print_log_path" == "1" ]]; then
  echo "$log_path"
  exit 0
fi

mkdir -p "$(dirname "$log_path")"
# Tee rather than redirect, so the operator still watches it live. xela_server inherits this
# fd, which is the point -- its TIMER output is the thing that needs to land in the right file.
exec > >(tee -a "$log_path") 2>&1

if [[ -z "$label" ]]; then
  echo "run_tactile: WARNING -- no --label given, logging to $log_path." >&2
  echo "run_tactile: every artifact gets a per-object prefix (CLAUDE.md standing protocol #5);" >&2
  echo "run_tactile: pass --label <OBJECT> so this session's log cannot be confused for another's." >&2
else
  echo "run_tactile: logging to $log_path"
fi

: "${XELA_SERVER_BIN:?Set XELA_SERVER_BIN to your vendor server executable}"
: "${XELA_CONFIG:?Set XELA_CONFIG to your private vendor configuration}"

if [[ "$restart" == "1" ]]; then
  echo "run_tactile: --restart -- stopping any existing xela_server/xela_bridge_node first"
  if ! stop_existing_xela 10; then
    echo "run_tactile: ERROR -- port $XELA_PORT is STILL bound after the teardown." >&2
    echo "run_tactile: refusing to fall back to reusing it. --restart exists precisely to" >&2
    echo "run_tactile: avoid handing the bridge a server that is on its way out, which is" >&2
    echo "run_tactile: what produced ConnectionResetError on 2026-11-21." >&2
    echo "run_tactile: inspect with: ss -tlnp | grep :$XELA_PORT   and retry." >&2
    exit 1
  fi
  echo "run_tactile: port $XELA_PORT is free"
fi

cleanup() {
  if [[ "$started_server" == "1" && -n "$server_pid" ]]; then
    echo "run_tactile: stopping xela_server (pid $server_pid)"
    kill "$server_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT

# A plain `python3 ... ` as this script's last foreground command would NOT receive SIGTERM/SIGINT
# sent to this script's own pid -- bash does not forward signals to a foreground child by default,
# it just exits and leaves the child running. Run it backgrounded instead and forward explicitly.
forward_and_wait() {
  trap 'kill -TERM "$bridge_pid" 2>/dev/null' TERM INT
  wait "$bridge_pid"
}

existing_ip="$(port_bound_ip)"

if [[ -n "$existing_ip" ]]; then
  echo "run_tactile: reusing already-running xela_server at $existing_ip:$XELA_PORT"
  bound_ip="$existing_ip"
else
  echo "run_tactile: starting xela_server -f $XELA_CONFIG --noros $*"
  "$XELA_SERVER_BIN" -f "$XELA_CONFIG" --noros "$@" &
  server_pid=$!
  started_server=1

  bound_ip=""
  for _ in $(seq 1 20); do
    sleep 0.5
    bound_ip=$(ss -tlnp 2>/dev/null | grep ":$XELA_PORT " | grep -oP '\d+\.\d+\.\d+\.\d+(?=:'"$XELA_PORT"')' | head -1 || true)
    [[ -n "$bound_ip" ]] && break
  done

  if [[ -z "$bound_ip" ]]; then
    echo "run_tactile: xela_server did not start listening on port $XELA_PORT" >&2
    exit 1
  fi
  echo "run_tactile: xela_server bound to $bound_ip:$XELA_PORT"
fi

python3 "$SCRIPT_DIR/xela_bridge_node.py" --host "$bound_ip" --port "$XELA_PORT" &
bridge_pid=$!
forward_and_wait
