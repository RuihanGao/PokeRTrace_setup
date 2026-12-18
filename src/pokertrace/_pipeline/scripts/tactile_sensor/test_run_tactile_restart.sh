#!/usr/bin/env bash
# Tests run_tactile.sh's --restart teardown, without touching the real sensor.
#
# What this guards, from 2026-11-21: `--restart` printed
#   run_tactile: --restart -- killing any existing xela_server/xela_bridge_node first
#   run_tactile: reusing already-running xela_server at 10.194.96.234:5000
# and the bridge then died with ConnectionResetError against the server it had just tried to
# kill. Two defects, both reproduced below:
#
#   1. `xela_server` is an AppImage. It re-execs itself from /tmp/.mount_xela_*/usr/bin/, so
#      the processes actually holding port 5000 do NOT live at $XELA_SERVER_BIN. A pkill
#      matching only the install path kills the launcher and leaves the port owner running.
#   2. When the port was still bound afterwards, the script FELL THROUGH to its "reuse an
#      already-running server" path -- which is the exact thing --restart exists to prevent.
#      A failed teardown must be loud, not silently downgraded to a reuse.
#
# The script is sourced with RUN_TACTILE_LIB_ONLY=1, which defines its helpers and returns
# before any hardware work, so these run anywhere.
#
# Run directly: scripts/tactile_sensor/test_run_tactile_restart.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# This test kills xela_server processes BY NAME, so it must never run against a live session.
if pgrep -x xela_server >/dev/null 2>&1 \
   || pgrep -f "xela_suite_linux/xela_server" >/dev/null 2>&1; then
  echo "SKIP: a real xela_server is running and this test kills xela_server by name."
  echo "      Stop the tactile stack first, then re-run."
  exit 0
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"; pkill -f "$TMP" 2>/dev/null || true' EXIT

pass=0
fail=0
ok()   { echo "PASS: $1"; pass=$((pass + 1)); }
bad()  { echo "FAIL: $1"; echo "      $2"; fail=$((fail + 1)); }

# shellcheck source=/dev/null
RUN_TACTILE_LIB_ONLY=1 source "$SCRIPT_DIR/run_tactile.sh"
# run_tactile.sh sets `set -euo pipefail`, and sourcing applies that to THIS shell. Several
# checks below deliberately run commands that fail, so restore the harness's own options --
# otherwise the first expected failure aborts the suite before it reports anything.
set +e
set -uo pipefail

# --- fakes -------------------------------------------------------------------------------
# A copy of /bin/sleep named `xela_server` gives a process whose comm AND argv[0] both look
# like the real thing, from whatever directory we choose.
# NOTE the >/dev/null 2>&1 on every background child. These run inside a $(...) capture, and
# command substitution does not return until EVERY writer to its pipe closes -- a backgrounded
# `sleep 600` holding the inherited stdout deadlocks the test for ten minutes.
make_fake() {                       # make_fake <dir> -> echoes pid
  local dir="$1"
  mkdir -p "$dir"
  cp /bin/sleep "$dir/xela_server"
  "$dir/xela_server" 600 >/dev/null 2>&1 &
  echo $!
}

# A fake that IGNORES SIGTERM, to prove the teardown escalates rather than giving up.
make_stubborn_fake() {              # make_stubborn_fake <dir> -> echoes pid
  local dir="$1"
  mkdir -p "$dir"
  bash -c 'exec -a "'"$dir"'/xela_server" bash -c "trap \"\" TERM; sleep 600"' \
      >/dev/null 2>&1 &
  echo $!
}

alive() { kill -0 "$1" 2>/dev/null; }

# --- 1. the AppImage re-exec is found ------------------------------------------------------
appimage_dir="$TMP/.mount_xela_FAKE01/usr/bin"
install_dir="$TMP/Documents/Xela_setup/xela_suite_linux"
pid_app="$(make_fake "$appimage_dir")"
pid_inst="$(make_fake "$install_dir")"
sleep 0.3

found="$(xela_server_pids | tr '\n' ' ')"
if [[ " $found " == *" $pid_app "* ]]; then
  ok "xela_server_pids finds the AppImage re-exec under a /tmp mount path"
else
  bad "xela_server_pids finds the AppImage re-exec under a /tmp mount path" \
      "pid $pid_app not in: $found"
fi
if [[ " $found " == *" $pid_inst "* ]]; then
  ok "xela_server_pids finds the install-path launcher"
else
  bad "xela_server_pids finds the install-path launcher" "pid $pid_inst not in: $found"
fi

# --- 2. the OLD behaviour missed it -- this is why the bug happened ------------------------
old_style="$(pgrep -f "$install_dir/xela_server" | tr '\n' ' ')"
if [[ " $old_style " != *" $pid_app "* ]]; then
  ok "the old install-path-only match MISSES the AppImage process (the 2026-11-21 bug)"
else
  bad "the old install-path-only match MISSES the AppImage process" \
      "it unexpectedly matched $pid_app"
fi

# --- 3. teardown kills both ----------------------------------------------------------------
port_bound_ip() { :; }                      # pretend the port frees immediately
stop_existing_xela 3 >/dev/null 2>&1
sleep 0.4
if ! alive "$pid_app" && ! alive "$pid_inst"; then
  ok "stop_existing_xela kills both the AppImage process and the launcher"
else
  bad "stop_existing_xela kills both" \
      "app alive=$(alive "$pid_app" && echo yes || echo no) inst alive=$(alive "$pid_inst" && echo yes || echo no)"
fi

# --- 4. it escalates past a process that ignores SIGTERM -----------------------------------
stub_dir="$TMP/.mount_xela_FAKE02/usr/bin"
pid_stub="$(make_stubborn_fake "$stub_dir")"
sleep 0.3
stop_existing_xela 3 >/dev/null 2>&1
sleep 0.4
if ! alive "$pid_stub"; then
  ok "stop_existing_xela escalates to SIGKILL for a process that ignores SIGTERM"
else
  bad "stop_existing_xela escalates to SIGKILL" "pid $pid_stub survived"
  kill -9 "$pid_stub" 2>/dev/null || true
fi

# --- 5. a teardown that leaves the port bound must FAIL, never downgrade to a reuse --------
port_bound_ip() { echo "10.0.0.1"; }        # pretend something still holds the port
if stop_existing_xela 1 >/dev/null 2>&1; then
  bad "stop_existing_xela reports failure when the port stays bound" \
      "it returned success, so --restart would fall through to the reuse path"
else
  ok "stop_existing_xela reports failure when the port stays bound"
fi

# --- 6. --restart must not print the reuse message when teardown failed --------------------
# Exercised through the real entry point with the port probe forced to report a bound port,
# so the script must exit non-zero rather than reuse.
#
# Output goes to a FILE, not a $(...) capture: the script runs `exec > >(tee -a ...)`, and a
# command substitution does not return until every writer to that pipe closes it -- the tee
# outlives the script, so capturing its output deadlocks.
RUN_TACTILE_FORCE_PORT_BOUND=10.0.0.1 timeout 60 "$SCRIPT_DIR/run_tactile.sh" \
    --restart --label _selftest --log "$TMP/selftest.log" >"$TMP/out.txt" 2>&1
rc=$?
out="$(cat "$TMP/out.txt" 2>/dev/null)"
if [[ "$rc" -ne 0 ]]; then
  ok "--restart exits non-zero when the port cannot be freed"
else
  bad "--restart exits non-zero when the port cannot be freed" "rc=$rc"
fi
if [[ "$out" != *"reusing already-running xela_server"* ]]; then
  ok "--restart never prints the reuse message after a failed teardown"
else
  bad "--restart never prints the reuse message after a failed teardown" "$out"
fi

echo
echo "$pass passed, $fail failed"
[[ "$fail" -eq 0 ]]
