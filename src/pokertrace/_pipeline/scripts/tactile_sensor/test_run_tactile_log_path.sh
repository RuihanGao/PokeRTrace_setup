#!/usr/bin/env bash
# Tests run_tactile.sh's log-path resolution and option parsing, without touching hardware.
#
# `--print-log-path` resolves the path and exits before any xela_server/pkill work, so these
# run anywhere. What they guard is the 2026-11-09 failure: a leftover run_tactile.sh from the
# PREVIOUS object kept appending its server's ~10 Hz TIMER output into that object's log file
# while a different object was being captured, because the log name lived in the caller's
# redirect rather than in the script.
#
# Run directly: scripts/tactile_sensor/test_run_tactile_log_path.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN="$SCRIPT_DIR/run_tactile.sh"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
TODAY="$(date +%Y%m%d)"

pass=0
fail=0

check() {
  local name="$1" expected="$2" actual="$3"
  if [[ "$actual" == "$expected" ]]; then
    echo "PASS: $name"
    pass=$((pass + 1))
  else
    echo "FAIL: $name"
    echo "      expected: $expected"
    echo "      actual:   $actual"
    fail=$((fail + 1))
  fi
}

# --- a label produces a per-object log under today's logs/ dir -----------------------------
check "label gives a per-object path" \
  "$REPO_ROOT/logs/$TODAY/CheeseBlock_run_tactile.log" \
  "$("$RUN" --label CheeseBlock --print-log-path)"

check "--label=VALUE form works too" \
  "$REPO_ROOT/logs/$TODAY/CheeseBlock_run_tactile.log" \
  "$("$RUN" --label=CheeseBlock --print-log-path)"

# --- two objects on the SAME DATE must not collide; this is the whole point ----------------
a="$("$RUN" --label BrownSandwich --print-log-path)"
b="$("$RUN" --label CheeseBlock --print-log-path)"
if [[ "$a" != "$b" ]]; then
  echo "PASS: two objects sharing a date tag get distinct logs"
  pass=$((pass + 1))
else
  echo "FAIL: two objects sharing a date tag collided on $a"
  fail=$((fail + 1))
fi

# --- no label: unprefixed, but still never another object's file ---------------------------
unlabelled="$("$RUN" --print-log-path)"
check "no label falls back to an unprefixed path" \
  "$REPO_ROOT/logs/$TODAY/run_tactile.log" "$unlabelled"

if [[ "$unlabelled" != "$a" && "$unlabelled" != "$b" ]]; then
  echo "PASS: the unlabelled fallback is not any object's log"
  pass=$((pass + 1))
else
  echo "FAIL: the unlabelled fallback collided with an object log"
  fail=$((fail + 1))
fi

# --- explicit --log wins over --label ------------------------------------------------------
check "--log overrides --label" "/tmp/explicit_run_tactile.log" \
  "$("$RUN" --label CheeseBlock --log /tmp/explicit_run_tactile.log --print-log-path)"

# --- option order must not matter, and --restart must still be accepted --------------------
check "--restart before --label" \
  "$REPO_ROOT/logs/$TODAY/YellowPuff_run_tactile.log" \
  "$("$RUN" --restart --label YellowPuff --print-log-path)"

check "--restart after --label" \
  "$REPO_ROOT/logs/$TODAY/YellowPuff_run_tactile.log" \
  "$("$RUN" --label YellowPuff --restart --print-log-path)"

# --- unrecognised args are xela_server's and must not break parsing ------------------------
check "a pass-through xela_server arg is tolerated" \
  "$REPO_ROOT/logs/$TODAY/YellowPuff_run_tactile.log" \
  "$("$RUN" --label YellowPuff -to --print-log-path)"

echo
echo "$pass passed, $fail failed"
[[ "$fail" -eq 0 ]]
