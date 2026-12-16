#!/usr/bin/env bash
# Amendment 12 (docs/amendment_12.md): the last Bedrock runs of the answer instability study, with one command.
# Uses the AWS credentials of this machine and spends at most $56 (config/budget.yaml, group_caps_usd).
#
#   bash scripts/run_revision.sh start    # set up, test, check the models, then run in the background
#   bash scripts/run_revision.sh status   # progress per job and spend
#   bash scripts/run_revision.sh log      # follow the log
#   bash scripts/run_revision.sh stop     # stop the whole run after the calls in flight (resume later with start)
#   bash scripts/run_revision.sh export   # tables + one small archive to send back (only these jobs)
#
# Any copy of the repository works: the inputs are committed and the earlier ledger is not needed. In the original
# folder the new calls are added to the ledger of the first study, and nothing of it is sent again.
# `start` is safe to run again at any time: every job resumes where it stopped and nothing is paid twice.
# Optional: AWS_PROFILE=<profile> bash scripts/run_revision.sh start
set -euo pipefail
cd "$(dirname "$0")/.."
LOG=runs/run_revision.log
PID=runs/run_revision.pid
CHILD=runs/run_revision.child
mkdir -p runs

activate() {
  # shellcheck disable=SC1091
  . .venv/bin/activate
}

alive() { [ -f "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null; }

# Keep the machine awake while the run is going (macOS caffeinate, Linux systemd-inhibit).
awake() {
  if command -v caffeinate >/dev/null 2>&1; then echo "caffeinate -ims"
  elif systemd-inhibit --what=sleep:idle --why=ccrl true >/dev/null 2>&1; then echo "systemd-inhibit --what=sleep:idle --why=ccrl"
  else echo ""; fi
}

case "${1:-}" in
  start)
    if alive "$PID"; then echo "already running (pid $(cat "$PID")); use: bash scripts/run_revision.sh status"; exit 0; fi
    if [ ! -x .venv/bin/python ]; then bash scripts/setup.sh; fi
    activate
    pip install -q -e . --no-deps
    python -c "import pytest" 2>/dev/null || pip install -q pytest
    echo "== tests and offline rehearsal (zero cost, a few minutes)"
    pytest -q tests/test_revision.py tests/test_ledger.py tests/test_client_stubber.py tests/test_runner_context.py tests/test_parse.py
    echo "== model check (a few cents)"
    ccrl revision check || { echo "Not started: every model above must answer first. Nothing else was spent."; exit 1; }
    W=$(awake)
    # shellcheck disable=SC2016
    nohup $W bash -c '. .venv/bin/activate; ccrl revision run & echo $! > runs/run_revision.child; rc=0; wait $! || rc=$?
      if [ "$rc" -ne 130 ]; then ccrl revision analyze; ccrl revision export; fi; echo "REVISION_EXIT $rc"' \
      >> "$LOG" 2>&1 < /dev/null &
    echo $! > "$PID"
    sleep 5
    if ! kill -0 "$(cat "$PID")" 2>/dev/null && ! tail -n 3 "$LOG" | grep -q "_EXIT 0"; then
      echo "the run ended at once; last lines of $LOG:"; tail -n 15 "$LOG"; exit 1
    fi
    echo "started in the background (pid $(cat "$PID")). Log: $LOG"
    echo "Check with: bash scripts/run_revision.sh status   (the machine must stay on and online)"
    ;;
  status)
    activate
    if alive "$PID"; then echo "RUNNING (pid $(cat "$PID"))"; else echo "NOT RUNNING"; fi
    ccrl revision status
    tail -n 3 "$LOG" 2>/dev/null | cut -c1-400 || true
    ;;
  log) tail -f "$LOG" ;;
  stop)
    if alive "$PID"; then
      kill -INT "$(cat "$CHILD")" 2>/dev/null || true
      echo "stopping the whole run after the calls in flight; resume with: bash scripts/run_revision.sh start"
    else echo "not running"; fi
    ;;
  export)
    activate
    ccrl revision analyze
    ccrl revision export
    ;;
  *) echo "usage: bash scripts/run_revision.sh start|status|log|stop|export"; exit 2 ;;
esac
