#!/usr/bin/env bash
# The GPU checks and the timing run before any GRPO training (reports/M7_plan.md, section 4, steps 1 and 2). About 1 GPU hour.
# Needs the pruned pool, frozen and committed (scripts/m7_pool.py), and the committed row
# | DNN | APPROVED: go for the M7 smoke test and timing run | Owner |
# Safe to start again: legs that are done are skipped. Exit code 3: stop and ask.
# Start: nohup setsid bash scripts/m7_smoke.sh DNN >> logs/m7_smoke.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
go="${1:?give the number of the decision}"
stamp() { date "+%F %H:%M:%S"; }
mkdir -p logs
for leg in beta0 straight repeat resumed engine base timing; do
  log="logs/m7_smoke_${leg}.log"
  echo "$(stamp) START $leg"
  .venv/bin/python -u scripts/m7_grpo.py smoke "$leg" --go "$go" >> "$log" 2>&1
  code=$?
  if [ "$code" != 0 ]; then
    echo "$(stamp) FAIL $leg (see $log)"
    grep "^STOP AND ASK" "$log" | tail -n 1
    tail -n 2 "$log"
    exit "$code"
  fi
  echo "$(stamp) DONE $leg"
done
.venv/bin/python scripts/m7_grpo.py verdict
