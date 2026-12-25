#!/usr/bin/env bash
# The six SFT runs of D87, one after another. Safe to start again: a finished run is skipped, an interrupted one resumes.
# Start: nohup setsid bash scripts/m6_runs.sh >> logs/m6_runs.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
stamp() { date "+%F %H:%M:%S"; }
for seed in 42 1337 80085; do
  for data in v24 quote; do
    out="outputs/m6/sft/${data}_${seed}"
    log="logs/m6_sft_${data}_${seed}.log"
    if [ -f "$out/check.ok" ]; then echo "$(stamp) SKIP $data $seed"; continue; fi
    if [ ! -f "$out/adapter/adapter_model.safetensors" ] || ! grep -q adapter_sha256 "$out/runs.jsonl" 2>/dev/null; then
      resume=""
      if [ -f "$out/config.json" ]; then resume="--resume"; fi
      echo "$(stamp) START $data $seed $resume"
      python -u scripts/m6_sft.py train --data "$data" --seed "$seed" --out "$out" --full --go D87 --save-steps 50 $resume >> "$log" 2>&1 \
        || { echo "$(stamp) FAIL training $data $seed (see $log)"; exit 1; }
    fi
    python -u scripts/m6_sft.py check --out "$out" >> "$log" 2>&1 \
      || { echo "$(stamp) FAIL check $data $seed (see $log)"; exit 1; }
    touch "$out/check.ok"
    echo "$(stamp) DONE $data $seed"
  done
done
echo "$(stamp) ALL SIX DONE"
