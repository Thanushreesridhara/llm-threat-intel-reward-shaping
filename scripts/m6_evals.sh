#!/usr/bin/env bash
# Evaluation of the six SFT models on SFT-choice (D87): 1,000 prompts, 5 samples, the same settings for all. Safe to start again.
# Start: nohup setsid bash scripts/m6_evals.sh >> logs/m6_evals.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
stamp() { date "+%F %H:%M:%S"; }
for seed in 42 1337 80085; do
  for data in v24 quote; do
    run="outputs/m6/sft/${data}_${seed}"
    out="outputs/m6/eval/${data}_${seed}"
    log="logs/m6_eval_${data}_${seed}.log"
    if [ ! -f "$run/check.ok" ]; then echo "$(stamp) FAIL $data $seed: no checked model"; exit 1; fi
    if [ -f "$out/sft-choice.jsonl" ]; then echo "$(stamp) SKIP $data $seed"; continue; fi
    echo "$(stamp) START $data $seed"
    python -u scripts/run_eval.py --system adapter --adapter "$run/adapter" --tasks sft-choice --samples 5 --chunk 500 --out "$out" >> "$log" 2>&1 \
      || { echo "$(stamp) FAIL $data $seed (see $log)"; exit 1; }
    echo "$(stamp) DONE $data $seed"
  done
done
echo "$(stamp) ALL SIX EVALUATED"
