#!/usr/bin/env bash
# Rollouts for information only (D96): three ways to start GRPO, 6,000 GRPO prompts x 8 answers each. No training.
# Safe to start again: finished blocks of 500 prompts are kept and a finished option is skipped. After a crash it tries again by itself.
# --information-only marks them, so scripts/m7_pool.py refuses them for the pruned pool.
# Start: nohup setsid bash scripts/m6_options.sh >> logs/m6_options.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH"
stamp() { date "+%F %H:%M:%S"; }
missing=0
option() {  # folder, model, more settings
  local out="outputs/m6/options/$1" log="logs/m6_options_$1.log"
  if [ -f "$out/grpo-train.jsonl" ]; then echo "$(stamp) SKIP $1"; return; fi
  for try in 1 2 3; do
    until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2500 ]; do echo "$(stamp) WAIT the GPU is in use"; sleep 60; done
    echo "$(stamp) START $1, try $try"
    python -u scripts/run_eval.py --system adapter --adapter "outputs/m6/sft/$2/adapter" --tasks grpo-train --samples 8 --chunk 500 \
      --information-only "${@:3}" --out "$out" >> "$log" 2>&1 && { echo "$(stamp) DONE $1"; return; }
    echo "$(stamp) FAIL $1, try $try (see $log)"
    sleep 30
  done
  missing=1
}
option quote_42_t1 quote_42 --training-sampling
option v24_42_t1 v24_42 --training-sampling
option v24_42_t06 v24_42
if [ "$missing" = 1 ]; then echo "$(stamp) NOT ALL DONE"; exit 1; fi
echo "$(stamp) ALL THREE DONE"
