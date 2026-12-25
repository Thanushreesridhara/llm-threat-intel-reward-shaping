#!/usr/bin/env bash
# The pruning rollouts of Model A (D99, D100): the GRPO prompts of at most 1,536 tokens x 8 new answers, sampled as in training. No training.
# Seed 1000: samples 0 to 7 use the seeds 1000 to 1007. The rollouts for information only (D98) used 42 to 49.
# Safe to start again: finished blocks of 500 prompts are kept. After a crash it tries again by itself. It freezes nothing.
# Start: nohup setsid bash scripts/m7_prune.sh >> logs/m7_prune.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH"
stamp() { date "+%F %H:%M:%S"; }
out="outputs/m7/prune"
if [ -f "$out/grpo-train.jsonl" ]; then echo "$(stamp) ALREADY DONE"; exit 0; fi
for try in 1 2 3; do
  until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2500 ]; do echo "$(stamp) WAIT the GPU is in use"; sleep 60; done
  echo "$(stamp) START try $try"
  python -u scripts/run_eval.py --system adapter --adapter outputs/m6/sft/v24_42/adapter --tasks grpo-train --samples 8 --training-sampling \
    --sampling-seed 1000 --chunk 500 --prompt-tokens-max 1536 --out "$out" >> logs/m7_prune_run.log 2>&1 && { echo "$(stamp) DONE"; exit 0; }
  echo "$(stamp) FAIL try $try (see logs/m7_prune_run.log)"
  sleep 30
done
echo "$(stamp) NOT DONE"
exit 1
