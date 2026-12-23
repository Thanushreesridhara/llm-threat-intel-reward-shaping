# M5 pilot results (D68), 2026-12-23

Run: 4 arms x 200 prompts x 2 samples, DeepInfra, billed total $1.10 (B 0.022, A 0.043, D 0.335, C 0.700). No gold label sent.
Commands: `scripts/m5_pilot.py --go` (arms B, A, D; arm C hit the new-account limit of 20 requests/min on call 21 and stopped itself), then `--go --arms C` with a 20 rpm pace added to the script, then `--score`, `--read A|B|C|D`. Full tables: `outputs/m5_pilot/score.txt` (local).

Two harness findings
1. Arm C: HTTP 429 (20 rpm). Resumed, same calls, no extra spend beyond the approved pilot.
2. Arm B: `reasoning.effort=none` still returned the prompted `<think>` text in the `reasoning` field (383/400 calls, 0 reasoning tokens billed), `content` held only the answer. The first score read 0% yield; scoring now rebuilds the trace from the reasoning field as for native arms. No new calls.

| arm | kept | format valid | length finish | think >800 | leakage | cost/kept | meta-chatter |
|---|---|---|---|---|---|---|---|
| B Flash, prompted rationale | 54.8% | 95.8% | 0.0% | 0.2% | 0.2% | $0.0001 | 5% |
| A Flash, native low | 55.0% | 94.0% | 1.8% | 9.0% | 1.0% | $0.0002 | ~all |
| D V4 Pro, native low | 53.2% | 95.8% | 2.0% | 6.8% | 2.8% (one looped trace) | $0.0016 | 26% |
| C Kimi K3.1 Pro, native low | 42.2% | 72.0% | 0.0% | 0% | 0.8% | $0.0041 | 87% |
