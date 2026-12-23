# M5 proposal: teacher traces (GATE). Pilot ready; no paid call made

Date: 2026-12-23. Status: **pilot code written and dry-run only; waiting for the owner to confirm that `OPENROUTER_API_KEY` is set.** Rulings: D67. Nothing has been sent to any provider and the key has not been read.

## 1. What was read (read-only, public)
- OpenRouter's public model list and per-model endpoint lists (all three models exist), its public zero-data-retention endpoint list, its provider list, and its routing, reasoning-token and logging documentation.
- Hugging Face model cards for the licenses and revisions (D67 has the revisions): V4.1 Flash 1214 MIT, Qwen3.8 27B Apache-2.0, V4 Pro 0813 MIT.
- **Not read:** DeepInfra's own terms and privacy pages (outside the allowlist). If you want them read, add `deepinfra.com` or read them yourself.

## 2. Pilot design (revised, D68)
| Arm | Model (provider endpoint) | Mode |
|---|---|---|
| A | DeepSeek V4.1 Flash 1214 (DeepInfra `fp8`) | native thinking, effort low; the model's reasoning becomes the `<think>` block |
| B | the same model | reasoning off; prompted to write a short `<think>` rationale |
| C | Kimi K3.1 Pro (DeepInfra `bf16`) | native thinking, effort low |
| D | DeepSeek V4 Pro 0813 (DeepInfra `fp8`) | native thinking, effort low (same mode as A, so A against D isolates model size) |

200 stratified SFT-pool prompts (100 NVD across the 8 CWE branches, 100 ATT&CK across the 14 tactics, rare labels included; 65 items carry a rare label), 2 samples each, no gold labels sent. Request: 2,048 max tokens, temperature 0.7, top_p 0.95, provider pinned (`only` one endpoint, no fallback, `data_collection: deny`, `enforce_distillable_text`, `require_parameters`, plus `zdr`). The system prompt names the pinned versions: ATT&CK Enterprise v17.1 (plan) and CWE 4.17. A trace is kept only if the format is valid, the ID is valid in the pinned set, it equals gold, `<think>` is at most 800 tokens, finish_reason is not `length`, and `<think>` holds no ATT&CK ID or tactic name outside v17.1.

**Cost.** Dry run: worst case $10.78 (all calls using 2,048 tokens), typical $4.87; Kimi is about three quarters of it. The arms run cheapest first (B, A, D, C) and the script **stops by itself at $10 billed** and asks. **Report after the pilot:** per arm, exact-match yield overall, by tactic and CWE branch and for rare labels; format-valid rate; length-finish rate; `<think>` length distribution; post-version leakage rate; billed tokens per call including reasoning; cost per kept trace; a 20-trace read per arm for post-hoc rationalization; and an empirical cascade estimate (Flash first, failed prompts to a stronger teacher, teacher logged per trace).

## 3. After the pilot: full-run proposal (separate approval)
I send the model choice, tries per prompt, estimated cost and expected yield, the 50-trace audit plan (50 random kept traces, seed 42, about half NVD and half ATT&CK, read against a six-point checklist: grounded in the prompt text, answer follows from the reasoning, no hint of the gold label before it is derived, no copy of the instruction, readable and not repetitive, within the length cap; counts per criterion with a 95% interval), the pass rates by tactic and CWE branch, and the input-only EPI distribution of kept traces with the frozen entity list (threshold proposed, not applied). Checkpoints: stop and ask if the projected or actual cost passes 1.5 times the approved estimate or $25, whichever is higher. If the yield is too low or the traces are weak, I propose more tries or a stronger teacher rather than a smaller dataset.

## 4. State
`OPENROUTER_API_KEY` is not visible to my shell (checked as set or unset only, never read), so **the pilot has not run**. It needs the variable in the environment of the terminal that runs Claude Code, then `scripts/m5_pilot.py --go`.
