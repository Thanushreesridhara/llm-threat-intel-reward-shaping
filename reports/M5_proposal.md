# M5 proposal: teacher traces (GATE). Pilot ready; no paid call made

Date: 2026-12-23. Status: **pilot code written and dry-run only; waiting for the owner to confirm that `OPENROUTER_API_KEY` is set.** Rulings: D67. Nothing has been sent to any provider and the key has not been read.

## 1. What was read (read-only, public)
- OpenRouter's public model list and per-model endpoint lists (all three models exist), its public zero-data-retention endpoint list, its provider list, and its routing, reasoning-token and logging documentation.
- Hugging Face model cards for the licenses and revisions (D67 has the revisions): V4.1 Flash 1214 MIT, Qwen3.8 27B Apache-2.0, V4 Pro 0813 MIT.
- **Not read:** DeepInfra's own terms and privacy pages (outside the allowlist). If you want them read, add `deepinfra.com` or read them yourself.

## 2. Pilot design
| Item | Choice |
|---|---|
| Models | `deepseek/deepseek-v4.1-flash-1214`, `qwen/qwen3.8-27b`, quality ceiling `deepseek/deepseek-v4-pro-0813` |
| Provider | DeepInfra `deepinfra/fp8` for all three (zero-data-retention endpoint, fp8, supports seed); `only` that endpoint, no fallback, `data_collection: deny`, `zdr: true`, `enforce_distillable_text: true`, `require_parameters: true` |
| Reasoning | off (`reasoning.effort: none`); billed reasoning tokens are reported to confirm they are zero |
| Generation | 1,024 tokens, temperature 0.7, top_p 0.95, one seed per call |
| Prompts | 40 SFT-pool prompts (20 NVD, 20 ATT&CK), seed 42, 2 samples each, per model: 240 calls. Texts are checked against the frozen hashes. Only the prompt text and the blind instruction are sent: no gold label, nothing from the holdout, temporal, validation or GRPO partitions |
| Student prompt | the user message below (it will also be the SFT and GRPO prompt) plus a teacher-only system message (`src/ctirl/data/prompts.py`) |
| Cost | worst case **$0.42** for all 240 calls (every call using all 1,024 tokens); typical about $0.18. Stop and ask if billed cost passes $3 |

Student prompt for an NVD item: "Identify the most specific CWE weakness that this vulnerability description is an instance of. Description: [text] Reason briefly inside `<think></think>`, then give exactly one ID inside `<answer></answer>`, for example `<answer>CWE-79</answer>`." The ATT&CK version asks for the technique or sub-technique the procedure example demonstrates.

**Reported after the pilot** (`scripts/m5_pilot.py --score`): exact-match yield; format-valid rate (the strict format reward); valid-ID rate (IDs exist in ATT&CK v17.1 or CWE 4.17); share within 800 think-plus-answer tokens; billed input, output and reasoning tokens per call; cost per call and per kept trace (kept = valid format, valid ID, equals gold, within 800 tokens); the model and provider the response names, to catch a substituted model; and the extrapolated full-run cost and yield for 2, 3, 4, 6 and 8 tries per prompt over the 2,000 SFT prompts, at most 2 kept traces per prompt (assuming the pilot rate holds and tries are independent; the pilot's two samples per prompt give a first check of independence).

## 3. After the pilot: full-run proposal (separate approval)
I send the model choice, tries per prompt, estimated cost and expected yield, the 50-trace audit plan (50 random kept traces, seed 42, about half NVD and half ATT&CK, read against a six-point checklist: grounded in the prompt text, answer follows from the reasoning, no hint of the gold label before it is derived, no copy of the instruction, readable and not repetitive, within the length cap; counts per criterion with a 95% interval), the pass rates by tactic and CWE branch, and the input-only EPI distribution of kept traces with the frozen entity list (threshold proposed, not applied). Checkpoints: stop and ask if the projected or actual cost passes 1.5 times the approved estimate or $25, whichever is higher. If the yield is too low or the traces are weak, I propose more tries or a stronger teacher rather than a smaller dataset.

## 4. What I need from you
Confirm that `OPENROUTER_API_KEY` is set (you set it; I never read it). Then I run `scripts/m5_pilot.py --go` (it refuses to start without the variable), score it, and send the full-run proposal.
