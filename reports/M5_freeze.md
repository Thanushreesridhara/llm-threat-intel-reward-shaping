# M5: SFT trace set re-scored and frozen (D72), 2026-12-23

Counts only. No trace text and no pool ID is in this file. The frozen file is local (`outputs/m5_full/sft_traces_v1.jsonl`, read-only, git-ignored). Only its hash and counts are committed (`data/manifests/m5_sft_traces.json`). Check it with `.venv/bin/python scripts/m5_freeze.py --check`.

**Frozen set: 2,658 traces for 1,397 of the 2,000 SFT-pool prompts, SHA-256 `bda30d450e5965b6624994903ba95110b92347f80bfd255c063349c6c18b1519`.** Teacher `deepseek/deepseek-v4.1-flash-1214` through `deepinfra/fp8`, reasoning off (arm B), prompt version `teacher-nonthink-v1-0ef7583f0bd4`, logged on every trace. At most 2 traces per prompt. 603 prompts have no trace. Mean 155 completion tokens per trace (maximum 480); mean 109 prompt tokens. `scripts/verify_frozen.py` still passes.

## What changed since the arm B run (D72)
| Step | Effect on the 8,000 calls |
|---|---|
| Kept under the D68 rules before this step | 4,758 |
| Fix: unknown-tactic-ID rule now matches only `TA0` followed by three digits (`TA2541` is a threat-actor name) | leakage calls 24 to 19; **5 calls readmitted** |
| New rule: copy of the teacher instructions (a run of 6 or more words from the teacher system prompt or the task and format wording) | removes **121** calls (5-word run: 154; 8-word run: 0) |
| New rule: version meta-talk (`v17.1`, `CWE 4.17`, `pinned`, "exists in ...", "in the pinned version") | removes **223** calls (126 mention `v17.1`, 90 say "exists in ..."); 6 calls trigger both rules |
| Kept after all rules | **4,425 of 8,000 (55.3%)**: NVD 1,972, ATT&CK 2,453 |
| Prompts with at least one kept call | 1,397 of 2,000 (was 1,407) |
| Traces after the 2-per-prompt cap | 2,658 (was 2,701) |

Leakage in the 8,000 calls is now 19 (0.24%). Format-valid is 96.0%. The chatter flag (a crude phrase list that also matches "the user's ...") marks 101 of 2,658 traces; it is not a keep rule.

## Coverage after the new rules
Prompts with at least one kept trace, by family: ATT&CK 783 of 1,000 (78%), NVD 614 of 1,000 (61%).

By tactic: collection 48/70, command-and-control 96/120, credential-access 41/48, defense-evasion 176/247, discovery 166/196, execution 95/129, exfiltration 20/25, impact 27/31, initial-access 38/45, lateral-movement 24/30, persistence 85/104, privilege-escalation 88/103, reconnaissance 7/10, resource-development 27/37.

By CWE root branch: CWE-284 65/138, CWE-664 278/512, CWE-682 21/24, CWE-691 20/32, CWE-693 58/79, CWE-703 27/37, CWE-707 174/258, CWE-710 33/45 (CWE-435 1/1, CWE-697 0/1).

Labels: 425 in the pool, 325 with a trace (100 without). Labels with at least 5 prompts: 99; fully covered 31; under 50% covered 19.

**Parent-level gold labels** (the label has children in the pinned graph: ATT&CK v17.1 sub-techniques, CWE 4.17 views 1000 and 1003). Per-label table: `outputs/m5_full/per_label_v2.tsv` (local).

| | Prompts with a trace | Prompts |
|---|---|---|
| ATT&CK leaf | 724 (81%) | 896 |
| ATT&CK parent-level | 59 (57%) | 104 |
| CWE leaf | 209 (84%) | 248 |
| CWE parent-level | 405 (54%) | 752 |

Named broad labels (prompts with a trace / prompts, traces): CWE-119 13/60 (21), CWE-77 0/11, CWE-74 0/6, CWE-668 0/5, CWE-284 1/8 (2), CWE-20 21/60 (41), CWE-200 24/53 (42). Note that 75% of the NVD items have a parent-level CWE gold label, because the most common CWEs (CWE-79, CWE-89, CWE-787) have children. "Parent-level" therefore covers both broad classes such as CWE-119 and canonical labels such as CWE-89 that the teacher picks readily. The label tables separate the two cases.

## Skipped paid test (decision, not a failure)
The owner's rule: if "most specific ID" is in the student prompt, skip the paid test. It is: `CWE_TASK` ("Identify the most specific CWE weakness ...") and `ATTACK_TASK` ("Use the most specific ID that fits.") in `src/ctirl/data/prompts.py`, and the teacher system prompts (`_COMMON`, `TEACHER_SYSTEM_NONTHINK`) repeat it. The teacher also receives the student task as its user message. No paid call was made. The updated test parameters (8 samples per prompt, 593 prompts, pause at $3) are not run and need the prompt decision first. See D72.

## Audit of 100 traces (seed 42)
Strata: 35 rare-label, 35 parent-level, 28 random, 2 recovered by the `TA2541` fix (only 2 such traces survive in the frozen set). 94 distinct prompts (6 prompts appear twice with different samples). Checklist counts, Wilson 95% intervals:

| Criterion | Pass | Interval | Failing traces |
|---|---|---|---|
| Grounded in the prompt text | 98/100 | 93.0 to 99.4% | 2 (one adds "persistence" the text does not state; one assumes a heap buffer the text does not state) |
| Answer follows from the reasoning | 98/100 | 93.0 to 99.4% | 2 (one flips to the parent because the description itself names it; one picks between two named weaknesses by order of mention) |
| No hint of the gold label before it is derived | 100/100 | 96.3 to 100% | none |
| No copy of the instruction | 99/100 | 94.6 to 99.8% | 1 (restates the task sentence); 2 more end with "Choose the most specific: ID", a soft echo that I count as a pass |
| Readable and not repetitive | 96/100 | 90.2 to 98.4% | 4 (circular repetition of one ID; a self-correction that names a wrong ID; two "... — no." asides) |
| Within the length cap | 100/100 | 96.3 to 100% | none (longest think block 462 tokens) |

By stratum, traces with at least one failure: rare-label 3 of 35, parent-level 3 of 35, random 1 of 28, recovered 0 of 2. Other observations: two traces state a wrong taxonomy fact in passing (a wrong name for an ID; a wrong parent). The teacher is blind and these kept traces end on the gold label, so the audit cannot show how often it would recall a label rather than derive it. 30 of the 100 are in a metadata-free local file for the owner's independent read (`outputs/m5_full/independent_read_30.txt`, key in `independent_read_30_key.tsv`; both git-ignored).
