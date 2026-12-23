# M5 full run: arm B teacher traces (D70), 2026-12-23

Counts only. No trace text and no pool ID is in this file; traces and per-prompt lists stay in `outputs/m5_full/` (local, git-ignored).

Run: `scripts/m5_full.py --go-b --rpm 60 --pause-usd 2` in tmux `m5_full_b`, log `logs/m5_full_b.log`. Teacher `deepseek/deepseek-v4.1-flash-1214`, endpoint `deepinfra/fp8`, reasoning off, prompted think rationale, 2,000 SFT-pool prompts, 4 samples (8,000 calls), seeds offset by 100. No fallback. No pause rule fired (cost, error rate, format-valid). Billed **$0.4377** (estimate $0.45).

| Measure | Value |
|---|---|
| Format valid | 96.0% of calls |
| Valid ID in the pinned set | 95.7% |
| Kept (all D68 rules) | 4,758 of 8,000 calls (59.5%); NVD 51.3%, ATT&CK 67.7% |
| Length finish | 14 calls (0.2%) |
| Post-version leakage in the think block | 24 calls (0.3%) |
| Chatter flag (crude phrase list), all calls / kept traces | 3.8% / 109 of 2,701 |
| Prompts with at least one kept trace | 1,407 of 2,000 (NVD 614 of 1,000; ATT&CK 793 of 1,000) |
| Prompts with no trace | 593 (NVD 386, ATT&CK 207) |
| Kept traces after the 2-per-prompt cap | 2,701 (1,294 prompts with 2, 113 with 1) |
| Labels with a kept trace | 331 of 425 (94 with none) |

Leakage triggers: 5 uses of `TA2541` (a threat-actor name, not a tactic ID; a false positive of the unknown-TA-ID rule), sub-technique IDs absent from v17.1 (T1113.001, T1082.001, T1125.001, T1091.001, T1486.001), and the phrase "defense impairment" (4).

Per tactic, prompts with a trace / prompts: collection 49/70, command-and-control 96/120, credential-access 42/48, defense-evasion 182/247, discovery 168/196, execution 95/129, exfiltration 20/25, impact 27/31, initial-access 39/45, lateral-movement 24/30, persistence 86/104, privilege-escalation 88/103, reconnaissance 8/10, resource-development 27/37.
Per CWE root branch: CWE-284 65/138, CWE-664 278/512, CWE-682 21/24, CWE-691 20/32, CWE-693 58/79, CWE-703 27/37, CWE-707 174/258, CWE-710 33/45 (CWE-435 1/1, CWE-697 0/1).

**Finding: the exact-gold filter drops broad labels.** CWE-119 has 13 of 60 prompts with a trace; CWE-77, CWE-74 and CWE-668 have none; CWE-284 has 1 of 8. The teacher, blind, prefers a more specific child (CWE-125, CWE-787, CWE-78) that is valid but not the gold label. Parent-level labels are therefore under-represented in the SFT set. 19 labels with at least 5 prompts have under 50% coverage; 31 of 99 such labels are fully covered. This matters for an ontology reward that gives credit for parents.

Audit of 50 kept traces (seed 42, 25 NVD and 25 ATT&CK, six-point checklist): see the chat report. Fallback: none run (D70, test failed).
