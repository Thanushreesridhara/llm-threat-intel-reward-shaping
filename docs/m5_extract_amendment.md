# D79 amendment 1: the full screen, the fallback round, and the audit (D80, 2026-12-24)

Written and hashed before the full screen. The D79 rule, prompt, labels and check (`docs/m5_extract_rule.md`, `scripts/m5_extract.py`) are unchanged, including the clause that rejects "parent" for an ID with no children. The runner is `scripts/m5_extract_run.py`.

**A. Screen.** `moonshotai/kimi-k3.1-pro` through OpenRouter on `deepinfra/bf16`, rank order, 20 requests per minute. A trace whose screen reply is not usable is not flagged (D79); the number of such traces in the selection is reported.

**B. Fallback, once, only if a coverage gate fails after A.**
- **Prompts (this changes D79).** The D79 code lists only prompts that had a kept trace and lost it in the screen. Now: every one of the 2,000 SFT-pool prompts with no clean trace after A, in both families. This includes the prompts that never had a kept trace. "Clean" means kept by all filters and not flagged by the screen. The list is fixed when B starts.
- **Samples.** 8 more from the arm B teacher (`deepseek/deepseek-v4.1-flash-1214`, `deepinfra/fp8`), with the same prompt and settings. The seed formula goes on from samples 0 to 7 to samples 8 to 15. They are stored in a separate file; the v2 calls are not changed.
- **Filters.** The same rules in the same order (D68, D72, D73, D74, D76, D77 preference, D78), then the same screen.
- **Disclosure.** These prompts had 16 samples, all others 8. Coverage after B is therefore not like for like with v1 and v2. The prompts with 16 samples are the ones on which the teacher fails most often, so their kept traces are more strongly selected.

**Stop rules.** One checkpoint for A and B together: $25 billed. If a gate still fails after B: stop, no second round, no looser gate. Gates are unchanged: prompts with a trace at least 1,397, ATT&CK leaf at least 75.8%, CWE leaf at least 79.3%.

**After the gates pass.**
- **Fresh 30 (v6):** seed 790601, 17 ATT&CK and 13 NVD, one trace per prompt. Prompts in any earlier read, audit, validation or unused file, and the 200 pilot prompts, are left out.
- **Audit of 100:** seed 790602, one trace per prompt, the same exclusions, and no prompt from the 30. Strata as in D75: 34 prompts not covered by v1, 33 rare labels, 33 parent-level labels. If a stratum is too small, random traces fill it.
- **Criteria:** grounded; the answer follows; no hint of the gold label; no copied instruction; readable; length; and, new, **every taxonomy relation the trace states is correct in the pinned graph**. Each needs at least 95 of 100. For the seventh, a trace fails if one stated or clearly implied relation is wrong, including "parent" for an ID with no children. A trace that names no relation passes.
- The audit is read by Claude and is not the independent read.
