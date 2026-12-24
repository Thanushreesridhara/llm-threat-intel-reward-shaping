# M7 plan: seed plan, prompts per step and wall-clock time (seeds and sweep approved 2026-12-24; nothing has run; no approved SFT set: v2 is a reference only, D75 correction)

The owner approved the seed plan and the sweep design on 2026-12-24 (D73). Nothing here has run, and M7 has not started. Time figures come from [reports/week1_profile.md](week1_profile.md) (measured: 110.5 s per step at 8 prompts per step, 56.2 s at 4, G=6, completion cap 1,024). They scale linearly with prompts per step (13.8 s per prompt per step); values for 16 and 32 prompts per step are **extrapolated, not measured**. Real post-SFT completions are probably shorter, so these lean high. One GPU runs one job at a time (12.6 GB device peak of 16 GB), so all times add.

## 1. Seed plan
- **Final seeds: 42, 1337, 80085 for every arm: A, B', B'' and C (approved).** Three is the minimum; none of the claims rest on one seed.
- **One Model A per seed (A_42, A_1337, A_80085).** The GRPO run with seed s starts from A_s, in all three arms, with the same prompt order. This keeps the matching protocol (same init, order and hyperparameters for a given seed) and includes SFT variance in the spread. The alternative (one shared A) would hide it.
- **Pruned GRPO pool:** pruned once, with A_42, and shared by all runs including C1 (brief, errata). Flag: A_1337 and A_80085 did not take part in the pruning.
- **Analysis:** per seed, the paired differences C minus B', C minus B'' and B'' minus B', each on Dev-Accept with the paired bootstrap; then the three per-seed differences are reported side by side, not averaged into one interval.
- **Extra seeds 7 and 2024 (approved only under this rule):** for B', B'' and C together, never for one arm alone, and only if, after the three seeds, the interval over seeds for the main comparison includes zero. The interval is over the per-seed paired differences on Dev-Accept (three values: wide by construction, so it will often include zero; the rule is as the owner set it). It adds 6 GRPO runs plus 2 SFT runs, +92.4 h of GRPO at 8 prompts per step, plus about 9 h of evaluation.
- Ablations C1 (no SFT, 1,000 steps) and C2 (no brevity term): one seed each (42), as in [docs/design.md](design.md).
- An exact-resume test (20 steps against 10 + resume + 10) passes before any final run.

## 2. Prompts per step, to try on the validation split only
Profile baseline: 8 prompts per step (G=6). Larger values lower the gradient variance and use more of the pool (500 steps at 8 is 4,000 prompt draws, about one pass over a 3,000-4,000 prompt pool). The cost is linear, and peak memory should not change because accumulation does the work (12.3 GB at 4 and 12.6 GB at 8; **16 and 32 are untested**).
- **Step 0:** a 3-step memory and speed probe at 16 prompts per step (32 only if 16 clearly helps): about 0.4 h.
- **Sweep on B' only (one seed, 42; Dev-Select only; Dev-Accept and the sealed pools are not touched):** 8 and 16 prompts per step.
  - Equal compute (equal prompt draws): 8 prompts for 100 steps and 16 for 50 steps, 3.1 h each, 6.2 h.
  - Equal steps: 16 prompts for 100 steps, 6.1 h (the 8-prompt run is shared). Total sweep 12.3 h.
  - **32 prompts per step only if 16 clearly helps:** 25 steps (3.1 h) and 100 steps (12.3 h), +15.4 h.
- **What decides:** Dev-Select accuracy and the stability metrics that need no labels: fraction of groups with zero reward variance, mean |A_i|, gradient-norm variance, KL, format rate. "Clearly helps" means the stability metrics and the Dev-Select accuracy both favour the larger setting.
- **The winner is used for all rewards** (B', B'' and C, all seeds). The sweep does not repeat on C: if the best setting depends on the reward, this test cannot show it.
- **Limit of this test (stated up front):** one seed and 250 Dev-Select items. A difference under about 8 accuracy points cannot be told from noise. The probe can reject a clearly worse setting. It cannot rank close ones. If the result is close, I will report that and use 8.
- Sweep total: about 12.3 h plus 0.4 h probe plus about 1.5 h of Dev-Select evaluation: about 14 h (about 29 h if 32 is tried).

## 3. Wall-clock time of each choice (GPU hours, one job at a time)
| Item | 8 prompts/step | 16 prompts/step | 32 prompts/step |
|---|---|---|---|
| One 500-step GRPO run | 15.4 h | 30.7 h (extrapolated) | 61.4 h (extrapolated) |
| 9 final runs (B', B'', C x 3 seeds) | 138.6 h | 276.5 h | 552.9 h |
| C1 (1,000 steps) + C2 (500 steps) | 46.1 h | 92.1 h | 184.3 h |
| **Added over the 8-prompt plan, final runs + ablations** | 0 | **+184 h (7.7 days)** | **+553 h (23 days)** |
| Extra seeds 7 and 2024 (6 runs, only under the rule above) | +92.4 h | +184.3 h | +368.6 h |

Other items (do not depend on prompts per step):
- Three SFT runs (A): about 0.3 h each, **assumed**. The frozen v2 set (2,759 traces, 1,443 prompts) is about 0.79 M tokens per epoch (the v1 figure of 0.76 M for 2,658 traces, scaled by trace count; not re-measured), two epochs; the throughput of 1,500 to 3,000 tokens per second is a guess, to be measured at M6.
- Dev evaluation: about 15 min per 250-item pass (estimate from B1: about 3.2 s per prompt for four generations at 4,096 tokens; trained models may be faster). Five checkpoint passes per run and one Dev-Accept pass at the end: about 1.5 h per run, 13.5 h for the 9 final runs.
- Optional LR sensitivity (5e-6, 1e-5, 2e-5; one seed; B', B'', C; 100 steps each; Dev-Select only): 9 runs of 3.1 h, 27.6 h at 8 prompts per step. It needs a separate approval, as the brief says, and is not in the totals.

**Totals at 8 prompts per step:** final GRPO 138.6 h + ablations 46.1 h + SFT 1 h + evaluation about 13.5 h + sweep about 14 h = **about 213 GPU hours, about 9 days of continuous running.** If 16 wins: final runs 276.5 h + ablations 92.1 h + SFT 1 h + evaluation 13.5 h + sweep 14 h = **about 397 h, about 16.5 days.** If 32 wins (not recommended): about 781 h (32.5 days); I would stop and ask first. Extra seeds, if triggered, add about 100 h at 8.

## 4. Status
1. Seed plan: approved by the owner (D73). Extra seeds: only under the rule in section 1.
2. Sweep: approved as above (B' only, 8 and 16, 32 only if 16 clearly helps).
3. The SFT prompt decision is made (D73: the supported-ID wording). **There is no approved SFT set yet. The v2 trace set must not be used for SFT (correction to D75, 2026-12-24): the owner's read had 4 clear failures, not 3, and the gate is at most 3.** It stays frozen as a reference only: 2,759 traces for 1,443 of 2,000 prompts, SHA-256 `b78e4402...` (`data/manifests/m5_sft_traces_v2.json`; the file stays local). The 100-trace audit passed all six criteria. v1 stays frozen and is not merged with v2. The A models are trained on the set that replaces v2, once it is frozen. M6 waits for the owner's go. M7 does not start before M6 is accepted.
4. Known limit of the v2 set, to weigh before M6: wrong relation claims such as "a more specific child such as CWE-191" appear in about 9 of 100 audited traces (see D75).
