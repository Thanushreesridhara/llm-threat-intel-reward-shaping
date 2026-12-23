# M7 plan: seed plan, prompts per step and wall-clock time (PROPOSAL, needs the owner's approval)

Nothing here has run. Time figures come from [reports/week1_profile.md](week1_profile.md) (measured: 110.5 s per step at 8 prompts per step, 56.2 s at 4, G=6, completion cap 1,024). They scale linearly with prompts per step (13.8 s per prompt per step); values for 16 and 32 prompts per step are **extrapolated, not measured**. Real post-SFT completions are probably shorter, so these lean high. One GPU runs one job at a time (12.6 GB device peak of 16 GB), so all times add.

## 1. Seed plan
- **Final seeds: 42, 1337, 80085 for every arm: A, B', B'' and C.** Three is the minimum; none of the claims rest on one seed.
- **One Model A per seed (A_42, A_1337, A_80085).** The GRPO run with seed s starts from A_s, in all three arms, with the same prompt order. This keeps the matching protocol (same init, order and hyperparameters for a given seed) and includes SFT variance in the spread. The alternative (one shared A) would hide it.
- **Pruned GRPO pool:** pruned once, with A_42, and shared by all runs including C1 (brief, errata). Flag: A_1337 and A_80085 did not take part in the pruning.
- **Analysis:** per seed, the paired differences C minus B', C minus B'' and B'' minus B', each on Dev-Accept with the paired bootstrap; then the three per-seed differences are reported side by side, not averaged into one interval.
- **Optional extra seeds (7 and 2024) for B', B'' and C only**, if after three seeds a Dev-Accept interval for a main comparison is inconclusive. The decision uses Dev-Accept only, before M10. It adds 6 GRPO runs plus 2 SFT runs. It needs a separate approval.
- Ablations C1 (no SFT, 1,000 steps) and C2 (no brevity term): one seed each (42), as in [docs/design.md](design.md).
- An exact-resume test (20 steps against 10 + resume + 10) passes before any final run.

## 2. Prompts per step, to try on the validation split only
Profile baseline: 8 prompts per step (G=6). Larger values lower the gradient variance and use more of the pool (500 steps at 8 is 4,000 prompt draws, about one pass over a 3,000-4,000 prompt pool). The cost is linear, and peak memory should not change because accumulation does the work (12.3 GB at 4 and 12.6 GB at 8; **16 and 32 are untested**).
- **Step 0:** a 3-step memory and speed probe at 16 and 32 prompts per step: about 0.6 h.
- **Sweep on B' (seed 42, Dev-Select only; Dev-Accept and the sealed pools are not touched):**
  - Equal compute (equal prompt draws): 8 prompts for 100 steps, 16 for 50, 32 for 25. 3.1 h each, 9.2 h in total.
  - Equal steps: 16 and 32 prompts for 100 steps, 6.1 h and 12.3 h (the 8-prompt run is shared). 18.4 h.
- **Equal-compute check on C (seed 42):** the same three runs, 9.2 h, in case the choice depends on the reward.
- **What decides:** Dev-Select accuracy and format rate at each checkpoint, and the training signals that need no labels: fraction of groups with zero reward variance, mean |A_i|, gradient-norm variance, KL.
- **Limit of this test (stated up front):** one seed and 250 Dev-Select items. A difference under about 8 accuracy points cannot be told from noise. The probe can reject a clearly worse setting. It cannot rank close ones. If the result is close, I propose the cheaper setting (8) and say so.
- Sweep total: about 37 h plus 0.6 h probe plus about 2 h of Dev-Select evaluation.

## 3. Wall-clock time of each choice (GPU hours, one job at a time)
| Item | 8 prompts/step | 16 prompts/step | 32 prompts/step |
|---|---|---|---|
| One 500-step GRPO run | 15.4 h | 30.7 h (extrapolated) | 61.4 h (extrapolated) |
| 9 final runs (B', B'', C x 3 seeds) | 138.6 h | 276.5 h | 552.9 h |
| C1 (1,000 steps) + C2 (500 steps) | 46.1 h | 92.1 h | 184.3 h |
| **Added over the 8-prompt plan, final runs + ablations** | 0 | **+184 h (7.7 days)** | **+553 h (23 days)** |
| Optional extra seeds (6 runs) | +92.4 h | +184.3 h | +368.6 h |

Other items (do not depend on prompts per step):
- Three SFT runs (A): about 0.3 h each, **assumed**. The frozen set is about 0.76 M tokens per epoch (264 tokens per example plus template), two epochs; the throughput of 1,500 to 3,000 tokens per second is a guess, to be measured at M6.
- Dev evaluation: about 15 min per 250-item pass (estimate from B1: about 3.2 s per prompt for four generations at 4,096 tokens; trained models may be faster). Five checkpoint passes per run and one Dev-Accept pass at the end: about 1.5 h per run, 13.5 h for the 9 final runs.
- Optional LR sensitivity (5e-6, 1e-5, 2e-5; one seed; B', B'', C; 100 steps each; Dev-Select only): 9 runs of 3.1 h, 27.6 h at 8 prompts per step. It needs a separate approval, as the brief says.

**Totals at 8 prompts per step:** final GRPO 138.6 h + ablations 46.1 h + SFT 1 h + evaluation about 13.5 h + sweep about 40 h = **about 239 GPU hours, about 10 days of continuous running**. At 16 prompts per step the final runs and ablations double (about 423 h in total, about 17.6 days). I recommend 8 unless the sweep shows a clear gain at 16, and I recommend deciding on training signals as well as on the 250-item accuracy.

## 4. What I need from you
1. Approve or change the seed plan (section 1), including whether the extra seeds are allowed.
2. Approve the sweep (section 2), or set the prompts per step directly.
3. M6 first: the SFT prompt decision (see D72, "most specific") comes before any of this.
