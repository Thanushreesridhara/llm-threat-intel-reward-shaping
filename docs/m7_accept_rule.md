# M7: go or no-go to M10 on Dev-Accept (D91, D97)

Written and hashed before any GRPO run. Code: `scripts/m7_accept.py`, `crossed_interval` in `src/ctirl/eval/stats.py`.

**Amended on 2026-12-25, before any M7 run (owner, D97):** the 95% limit does not hold for C1, because C1 starts without SFT and is descriptive only. Nothing else changed. SHA-256 of the text before: `6b774b60e05d631035740a14d7ea02234a68c48770fc84a181712b1e8f9ed723`.

**Amended on 2026-12-29, before any M7 run (owner, after the recheck of `5154a5f`):** the result lists every change of the conditions and every stop that the owner has let pass. A reader has to see when arms were not made under one set of conditions. Only the output changed (item 6). SHA-256 of the text before: `fe80eb4f084b21fd23e2b7156358013f78186c424d69982a9e251527ae216d31`.

## The owner's rule (section 4 of `reports/M7_plan.md`, step 5)
- Dev-Accept once, for go or no-go to M10.
- Go if every final model except C1 has at least 95% valid format, and neither B' nor C is clearly worse than Model A (interval over seeds and items not entirely below 0).
- C1's valid format is reported, but it cannot cause a no-go.
- C minus B' is not computed there.
- No-go means stop and ask.

## How it is computed
1. **When.** Only after every planned run is finished: all seeds of B', C and R (and of B'' if it runs), C1 and C2.
2. **Answers.** The 250 Dev-Accept items. Five answers per item from each final model and from Model A, made by `scripts/run_eval.py` with the settings of every other evaluation (temperature 0.6, 4,096 tokens). Each model answers once. After a crash the models that are missing answer; the others are not asked again.
3. **Valid format.** For each final model, the share of its 1,250 answers with a valid format in the 4,096-token view. The limit holds for every final model except C1, so for R, B'' and C2 as well. 95% exactly is enough. C1 answers like the others, and its share is reported.
4. **Clearly worse.** For B', and separately for C: per item and seed, the share of right answers (exact match, 4,096 tokens) minus that of Model A. `crossed_interval` gives one 95% interval over the 250 items and all seeds. The arm is clearly worse if its upper end is below 0.
5. **Weights that are not finite.** All answers of such a model count as wrong (section 4 of the plan) and none as valid, so its valid format is 0% and the result is no-go. For C1 the 0% is only reported.
6. **Result.** Printed and written once to `outputs/m7/accept.json`: the share of valid formats per final model, yes or no for "clearly worse" for B' and C, and go or no-go. Below that, and in the file, one entry for each change of the conditions, each stop and each run with weights that are not finite that the owner has let pass; no line if there is none. No-go gives exit code 3: stop and ask.
7. **What is not shown.** No accuracy, no difference and no interval. The two differences from Model A side by side would give C minus B'.

## What the check can and cannot notice
Simulated with `scripts/m7_power.py` for 250 items, item variance 0.15 and a spread of 1.5 points between seeds (assumed). Chance that an arm is called clearly worse; the first figure without shared noise, the second if half of the item noise is common to all seeds:

| True loss against Model A | 5 seeds | 10 seeds |
|---|---|---|
| 0 points (false alarm) | 2.1%, 2.3% | 2.1%, 2.4% |
| 2 points | 23%, 16% | 50%, 18% |
| 3 points | 45%, 30% | 84%, 36% |
| 5 points | 83%, 68% | 99.8%, 75% |
| 8 points | 99%, 97% | 100%, 99% |

**A go does not show that an arm is as good as Model A.** It rules out a large loss, about 5 to 8 points. Smaller losses often pass.
