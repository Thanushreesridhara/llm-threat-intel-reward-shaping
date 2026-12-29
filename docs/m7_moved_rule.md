# M7: has an arm moved from Model A? (D91)

Written and hashed before any GRPO run. Code: `scripts/m7_moved.py`, `paired_bootstrap` in `src/ctirl/eval/stats.py`.

**Amended on 2026-12-25, before any M7 run (owner, after the review of `56a72f9`):** weights that are not finite numbers mean stop and ask, and never "moved". Before, such an arm counted as moved, so a run that had broken down could have let M7 go on. Only item 7 changed. SHA-256 of the text before: `35dc621cd3c9faebc38dd8af2d08ed585e8915d5a64b97212903d632962f3223`.

**Amended on 2026-12-29, before any M7 run (owner, after the recheck of `5154a5f`):** the result lists every change of the conditions and every stop that the owner has let pass. A reader has to see when arms were not made under one set of conditions. Only the output changed (item 6). SHA-256 of the text before: `0b859169c731aa1e0d5285592ae4c17a1fe704b4bac637830b273e1015cc775b`.

## The owner's rule (section 4 of `reports/M7_plan.md`)
- After seed 42 of B', C and R: stop only if no arm has moved from Model A.
- An arm has moved if its answers on Dev-Select differ from Model A's by more than a second sample of Model A does (95% paired bootstrap interval of the excess above 0).
- The script prints only "moved" or "not moved" for each arm. It prints no accuracy, so which arm leads cannot play a role.

## How it is computed
1. **Answers.** The 250 Dev-Select items. Five answers per item from the last-step model of each arm, ten from Model A, all made by `scripts/run_eval.py`. The answer is the ID that the evaluation parser reads in the 4,096-token view. No answer counts as one more kind of answer. The gold ID, the answer type and the score are not read.
2. **Two samples of Model A.** Answers 6 to 10 stand for Model A. Answers 1 to 5 are the second sample; they have the same random seeds as the five answers of an arm.
3. **Distance.** For one item, the squared distance between two sets of answer shares, estimated from pairs of answers: share of equal pairs within the first sample, plus the same within the second, minus twice the share of equal pairs between them. An answer is never paired with itself. If both samples come from the same model, the expected distance is 0.
4. **Excess.** Distance of the arm from Model A, minus distance of the second sample from Model A, per item.
5. **Interval.** `paired_bootstrap` over the 250 items, 1,000 resamples, seed 42. The arm has moved if the lower end is above 0.
6. **Result.** One line per arm, and yes or no per arm in `outputs/m7/moved.json`, written once. Below that, and in the file, one entry for each change of the conditions, each stop and each run with weights that are not finite that the owner has let pass; no line if there is none. If no arm has moved, the exit code is 3: stop and ask.
7. **Weights that are not finite.** The check is not made: stop and ask, exit code 3. Such an arm has no answer on any item (section 4 of the plan). If the owner decides that M7 goes on, it counts as not moved, and the line says why.

## Why a squared distance
Confirmed by the owner on 2026-12-25: shifts in the shares of the answers count, also when an arm only becomes surer of Model A's usual answer. The comparison is with a second sample of Model A that has the same number of answers. This paragraph and the heading are all that changed since the first version (`39447953…`); the rule and the code are the same.

The plain reading is the share of unequal answers. It fails when training makes an arm surer of the answer that Model A gives most often: the arm then agrees with Model A more often than Model A agrees with itself. Reinforcement learning often does exactly that.

Made-up data, 250 items, 5 answers, 400 repeats. Share of repeats in which the arm is called moved (Model A gives its usual answer 75% of the time; in brackets 67%):

| The arm is | Share of unequal answers | Squared distance |
|---|---|---|
| the same model (false alarm) | 4.5% (2.5%) | 3.5% (3.0%) |
| a little surer (shares to the power 1.5) | 0% (0%) | 38% (26%) |
| much surer (power 3) | **0% (0%)** | **100% (100%)** |
| less sure (power 0.7) | 100% (100%) | 34% (17%) |
| changed on 5% of the items | 51% (47%) | 76% (62%) |
| changed on 10% of the items | 90% (91%) | 100% (98%) |

The squared distance is weaker for an arm that only becomes less sure. With three arms, the chance that at least one is called moved although none has is about 10%.
