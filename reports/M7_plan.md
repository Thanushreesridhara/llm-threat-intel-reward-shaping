# M7 plan: arms, seeds, tests and GPU time

**DRAFT for the owner's approval, 2026-12-25 (D89). Nothing here has run.** It follows the independent review ([M7_review.md](M7_review.md)) and replaces the plan of D73 and D85, which stays in the git history (commit 5f6deeb). Figures marked *open* come from Model A's rollouts (D88), which are not in yet.

**What changed**

| | Before | Now |
|---|---|---|
| KL term | beta 0.02 | beta 0 in all arms, with a test |
| Pruning | drop prompts with 0 of 8 or 8 of 8 right | drop only 8 of 8 |
| Arms | B', B'', C | B', C and a new control R; B'' only on a condition |
| Seeds | 3, and 2 more after a null result | 5, fixed now |
| Main comparison | three tests on Dev-Accept, seed by seed | one test on the sealed holdout at M10, then one more only if it succeeds |
| Prompts per step | sweep over 8, 16, 32 | 8, no sweep |
| Dev-Accept | final comparison | go or no-go only |

## 1. Arms
Only the credit for a wrong but valid ID differs. An exact ID earns 1.0 and an invalid one -0.5 in every arm, and the format and brevity terms are the same.

| Arm | Credit for a wrong but valid ID | Runs |
|---|---|---|
| **B'** | 0 | 5 seeds |
| **C** | 0.5 parent, 0.4 child, 0.15 sibling, 0.05 shared tactic or category, else 0 | 5 seeds |
| **R**, new control | C's values at C's rates, given without looking at the ontology | 5 seeds |
| B'' | 0.5 parent or child, else 0 | 5 seeds, only if section 3 says so |
| C1: C without SFT, 1,000 steps | as C | 1 seed (42) |
| C2: C without the brevity term | as C | 1 seed (42) |

**Why R.** C differs from B' in two ways: more answers earn something, and what they earn follows the ontology. R has the first and lacks the second. If C beats B' but not R, partial credit helped and the ontology is not shown to matter.

**How R pays.**
1. Take Model A's rollouts on the kept prompts. Per family, count how often C pays 0.5, 0.4, 0.15, 0.05 and 0 for a wrong but valid answer. These rates are fixed before training.
2. SHA-256 of prompt ID, answer ID and training seed gives a number from 0 to 1. It picks the credit according to the rates.
3. So the same prompt, answer and seed always get the same credit, another seed gives another assignment, and no graph is used beyond the check for a valid ID.

## 2. The same in every arm
- **Start:** Model A, the seed-42 model of the SFT set chosen under D87. One Model A for all GRPO seeds.
- **Prompts:** the GRPO pool without the 1,000 SFT-choice prompts, pruned once with Model A (8 samples per prompt, only prompts with 8 of 8 right are dropped), then frozen with a hash. **An answer counts as right if it earns the exact credit within its first 1,024 tokens**, because training stops an answer there. `scripts/open_pools.py` is the only way to these prompts and refuses to give them out without the SFT-choice list.
- **Settings:** 500 steps, 8 prompts per step, 6 answers per prompt, learning rate 1e-5, at most 1,024 new tokens, Dr. GRPO loss, no reward scaling, sampling as in the evaluation. No sweep, and no tuning per arm.
- **beta 0.** No arm is pulled towards the untrained model. The test has three parts, and no run starts before it passes:
  1. every arm's trainer has beta 0 and no reference model;
  2. on a fixed batch the loss and the gradient stay the same when the reference log-probabilities are replaced by wrong ones, and they do change with beta 0.02, so the test is able to fail;
  3. the first logged steps show no KL loss and no scoring pass for a reference.
- **Seeds: 42, 1337, 80085, 7 and 2024.** None is added or dropped after a result is known. For a given seed all arms see the same prompts in the same order.

## 3. Checks on Model A's rollouts, before any training
| Check | Rule | Result |
|---|---|---|
| Prompts kept | below 3,000: stop and ask | *open* |
| R against C, per answer | for each seed, the share of wrong valid answers with credit within 3 points of C, and the mean credit within 10% | *open* |
| R against C, per group of 6 | reported, no limit (see below) | *open* |
| B'' | runs only if its advantages correlate with those of C below 0.95: total reward, groups of 6, kept prompts, answers cut at 1,024 tokens, mean of 20 draws (`scripts/m7_advantages.py`) | *open* |

**What 0.95 means.** For two arms with signals of equal size, about 32% of the signal still differs at a correlation of 0.95. On the teacher's answers (a proxy, prompts with 8 of 8 right left out) the correlation is 0.997 and 8% differs.

**R cannot match C in everything.** In C the credits cluster: on some prompts most wrong answers earn something, on others none do. The hash spreads them evenly. On the teacher's saved answers (a proxy: 1,092 SFT-pool prompts that are not always right, ID term only):

| | C | R, five seeds | B' |
|---|---|---|---|
| Wrong valid answers with credit | 55.2% | 53.4 to 56.1% | 0% |
| Mean credit | 0.165 | 0.156 to 0.166 | 0 |
| Groups of 6 without reward variance | 42.6% | 36.3 to 37.5% | 50.6% |
| Mean absolute advantage | 0.152 | 0.168 to 0.173 | 0.179 |

So R gives a signal in somewhat more groups than C, and a slightly larger one. If C still beats R, density cannot be the reason.

## 4. Order and stop rules
1. M7 code and its tests: beta 0, R, pool exclusion, answer-type logging, exact resume (20 steps against 10 + stop + 10).
2. A short timing run with real prompts (D13). It replaces the time estimates in section 8.
3. Seed 42 for B', C and R. Then one check:
   - **Stop only if no arm has moved from Model A.** An arm has moved if its answers on Dev-Select differ from Model A's by more than a second sample of Model A does (95% paired bootstrap interval of the excess above 0).
   - The script prints only "moved" or "not moved" for each arm. It prints no accuracy, so **which arm leads cannot play a role.**
4. The other four seeds, one seed at a time, all arms of a seed before the next seed. Then C1 and C2.
5. **Dev-Accept once, for go or no-go to M10.** Go if every final model has at least 95% valid format, and neither B' nor C is clearly worse than Model A (interval over seeds and items not entirely below 0). C minus B' is not computed there. No-go means stop and ask.

## 5. Tests at M10
**Measure:** exact match with the gold ID at 4,096 tokens, mean of 5 answers per item, on the 1,750 items of the sealed holdout. They are opened once.

**Interval:** one 95% interval over the 5 seeds and the 1,750 items together (`crossed_interval` in `src/ctirl/eval/stats.py`), differences paired by seed and item.

1. **Primary: C against B'.** C wins if the lower end is above 0.
2. **C against R, only if C wins the first test.** Same rule. Testing in this order keeps the chance of any false claim at that of one test.

| Result | What may be claimed |
|---|---|
| C beats B' and R | credit that follows the ontology helps |
| C beats B', not R | partial credit helps; the ontology is not shown to matter |
| C does not beat B' | no gain shown |

Everything else is descriptive: single seeds, each family, B'', C1, C2, the temporal split and the public benchmarks.

## 6. Power
Simulated with the reviewer's `scripts/m7_power.py`, in its final version: 1,750 items, 5 seeds, interval over seeds and items, item variance 0.15. Chance that a true gain is found:

| True gain | seeds spread by 1.0 point | **1.5 points (assumed)** | 2.5 points |
|---|---|---|---|
| 0 points (false claim) | 2.7% | **2.7%** | 2.6% |
| 1 point | 26% | **17%** | 10% |
| 2 points | 70% | **49%** | 25% |
| 3 points | 95% | **81%** | 48% |
| 5 points | 100% | **99.5%** | 87% |

If half of the item noise is common to all seeds, the figures change by at most 8 points, and false claims stay at or below 3.0%.

- The plan can find a gain of 3 points or more. **At the assumed spread a true gain of 1 or 2 points is more likely missed than found**, and "no gain shown" must be reported that way.
- Both tests succeed less often than one. If C is truly 3 points better than B' and than R, that chance is at least 62%.
- The old plan (250 items, 3 seeds) found a 3-point gain with a chance of 19%, or 47% with its extra-seed rule.
- The spread between GRPO seeds is an assumption. The simulation is repeated once two seeds are trained; the number of seeds does not change.

## 7. Logged per arm
- **Answer types:** shares of exact, parent, child, sibling, unrelated and invalid answers, in training and on Dev-Select every 100 steps. This shows whether an arm drifts to parent IDs, which can pay under C and B'' and never under B'.
- Reward terms separately, share of groups without reward variance, mean absolute advantage, gradient norm, answer length, format validity, entropy, 4-gram repetition.
- The highest- and lowest-paid answers at each checkpoint, some of them read by hand.

## 8. GPU time
One job at a time. The upper figure uses the profile of M1 (110.5 s per step, with every prompt and answer at full length). Real prompts have 140 tokens on average and Model A's answers about 60 to 140, so the likely figure is much lower. **It is a guess from token counts until the timing run.**

| Item | Upper | Likely |
|---|---|---|
| B', C and R, 5 seeds each (15 runs of 500 steps) | 231 h | 35 to 60 h |
| C1 (1,000 steps, long answers because it has no SFT) | 31 h | 31 h |
| C2 (500 steps) | 15 h | 2 to 4 h |
| Dev-Select at 5 checkpoints and Dev-Accept once, 17 models | 5 h | 5 h |
| Resume test and timing run | 1 h | 1 h |
| **Total** | **283 h (12 days)** | **about 75 to 100 h (3 to 4 days)** |
| B'', if it runs | +78 h | +12 to 20 h |

The old plan had 213 h. The sweep (14 h) is gone; R and two more seeds are new.

## 9. Limits
- **The holdout is not a clean Phase 2 test.** Phase 2A trains on it, and M10 will have used it. Phase 2 needs another test set, or a part of the holdout reserved before M10.
- One Model A: the interval covers GRPO seeds and items, not the spread between SFT runs.
- R matches C on Model A's answers. The match can drift as the arms train; the logged answer types will show it.
- Without a KL term a model may drift further from Model A. Format validity and answer length are watched, and Dev-Accept is the gate.
- v2.4 failed its audit (D84), and the quote set gives no argument for its answers. **No claim that the model's explanations are reliable**, whichever set wins.
- SFT-choice may have near-duplicates among the training prompts. It is not a test set for these models.

## 10. For the owner to decide
1. **Approve this plan**, or change it.
2. **One Model A for all seeds?** I read D87 that way. The other choice is one Model A per seed: two more SFT runs (about 30 minutes), and the result would then also cover the spread between SFT runs. Pruning and R's rates would still come from the seed-42 model.
3. **Prompts over the 1,536-token limit.** 13 of the 6,000 are longer (the longest has 2,706 tokens). I propose to leave them out of the pruned pool rather than cut them.
4. **Token limit for the pruning.** I count right answers within the first 1,024 tokens, as the reviewer suggests (section 2). The other choice is the whole answer, up to 4,096 tokens.
5. The limits I had to choose: 3 points and 10% for R (section 3), the definition of "moved" (section 4), and 95% format validity for the go (section 4).
