# M7 plan: arms, seeds, tests and GPU time

**Approved by the owner on 2026-12-25, with the changes of D91. Only the pruning rollouts have run (D102), and GRPO training starts only on the owner's go.** The plan follows the independent review ([M7_review.md](M7_review.md)) and replaces the plan of D73 and D85, which stays in the git history (commit 5f6deeb). The results of section 3 come from the pruning rollouts of Model A (D99, D102).

**What changed against the old plan**

| | Before | Now |
|---|---|---|
| KL term | beta 0.02 | beta 0 in all arms, with a test |
| Pruning | drop prompts with 0 of 8 or 8 of 8 right | drop only 8 of 8, counted within the first 1,024 tokens |
| Arms | B', B'', C | B', C and a new control R; B'' only on a condition |
| Seeds | 3, and 2 more after a null result | 10 if a run takes 5 hours or less, otherwise 5; decided once, before training |
| Final model of a run | not stated | always the last step |
| Main comparison | three tests on Dev-Accept, seed by seed | one test on the sealed holdout at M10, then one more only if it succeeds |
| Prompts per step | sweep over 8, 16, 32 | 8, no sweep |
| Dev-Accept | final comparison | go or no-go only |

## 1. Arms
Only the credit for a wrong but valid ID differs. An exact ID earns 1.0 and an invalid one -0.5 in every arm, and the format and brevity terms are the same.

| Arm | Credit for a wrong but valid ID | Runs |
|---|---|---|
| **B'** | 0 | all seeds |
| **C** | 0.5 parent, 0.4 child, 0.15 sibling, 0.05 shared tactic or category, else 0 | all seeds |
| **R**, new control | C's values, given without looking at the ontology | all seeds |
| B'' | 0.5 parent or child, else 0 | all seeds, only if section 3 says so |
| C1: C without SFT, 1,000 steps | as C | 1 seed (42) |
| C2: C without the brevity term | as C | 1 seed (42) |

**Why R.** C differs from B' in two ways: more answers earn something, and what they earn follows the ontology. R has the first and lacks the second. If C beats B' but not R, partial credit helped and the ontology is not shown to matter.

**How R pays.** There are two versions, and section 3 picks one before any training. Both are fixed beforehand from Model A's rollouts on the kept prompts, cut at 1,024 tokens. The same prompt, answer and seed always get the same credit, and another seed gives another assignment.

- **Even.** Per family, count how often C pays 0.5, 0.4, 0.15, 0.05 and 0 for a wrong but valid answer. A hash (SHA-256) of prompt ID, answer ID and training seed gives a number from 0 to 1, which picks the credit according to these rates.
- **Clustered.** In C the credits cluster: on some prompts most wrong answers earn something, on others none do. To keep that, a hash of prompt ID and training seed picks another kept prompt of the same family as **donor**. A hash of prompt ID, answer ID and training seed then picks one of the credits that C pays to the donor's wrong valid answers. A prompt can be a donor only if it has such an answer.

## 2. The same in every arm
- **Start:** Model A, the v2.4 model with seed 42 (owner, D99). It failed its audit and is used under a documented exception (D84). One Model A for all GRPO seeds.
- **Prompts:** the GRPO pool without the 1,000 SFT-choice prompts and without the 13 prompts over 1,536 tokens. It is pruned once with Model A (8 new samples per prompt, seed 1000, D100; only prompts with 8 of 8 right are dropped), then frozen with a hash. **An answer counts as right only if it appears within the first 1,024 tokens, for all arms** (D90). Training stops an answer there. `scripts/open_pools.py` is the only way to these prompts and refuses to give them out without the SFT-choice list.
- **Settings:** 500 steps, 8 prompts per step, 6 answers per prompt, learning rate 1e-5, at most 1,024 new tokens, Dr. GRPO loss, no reward scaling, sampling as in the evaluation. No sweep, and no tuning per arm.
- **Sampling of the training: temperature 0.6 in all arms** (owner, D99), the same as in every evaluation. The test of temperature 1.0 failed ([M6.md](M6.md), section 7), and no exception was made.
- **beta 0.** No arm is pulled towards the untrained model. The test has three parts, and no run starts before it passes:
  1. every arm's trainer has beta 0 and no reference model;
  2. on a fixed batch the loss and the gradient stay the same when the reference log-probabilities are replaced by wrong ones, and they do change with beta 0.02, so the test is able to fail;
  3. the first logged steps show no KL loss and no scoring pass for a reference.
- **Seeds.** The number is decided once, after the timing run and before seed 42 starts. A run's time is 500 times the mean step time of the timing run, warm-up steps left out.

  | A 500-step run takes | Seeds |
  |---|---|
  | 5 hours or less | 42, 1337, 80085, 7, 2024, 11, 101, 555, 3407, 9001 |
  | more | 42, 1337, 80085, 7, 2024 |

  For a given seed all arms see the same prompts in the same order. **They share only part of the sampling:** every answer has a fixed request seed, but the engine does not repeat its answers exactly (D106; section 9).
- **Final model:** the checkpoint of step 500, or step 1,000 for C1. No early stopping and no choosing between checkpoints.

## 3. Checks on Model A's rollouts, before any training
Answers are cut at 1,024 tokens. Groups of 6 use the total reward and the mean of 20 draws.

| Check | Rule | Result |
|---|---|---|
| Prompts kept | below 3,000: stop and ask | **4,308 of 5,987, passed** (ATT&CK 2,467, CWE 1,841) |
| Limits for R, both versions | for each of the ten seeds, the share of wrong valid answers with credit is within 3 points of C, and the mean credit within 10% | **even: allowed** (worst seed 1.4 points, 3.2%); **clustered: not allowed** (4.3 points, 15.8%) |
| Which version of R | of the versions within the limits, the one whose share of groups without reward variance is closer to C's (mean over the ten seeds); if neither is within the limits: stop and ask | **even** |
| B'' | runs only if its advantages correlate with those of C below 0.95 (`scripts/m7_advantages.py`) | **0.994, so B'' does not run** |

The limits are checked for all ten seeds, because the number of seeds is decided later.

**Both versions of R against C** on the 4,308 kept prompts (D102). For R: mean of the ten seeds, lowest and highest in brackets.

| | C | R even | R clustered | B' |
|---|---|---|---|---|
| Wrong valid answers with credit | 53.9% | 54.1% (53.1 to 55.3) | 57.4% (56.8 to 58.1) | 0% |
| Mean credit of a wrong valid answer | 0.126 | 0.126 (0.122 to 0.129) | 0.141 (0.137 to 0.146) | 0 |
| Groups of 6 without reward variance | 26.9% | 17.0% (16.4 to 17.4) | 35.2% (34.9 to 35.6) | 43.3% |
| Mean size of the advantage | 0.187 | 0.217 (0.216 to 0.219) | 0.191 (0.190 to 0.192) | 0.201 |

**R even matches C in how often and how much it pays, but not in how many groups get a signal:** 9.9 points fewer groups are without variance. The clustered version is closer there (8.3 points), but it is outside both limits, so the rule does not consider it. What this means for C against R is said below the trial.

**What 0.95 means.** For two arms with signals of equal size, about 32% of the signal still differs at a correlation of 0.95. On the teacher's answers (a proxy, prompts with 8 of 8 right left out) the correlation is 0.997 and 8% differs.

**Trial on the teacher's saved answers** (a proxy: 1,092 SFT-pool prompts that are not always right, ID term only, ten seeds). The rule and the code were committed first (D91). Model A's rollouts decide, not this table:

| | C | R even | R clustered | B' |
|---|---|---|---|---|
| Wrong valid answers with credit | 55.2% | 53.4 to 56.1% | 55.8 to 60.3% | 0% |
| Mean credit | 0.165 | 0.152 to 0.168 | 0.168 to 0.190 | 0 |
| Groups of 6 without reward variance | 42.6% | 36.0 to 37.5% | 48.5 to 49.7% | 50.6% |
| Mean absolute advantage | 0.152 | 0.168 to 0.173 | 0.149 to 0.154 | 0.179 |
| Within the limits | | yes | **no** (worst seed: 5.0 points, 15%) | |

- The even version spreads the credits, so more groups have a signal than in C. The clustered version overshoots: a donor whose wrong answers all earn the same gives every wrong answer of the prompt the same credit.
- The clustered version also pays too much here. Prompts with few wrong answers earn more credit per answer, and they are picked as donors as often as the others.
- **What this means for C against R:** the even version has more signal than C, so if C still beats it, the amount of signal is not the reason. The clustered version has less, so there it could be part of the reason.

## 4. Order and stop rules
1. M7 code and its tests: beta 0, R, pool exclusion, answer-type logging, exact resume (20 steps against 10 + stop + 10). In this test only, the repeated and the resumed run train on the saved answers of the uninterrupted run, because the engine does not repeat its own (D107). The limits did not change.
2. A short timing run with real prompts (D13). It fixes the number of seeds and replaces the time estimates in section 8.
3. Seed 42 for B', C and R. Then one check:
   - **Stop only if no arm has moved from Model A.** An arm has moved if its answers on Dev-Select differ from Model A's by more than a second sample of Model A does (95% paired bootstrap interval of the excess above 0).
   - **Shifts in the shares of the answers count** (settled by the owner, 2026-12-25). So an arm that only becomes surer of Model A's usual answer has moved as well. The second sample of Model A has the same number of answers as the arm, five per item. The rule in full: [m7_moved_rule.md](../docs/m7_moved_rule.md).
   - The script prints only "moved" or "not moved" for each arm. It prints no accuracy, so **which arm leads cannot play a role.**
4. The other seeds, one seed at a time, all arms of a seed before the next seed. Then C1 and C2.
5. **Dev-Accept once, for go or no-go to M10.** Go if every final model except C1 has at least 95% valid format, and neither B' nor C is clearly worse than Model A (interval over seeds and items not entirely below 0). C minus B' is not computed there. No-go means stop and ask.
   - **C1 cannot cause a no-go** (settled by the owner on 2026-12-25, before any M7 run; D97). Its valid format is reported. C1 starts without SFT and is descriptive only.

**When a run goes wrong**
- A crashed run is resumed from its last checkpoint.
- A finished run is never repeated because of its result.
- A run that diverges is reported and counted: its last-step model enters every test like the others.
- **A run whose weights are no longer finite numbers stops M7, and the owner is asked first** (owner, 2026-12-25, before any M7 run). It is then reported and counted, and all its answers count as wrong. It is never repeated or dropped because of its result.

## 5. Tests at M10
**Measure:** exact match with the gold ID at 4,096 tokens, mean of 5 answers per item, on the 1,750 items of the sealed holdout. They are opened once.

**Interval:** one 95% interval over all seeds and the 1,750 items together (`crossed_interval` in `src/ctirl/eval/stats.py`), differences paired by seed and item.

1. **Primary: C against B'.** C wins if the lower end is above 0.
2. **C against R, only if C wins the first test.** Same rule. Testing in this order keeps the chance of any false claim at that of one test.

| Result | What may be claimed |
|---|---|
| C beats B' and R | credit that follows the ontology helps |
| C beats B', not R | partial credit helps; the ontology is not shown to matter |
| C does not beat B' | no gain shown |

**Everything else is descriptive:**
- Model A, B1 and B2 on the same items, and **each arm against Model A**, with the same kind of interval. This shows whether GRPO helped at all. It decides nothing.
- Single seeds, each family, B'', C1, C2, the temporal split and the public benchmarks.

## 6. Power
Simulated with the reviewer's `scripts/m7_power.py`: 1,750 items, interval over seeds and items, item variance 0.15. Chance that a true gain is found, if the seeds spread by 1.5 points (assumed):

| True gain | 5 seeds | 5 seeds, shared noise | **10 seeds** | **10 seeds, shared noise** |
|---|---|---|---|---|
| 0 points (false claim) | 2.7% | 2.7% | **2.5%** | **2.5%** |
| 1 point | 17% | 16% | **36%** | **22%** |
| 2 points | 49% | 48% | **89%** | **65%** |
| 3 points | 81% | 80% | **99.7%** | **94%** |
| 5 points | 99.5% | 99.4% | **100%** | **100%** |

"Shared noise" means that half of the item noise is common to all seeds: some items suit one arm in every seed. More seeds cannot average that out, so **ten seeds help less than the plain figures suggest.** How much is shared is not known before two seeds are trained.

The same for other spreads between seeds, without shared noise and, in brackets, with it:

| True gain | 5 seeds, spread 1.0 | 5 seeds, spread 2.5 | 10 seeds, spread 1.0 | 10 seeds, spread 2.5 |
|---|---|---|---|---|
| 1 point | 26% (21%) | 10% (11%) | 54% (26%) | 18% (15%) |
| 2 points | 70% (62%) | 25% (27%) | 98% (75%) | 56% (45%) |
| 3 points | 95% (92%) | 48% (51%) | 100% (98%) | 89% (79%) |

- **With 5 seeds the plan can find a gain of 3 points or more, with 10 seeds one of 2 to 3 points.** A true gain of 1 point is more likely missed than found in nearly every case, and "no gain shown" must be reported that way.
- Both tests succeed less often than one. If C is truly 3 points better than B' and than R, that chance is at least 60% with 5 seeds and 88% with 10, at the assumed spread.
- The old plan (250 items, 3 seeds) found a 3-point gain with a chance of 19%, or 47% with its extra-seed rule.
- The simulation is repeated once two seeds are trained. The number of seeds does not change then.

## 7. Logged per arm
The log serves the report. It never picks a checkpoint or ends a run.
- **Answer types:** shares of exact, parent, child, sibling, unrelated and invalid answers, in training and on Dev-Select every 100 steps. This shows whether an arm drifts to parent IDs, which can pay under C and B'' and never under B'.
- **False relations per arm** (owner, D99): the share of outputs that state a false relation between IDs, for Model A and every arm, by the rule of [m6_relation_rule.md](../docs/m6_relation_rule.md). It is a lower bound, decides nothing, and is reported only after the last training run.
- Reward terms separately, share of groups without reward variance, mean absolute advantage, gradient norm, answer length, format validity, entropy, 4-gram repetition.
- The highest- and lowest-paid answers at each checkpoint, some of them read by hand.

## 8. GPU time
One job at a time. **These are guesses from token counts until the timing run.** Real prompts have 140 tokens on average and Model A's answers about 60 to 140, so I expect about 2.3 to 4 h per run and therefore ten seeds. The profile of M1, with every prompt and answer at full length, gives 15.4 h per run.

| Item | 10 seeds (a run takes 5 h or less) | 5 seeds (a run takes more) |
|---|---|---|
| B', C and R, 500 steps each | 30 runs: 70 to 150 h | 15 runs: 75 to 231 h |
| C1 (1,000 steps, long answers because it has no SFT) | 31 h | 31 h |
| C2 | 2 to 5 h | 5 to 15 h |
| Dev-Select at 5 checkpoints and Dev-Accept once | 10 h | 5 h |
| Resume test and timing run | 1 h | 1 h |
| **M7** | **114 to 197 h (5 to 8 days)** | **117 to 283 h (5 to 12 days)** |
| B'', if it runs | +23 to 50 h | +25 to 78 h |
| **M10** | **95 to 475 h** (36 systems) | **65 to 270 h** (21 systems) |

**What M10 covers:** the trained models (all seeds of B', C and R, plus C1, C2 and Model A), B1, B2 and the Foundation-Sec reference. Each gets 5 samples and a greedy pass (D49, D56) on the holdout, the temporal split, CTIBench and MMLU-Pro, and CyberSOCEval (not B2, D40).
- **References:** about 30 h together, from the times measured in M3: B1 16 h, Foundation-Sec 8 h, B2 5 h.
- **Trained models:** 2 to 3.5 h each if their answers stay as short as Model A's, up to 13.5 h each if they are as long as in the earlier estimate (D49). The length decides, and it is only known at M10.
- B'' would add 5 or 10 more systems.

The old plan had 213 h for M7.

## 9. Limits
- **The holdout is not a clean Phase 2 test.** Phase 2A trains on it, and M10 will have used it. Phase 2 needs another test set, or a part of the holdout reserved before M10.
- **Model A's false relations concern parent and child IDs, and arm C rewards parent and child IDs** (owner, D99). 14.75% of the outputs of the v2.4 models state a false relation. C could strengthen this habit, or profit from it, more than B' does. The reward reads only the final ID, so training does not correct what the reasoning says. This is why the rate is reported per arm. No claim that the model's explanations are reliable.
- **A run cannot be repeated exactly** (measured on 2026-12-29, D106). With the same weights, prompts and request seeds, two runs shared only 21 to 27 of 48 answers word for word in the first step, before any update. After 10 steps their weights were 92% of the trained distance apart. So a seed does not fix a result: training again with the same seed gives another model, and a published run can be repeated only in the statistical sense.
- **Arms with the same seed share prompts and their order, but only part of the sampling.** The comparison stays fair, because no arm is favoured. But pairing the arms by seed removes less chance than it would with an engine that repeats itself, so the spread between seeds contains this extra chance. The power figures of section 6 do not assume shared sampling; whether the assumed spread of 1.5 points holds is seen after two seeds.
- One Model A: the interval covers GRPO seeds and items, not the spread between SFT runs.
- R matches C on Model A's answers. The match can drift as the arms train; the logged answer types will show it.
- Without a KL term a model may drift further from Model A. Format validity and answer length are watched, and Dev-Accept is the gate.
- v2.4 failed its audit (D84), and the quote set gives no argument for its answers. **No claim that the model's explanations are reliable**, whichever set wins.
- SFT-choice may have near-duplicates among the training prompts. It is not a test set for these models.

## 10. Settled and open
**Settled by the owner (D91):** the plan; one Model A; the 13 long prompts left out; the 1,024-token limit at pruning; the limits of 3 points and 10% for R, the definition of "moved", and 95% valid format for the go. Added on 2026-12-25: for "moved", shifts in the shares of the answers count (section 4, step 3); C1 is left out of the 95% rule (D97; section 4, step 5).

**My readings, to correct if wrong:** the limits for R hold for all ten seeds; a donor needs at least one wrong valid answer; a run with weights that are not finite counts as all wrong; a run's time is taken from the timing run.

**Settled by the owner on 2026-12-25 (D99):** Model A is the v2.4 model with seed 42, and training samples at 0.6 in all arms.

**Open now:** the reviewer's check of `scripts/m7_pool.py` before the pool is fixed. Rollouts of three options exist for information only ([M6.md](M6.md), section 8; D96, D98); they fill no *open* cell of this plan.

**Open, before M10:** a separate script for the false relations per arm (section 7). It stays outside the hashed training code, so adding it does not stop M7.

**Open, before M10:** B2's three examples show the CTIBench answer format, not the format of the holdout prompts. Either B2 runs on the holdout with these examples, or it gets examples in the right format, written without looking at any test item.
