# M7 review: rewards, design, statistics and plan (2026-12-25)

A second chat reviewed the repository read-only, at commit `641eaa4`. It ran no training, made no paid calls and opened no sealed data. File and line numbers are for that commit. The M7 plan has been rewritten since then (D89, a draft).

**Result: M7 training should not start on the plan as reviewed.** The reward and parser code is correct: all 35 cases worked out by hand agree with it. The problems are in the training setup, the design and the statistics. Findings 1, 2, 3, 5 and 6 block M7. Finding 8 had to be settled before the full SFT runs.

The owner has already acted on the version given in the chat. The last column shows where each finding stands at commit `0757da1`. **This report does not check those changes.**

| # | Finding | Basis | Blocks M7? | Since the review |
|---|---|---|---|---|
| 1 | The KL penalty pulls every arm towards untrained Qwen, not towards Model A | confirmed in code; size not measured | yes | D89 (draft): beta 0, with a test |
| 2 | Pruning removes the prompts the hypothesis is about | rule confirmed; numbers are **proxy** | yes | D88: drop only prompts with 8 of 8 right |
| 3 | C and B'' are almost the same treatment | **proxy**, so suspected for the student | yes | D89 (draft): B'' only if the correlation is below 0.95 |
| 4 | The arms do not isolate ontology distance | confirmed | the claim, not the runs | D89 (draft): new control arm R |
| 5 | The statistics cannot detect a realistic effect, and no rule says what counts as a win | confirmed; power rests on assumed spreads | yes | D89 (draft): five fixed seeds, one primary test, one interval |
| 6 | Trained models cannot be evaluated on the validation set | confirmed | yes | code and tests in `afb7f18`; 4,096 tokens decide (D87) |
| 7 | Falling back to the parent ID can pay, and it would show late | incentive confirmed; behaviour suspected | no, if it is logged | D89 (draft): answer types logged per arm |
| 8 | The SFT choice rule favours the set that failed its audit | confirmed | no, but settle it before SFT | D87: new rule, 1,000 prompts, three seeds per set |
| 9 | About 14 h of sweep cannot answer its question; pruning time is missing | confirmed; pruning hours are an estimate | no | D89 (draft): no sweep |
| 10 | The sealed holdout is tested, trained on, then tested again | confirmed in the documents | no | D89 (draft): not a clean Phase 2 test |

**Confirmed** means checked in the code, the data or the documents. **Suspected** means that it follows from the design, but only the trained student can show it.

**Proxy numbers.** The student had produced no rollouts at the time. Numbers marked **proxy** come from the teacher's 16,000 saved answers instead (2,000 SFT-pool prompts, 8 answers each). They show how the rewards behave on plausible answers, not how Model A will behave, and must be computed again on Model A's rollouts. Groups of 6 are drawn from the same 8 answers that decide the pruning, so in training more groups will have zero reward variance than shown here.

## Findings

### 1. The KL penalty pulls every arm towards untrained Qwen, not towards Model A
- **Where:** `scripts/smoke_grpo.py:193` (`beta=0.02`, as in the brief); in the installed packages `unsloth/models/rl.py:5104`, `unsloth/models/rl_replacements.py:1174` and `trl/trainer/utils.py:1531-1560`.
- **Evidence:** Stock TRL keeps a frozen copy of the starting adapter as the reference for the KL term. Unsloth 2026.12.13 removes that copy and switches the adapter off instead. Its own comments say that the base model is the reference, and the trainer it generated for the smoke run holds no copy. GRPO continues Model A's adapter, so the reference is Qwen without the SFT.
- **What goes wrong:** Every arm is pushed to undo the SFT. B'' and C have smaller advantages than B' (RMS 0.35 and 0.34 against 0.41, proxy), so the same penalty holds them back more, and this mixes with the reward comparison. C1 has no SFT and starts at its own reference, so C1 against C is affected too.
- **Smallest fix:** `beta=0` in all arms, or merge Model A into the base weights before GRPO. Test that the KL term is absent, or about 0 at step 0. A change of beta departs from the brief, so it is the owner's decision.

### 2. Pruning removes the prompts the hypothesis is about
- **Where:** the brief and the research plan (prune at 0% and at 100% right); `reports/M7_plan.md:8`; `DECISIONS.md:98` (C6, "success" still open); `docs/ARCHITECTURE.md:65` (ask the owner below 3,000 prompts).
- **Evidence (proxy):** On 25% of the prompts none of the 8 answers is exact. On 55% of those C still pays for at least one answer, B'' on 33% and B' on none. These are the prompts where partial credit can teach something that an exact match cannot. After pruning at both ends little of that is left: 11.4% of groups have zero reward variance under B' and 10.2% under C. Only 29% of the prompts survive, about 2,060 of 7,000.
- **What goes wrong:** The comparison leaves out the prompts where the arms differ most, and the pool falls below the 3,000 limit.
- **Smallest fix:** Drop only the prompts with 8 of 8 right, or keep a fixed share of those with 0 of 8. Decide before the pruning run. Dropping only 8 of 8 keeps 55% (proxy): about 3,820 of 7,000, or 3,280 of the 6,000 left after D87. Zero variance is then 50.6% under B' and 42.5% under C.

### 3. C and B'' are almost the same treatment
- **Where:** `src/ctirl/rewards/ontology.py:16-21`; `reports/M7_plan.md:9`.
- **Evidence (proxy):** On the prompts that survive the pruning, the advantages of B'' and C correlate at 0.998 (0.997 to 0.998 over 20 draws). The part that differs is 7% of C's signal. Between B' and C it is 39%, at a correlation of 0.955. Siblings are only 2% of the answers, and a shared tactic or category pays only 0.05.
- **What goes wrong:** C against B'' will very likely show no difference, whether ontology distance helps or not. The B'' runs are a third of the final GRPO time (46.2 of 138.6 h).
- **Smallest fix:** Compute this again on Model A's pruning rollouts. If it holds, make C against B' the main comparison and C against B'' a secondary one, or change the tiers before any run.

### 4. The arms do not isolate ontology distance
- **Where:** `docs/design.md:11`; `src/ctirl/rewards/ontology.py:16-21`; `DECISIONS.md:95` (C3 already notes the child credit).
- **Evidence:** From B' to C three things change at once: the graph is used, more answers earn something, and the advantages get smaller. From B'' to C the credit for a child, a sibling and a shared tactic all change together.
- **What goes wrong:** If C wins, "any graded credit helps" explains it as well as "ontology distance helps".
- **Smallest fix:** A control arm that pays C's credit values to randomly chosen IDs (15.4 h per seed). Without it, claim only that graded credit helps.

### 5. The statistics cannot detect a realistic effect, and no rule says what counts as a win
- **Where:** `reports/M7_plan.md:9-10`; D14; D73.
- **Evidence:** Chance that a rule claims a gain, from `scripts/m7_power.py`, with 250 items. The spread between seeds (1.5 points) and the item variance (0.15) are assumptions.

| Item noise | True gain | 3 seeds | 3 seeds, 2 more if the interval includes 0 | 5 fixed seeds | 5 fixed seeds, interval over seeds and items |
|---|---|---|---|---|---|
| separate for each seed | none (false claim) | 2.5% | 4.3% | 2.5% | 2.1% |
| | 3 points | 19% | 47% | 43% | 44% |
| | 5 points | 39% | 84% | 83% | 83% |
| half of it common to all seeds | none (false claim) | 6.0% | 13.4% | 11.5% | 2.3% |
| | 3 points | 29% | 59% | 56% | 30% |
| | 5 points | 52% | 86% | 85% | 67% |

- **What goes wrong:** Three seeds usually miss a gain of 3 to 5 points. Adding seeds only when the first interval includes zero raises false claims from 2.5% to 4.3%. All seeds are scored on the same items, and an interval over seeds cannot see the item noise they share: if half of it is shared, false claims reach 6.0% with three seeds and 13.4% with the extra-seed rule. The plan also sets three comparisons side by side for each seed and never says which result counts as a win.
- **Smallest fix:** Fix the number of seeds now, five if affordable (+92.4 h). Register one main comparison with one interval over seeds and items. That interval gave 1.8% to 3.0% false claims in the settings I tried.

### 6. Trained models cannot be evaluated on the validation set
- **Where:** `scripts/run_eval.py:46` and `:106`; `src/ctirl/eval/tasks.py:55`.
- **Evidence:** The runner knew three systems (`b1`, `b2`, `fsec`). It could not load an adapter or the validation pool, and it reported no invalid-ID rate. No document said whether the score at 1,024 or at 4,096 tokens decides, although training stops at 1,024.
- **What goes wrong:** Every arm, seed and checkpoint of the plan needs Dev scores. A token limit chosen after seeing results is a free choice.
- **Smallest fix:** Support for adapters and the validation pool, with tests, and the deciding limit named in advance. `afb7f18` adds this. I read that code but did not run it with a model.

### 7. Falling back to the parent ID can pay, and it would show late
- **Where:** `src/ctirl/rewards/ontology.py:16-21`; `src/ctirl/eval/scoring.py:59`; `docs/ARCHITECTURE.md:419` (logging list).
- **Evidence:** A model that knows the parent earns 0.5 for answering it. Guessing the child pays more only if the guess is right more than 50% of the time under B'', and 41% under C, where a wrong sibling still earns 0.15: (0.5 − 0.15) / 0.85. Under B' the guess always pays. Answering the parent every time pays in no arm: the mean ID reward falls from 0.67 to 0.48 under C and B'', and from 0.61 to 0.21 under B' (proxy).
- **What goes wrong:** An arm with partial credit may learn to stop one level too high when it is unsure. The CTIBench ATE task cuts sub-techniques to their parent, so it cannot show this, and the split by label type comes only at M10.
- **Smallest fix:** Log the shares of exact, parent, child, sibling, unrelated and invalid answers for each arm, in training and on Dev.

### 8. The SFT choice rule favours the set that failed its audit
- **Where:** `reports/M7_plan.md:65` and `:70`; D84; D86; `docs/m6_quote_rule.md:29`.
- **Evidence:** v2.4 stays unless the quote set is clearly better on 250 items, with one run each. A quote set that is truly 3 points better would be chosen only 18% of the time. D84 says that the flaw favours no arm. But 97% of the traces use parent or child wording, the errors are in such statements, and C and B'' pay for exactly those relations. The quotes are picked with the help of the teacher's reasoning, so the comparison set is not independent.
- **What goes wrong:** The set with the failed audit is kept almost whatever happens, and the result reads as if it had been tested.
- **Smallest fix:** Compare both sets on 1,000 or more GRPO prompts that are then kept out of training (this needs the owner's exception to the validation-only rule). Or keep the quote set unless v2.4 is clearly better.

### 9. About 14 h of sweep cannot answer its question, and pruning time is missing
- **Where:** `reports/M7_plan.md:17-24`, `:30` and `:40`; D13.
- **Evidence:** The plan itself says that the sweep cannot see differences under about 8 points and that it covers B' only. The pruning rollouts (7,000 prompts x 8) are in no total; I estimate 4 to 16 GPU hours. Nothing checks that 500 steps move the model before 138.6 h are committed.
- **What goes wrong:** About 14 h of GPU time buy no decision, and a setup that does not learn is found late.
- **Smallest fix:** Drop the sweep and use 8 prompts per step, with the 30 to 50 timing steps of D13. After seed 42, stop only if no arm has moved away from Model A, never because of which arm leads.

### 10. The sealed holdout is tested, trained on, then tested again
- **Where:** `docs/ARCHITECTURE.md:233` and `:430`; the brief.
- **Evidence:** The holdout is evaluated at M10, becomes the training pool of Phase 2A, and is evaluated again with the sealed pools at the end of Phase 2.
- **What goes wrong:** The second score is measured on prompts used for training.
- **Smallest fix:** State that the holdout is not a Phase 2 test set, or reserve a part of it now.

## Checked and found sound
- **Rewards and parser:** 35 of 35 hand-worked cases agree. They cover several parents, revoked and deprecated IDs, siblings, Pillars, the wrong family and malformed answers. The expected values were written down before the code was run. I also put 14 deliberate faults into copies of the reward code, and the cases caught each one.
- **Two harmless quirks:** an answer in address form (`T1059/001`) reads as the parent. Two answer blocks count as no answer in training, but the evaluation still reads an ID.
- **Graphs:** 679 active techniques, each sub-technique under the parent its ID names; 943 active CWE entries, no cycles.
- **Shared reward terms:** format and brevity are the same functions in every arm.
- **Training loss:** the Dr. GRPO loss and the grouping by prompt are right in TRL 1.20.0 and unchanged in the trainer that Unsloth generates.
- **v2.4:** the hash, 2,702 rows, 1,464 prompts, answers equal to the labels, and coverage counts are as stated. What D84 says about CWE relations is correct.
- **Leakage:** the SFT, GRPO and validation pools share no IDs and no identical texts. 19 of 3,500 GRPO vulnerability texts name their own CWE.
- **Tests:** all 400 pass on the CPU at `0757da1` with these files; 35 of them are new. `docs/ARCHITECTURE.md:81` still says 167.

**Not checked:** the sealed pools, `verify_frozen.py` (it reads them), the removal of near-duplicates of the benchmarks, and anything that needs the GPU.

## Corrections and changes since the version given in the chat
- **Power.** The first simulation treated item noise as independent between seeds. All seeds are scored on the same items, so it was too kind to rules that look at the seeds only. The second half of the table in finding 5 is new.
- **Unclear answers.** 35 of the 16,000 teacher answers have no single clean answer block. They now count as no answer, as in training; the first version read them more loosely. This moves one prompt, and zero variance after pruning is 11.4% against 10.2% (the chat said 12% against 10%).
- **Power table of the draft plan.** Section 6 of the draft used an earlier version of `m7_power.py`. The script now uses the project's own interval (`crossed_interval`). False claims rise from 2.0% to 2.6% and from 2.3% to 2.7% (seeds spread by 1.0 and 1.5 points), and the chance to find a gain of 1 or 2 points rises by at most 2 points. Nothing changes for gains of 3 points or more. I did not edit the plan.
- **New:** the size of the difference between arms (finding 3), the effect of dropping only 8 of 8 (finding 2), the loss check in Unsloth's trainer, and the 14 faults.

## Open
1. The size of the KL effect (finding 1) was not measured.
2. All proxy numbers have to be computed again on Model A's rollouts.
3. The spread between seeds and the item variance are assumptions. Replace them once two or more seeds are trained.
4. The draft plan does not say which token limit counts when a prompt is pruned for 8 of 8 right answers (D88). Training stops at 1,024 tokens, so I suggest counting right answers within the first 1,024. The evaluation runner saves up to 4,096.
5. The changes made since the review (D87 to D89) have not been checked.

## How to run it again
Run with `.venv/bin/python`. All of this uses the CPU only, and no trace or item text is printed.

| Command | Gives |
|---|---|
| `scripts/m7_advantages.py outputs/m5_v2/arm_B.jsonl --pool sft --text-field content --answer-only` | the proxy numbers |
| `scripts/m7_advantages.py ROLLOUTS --gold-field gold --where mode=sampled --cut-tokens 1024` | the same for Model A's rollouts; the row "not always exact" is the pool of D88 |
| `scripts/m7_power.py`, then with `--shared 0.5` | the two halves of the table in finding 5 |
| `scripts/m7_power.py --seeds 1 --extra 0 --seed-sd 0 --item-var 0.2` | the 18% in finding 8 |
| `-m pytest tests/test_reward_hand_cases.py` | the 35 hand-worked cases |

**Reading the correlation:** for two arms with signals of equal size, 0.95 means that about 32% of the signal differs, and 0.998 about 6%. The script also prints the measured share.

`m7_advantages.py` was checked against numbers worked out by hand on made-up rollouts. `m7_power.py` agrees with `crossed_interval` on simulated item tables. The KL, loss, graph, trace and leakage checks were one-off checks and have no script here.
