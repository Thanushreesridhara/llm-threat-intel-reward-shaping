# M7: GPU checks and timing run

Date: 2026-12-29. Two runs. **The first failed at the resume test (D105, D106). The resume test was then changed (D107), and all parts ran again.**

**Result of the second run: PASSED, all checks.** Approved in D108, run once on the code of `437591f` (code hash `2d570e85434c`, conditions `ca4d5ff4f1a2`), 20:05 to 20:42, 37 minutes. No limit was changed. No GRPO run has started; the go for seed 42 is separate.

**Changed conditions and stops that the owner has let pass: none.**

## Second run: checks
| Check | Limit | Result | |
|---|---|---|---|
| beta 0, part 1: no beta, reference model or reference copy in any arm | none | none | pass |
| beta 0, part 2: wrong reference values | change nothing at beta 0, change the loss at 0.02 | as required | pass |
| beta 0, part 3: KL value or reference pass in a logged step | none | none | pass |
| **Exact resume** | see below | see below | **pass** |
| Engine uses Model A: valid format in step 1 | at least 90% | 100% | pass |
| Log-probability gap, engine against trainer, in every step | at most 0.05 | largest 0.0127 | pass |
| Engine follows the training, after 10 steps at 2e-4 | at most 0.05 from the present adapter, and clearly closer to it than to the starting one | 0.0111 from the present one, 0.2091 from the starting one | pass |
| Loss against the loss worked out by hand | within 2% of its size | largest gap 0.14% | pass |
| Every part reached its last step with finite weights | all | all | pass |
| No other part used saved answers | none | none | pass |
| Missing gold IDs | none | none | pass |

### The resume test
In this test only, the repeated and the resumed run trained on the saved answers of the uninterrupted run.

| Part | Limit | Result | |
|---|---|---|---|
| Same prompts, same learning rates | equal | equal | pass |
| Loaded state equals the checkpoint | equal | equal | pass |
| Same random state and scheduler at the end | equal | equal | pass |
| Trained on the saved answers in every step | all steps | all steps | pass |
| **The engine's own answers after the resume: log-probability gap in every step** | at most 0.05 | 0.0087 to 0.0112 | pass |
| Same answers in the first step after the resume | at least 95% (two equal runs 100%, minus 5 points) | 100%; follows from the saved answers | pass |
| Same loss in that step | at most 0.000001 apart | no difference | pass |
| **Weights at the end, resumed against uninterrupted** | at most 22.4% of the distance trained (3 times the drift of equal runs) | **4.8%** | pass |
| Closer to the uninterrupted run than the checkpoint is | at most 50% | 4.8% | pass |
| **Drift between two equal runs** | at most 50% | **7.5%** | pass |

So the trainer, the optimizer and the checkpoint resume correctly. The resumed run is no further away than two equal runs are. Two equal SFT runs in M6 were 6.1% apart.

**What the 0.05 cannot show:** the resumed run's engine is 0.0104 from the present weights in the last step, but only 0.0191 from Model A's. Both are under the limit, so an engine that still had Model A's weights would also have passed. For information, without a limit: by the direct comparison the engine has gone 87% of the way from Model A to the present weights, where 100% is expected and 0% would mean the old ones. This speaks for the right weights after the resume. The check "engine follows the training" shows it clearly (100% of the way), but not after a resume.

### Two equal runs without saved answers, for information
From the runs that exist already; nothing was run for this.

| | First run of the checks | Second run of the checks |
|---|---|---|
| Same answers word for word in step 1, before any update, any two parts | 21 to 27 of 48 | 21 to 24 of 48 |
| Same IDs in step 1 | 37 to 41 of 48 | 34 to 41 of 48 |
| Weights of two equal runs after 10 steps | **92%** of the distance trained apart | not measured, both used saved answers |
| Weights of the resumed run at the end | 69% | not measured, for the same reason |

In the second run the engine's own answers equalled the saved ones in 42 to 58% of the cases per step, also after the resume. **So real runs cannot be repeated exactly, and arms with the same seed share prompts and order, but only part of the sampling** (`reports/M7_plan.md`, section 9).

## Timing, memory, hours
| | First run | Second run |
|---|---|---|
| Step time, arm C, steps 6 to 45 | 17.0 s | **16.8 s** |
| Answer length, average | 166 tokens | 165 tokens |
| A run of 500 steps | 2.36 h | **2.33 h** |
| Step time of C1, 3 steps only | 57, 61 and 60 s | 55, 60 and 57 s, so about 16.0 h for its 1,000 steps |
| Peak GPU memory, desktop included | 12,860 MiB | **12,733 MiB** |

**Seeds by the rule (10 if a run takes 5 h or less): 10.** The number is not written down yet. That is the next step (`m7_grpo.py seeds`), and it was not part of this approval.

| GPU hours for M7, without B'' | 10 seeds | 5 seeds |
|---|---|---|
| B', C, R | 69.9 | 35.0 |
| C2 | 2.3 | 2.3 |
| C1 | 16.0 | 16.0 |
| Evaluations, a figure of the plan and not measured | about 10 | about 5 |
| **Total** | **about 98** | **about 58** |

The plan expected 114 to 197 h for ten seeds. C1 is the least certain part: three steps, and its answers can get shorter or longer.

## Open
- **The owner's go for seed 42.** Nothing starts without it.
- **The sixth version of the code has not been rechecked by the reviewer.** A change to the hashed code after such a recheck would need these GPU checks again.

## The first run (failed)
Code of `b6ded4b` (code hash `12bbadee6996`, conditions `6ef3f6010ca3`), 19:02 to 19:39. Only the resume test failed.

| Check | Limit | Result | |
|---|---|---|---|
| beta 0, part 1: no beta, reference model or reference copy in any arm | none | none | pass |
| beta 0, part 2: wrong reference values | change nothing at beta 0, change the loss at 0.02 | as required | pass |
| beta 0, part 3: KL value or reference pass in a logged step | none | none | pass |
| **Exact resume** | see below | see below | **FAIL** |
| Engine uses Model A: valid format in step 1 | at least 90% | 100% in both runs that count | pass |
| Log-probability gap, engine against trainer, in every step | at most 0.05 | largest 0.0127 | pass |
| Engine follows the training, after 10 steps at 2e-4 | at most 0.05 from the present adapter, and clearly closer to it than to the starting one | 0.0107 from the present one, 0.2132 from the starting one | pass |
| Loss against the loss worked out by hand | within 2% of its size | largest gap 0.13% | pass |
| Every part reached its last step with finite weights | all | all | pass |
| Missing gold IDs | none | none | pass |

**The resume test, without saved answers:**

| Part | Limit | Result | |
|---|---|---|---|
| Same prompts, same learning rates | equal | equal | pass |
| Loaded state equals the checkpoint | equal | equal | pass |
| Same random state and scheduler at the end | equal | equal | pass |
| Same answers in the first step after the resume | at least 45% (two equal runs 50%, minus 5 points) | 42% (20 of 48) | FAIL |
| Same loss in that step | applies only if all answers are the same | does not apply | pass |
| Weights at the end, resumed against uninterrupted | at most 50% of the distance trained | 69% | FAIL |
| Closer to the uninterrupted run than the checkpoint is | at most 50% | 69% | FAIL |
| **Drift between two equal runs** | at most 50% | **92%** | **FAIL, stop and ask** |

**Why equal runs drift.** **The engine does not repeat its answers.** Four parts of the checks began with the same weights, prompts and request seeds. In step 1, before any update, any two of them share only 21 to 27 of 48 answers word for word, and 37 to 41 of 48 IDs. The texts part after 70 tokens (median). Other answers give other rewards and so other gradients.

- **It is not the resume.** The drift is there between two fresh runs, and in step 1.
- **The two equal runs still went partly the same way:** the cosine between their changes is 0.58, and they moved equally far. For the resumed run it is 0.76.
- **There is no sign of a wrong resume, but also no proof of a right one.** Everything loaded is equal, and 20 of 48 equal answers is close to the 21 to 27 of equal runs.
- **Probable cause, not tested:** rounding in the engine depends on which requests it computes together.
- **Why the limit did not foresee this:** it came from SFT runs in M6, where equal runs were 6% apart. SFT trains on fixed answers. Running the same checks again would most likely fail again.
