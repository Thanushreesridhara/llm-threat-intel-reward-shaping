# M7: GPU checks and timing run

Date: 2026-12-29. Approved in D105, run once on the code of `b6ded4b` (code hash `12bbadee6996`, conditions `6ef3f6010ca3`), 19:02 to 19:39, 37 minutes. No limit was changed and nothing was repeated.

**Result: FAILED, stop and ask. Only the resume test failed; every other check passed.** Two equal runs end 92% of the trained distance apart, and the limit is 50%. So the test cannot tell a wrong resume from normal drift. No GRPO run may start, and the number of seeds is not fixed.

**Changed conditions and stops that the owner has let pass: none.**

## Checks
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

### The resume test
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

## Why equal runs drift
**The engine does not repeat its answers.** Four parts of the checks began with the same weights, prompts and request seeds. In step 1, before any update, any two of them share only 21 to 27 of 48 answers word for word, and 37 to 41 of 48 IDs. The texts part after 70 tokens (median). Other answers give other rewards and so other gradients.

- **It is not the resume.** The drift is there between two fresh runs, and in step 1.
- **The two equal runs still went partly the same way:** the cosine between their changes is 0.58, and they moved equally far. For the resumed run it is 0.76.
- **There is no sign of a wrong resume, but also no proof of a right one.** Everything loaded is equal, and 20 of 48 equal answers is close to the 21 to 27 of equal runs.
- **Probable cause, not tested:** rounding in the engine depends on which requests it computes together.
- **Why the limit did not foresee this:** it came from SFT runs in M6, where equal runs were 6% apart. SFT trains on fixed answers. Running the same checks again would most likely fail again.

**What this means for the plan:**
- **A run cannot be repeated exactly,** not even with the same seed.
- **Arms with the same seed share prompts, but only part of their chance.** `reports/M7_code.md` says that they share their random numbers. That is true for the seeds, but about half of the texts differ anyway. The comparison stays fair.

## Timing, memory, hours
| | |
|---|---|
| Step time, arm C, steps 6 to 45 | 17.0 s |
| Answer length | 166 tokens on average |
| A run of 500 steps | **2.36 h** |
| Step time of C1, 3 steps only | 57, 61 and 60 s, so about 16.5 h for its 1,000 steps |
| Peak GPU memory, desktop included | 12,860 MiB |
| Seeds by the rule (10 if a run takes 5 h or less) | **10**, not fixed yet: the script fixes the number only after passed checks |

| GPU hours for M7, without B'' | 10 seeds | 5 seeds |
|---|---|---|
| B', C, R | 70.9 | 35.4 |
| C2 | 2.4 | 2.4 |
| C1 | 16.5 | 16.5 |
| Evaluations, a figure of the plan and not measured | about 10 | about 5 |
| **Total** | **about 100** | **about 60** |

The plan expected 114 to 197 h for ten seeds. C1 is the least certain part: three steps, and its answers can get shorter or longer.

## For the owner to decide
How the resume can be tested although the engine does not repeat itself:

1. **Recommended: replay the answers.** In the resume test only, the second run and the resumed run train on the saved answers of the uninterrupted run. The engine's chance is then gone, as in SFT, and all limits stay as they are. It tests the trainer, the optimizer and the checkpoint strictly. That the engine gets the right weights is covered by another check, which passed.
2. **Judge the resume without the weights:** loaded state, random state, prompts and learning rates, all of which passed. This drops a part of the gate.

Option 1 changes hashed code. So it needs new tests, a recheck, and all GPU checks again, about 40 minutes. Going on without a change is not possible: the gate failed.
