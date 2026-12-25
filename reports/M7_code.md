# M7 code: what is tested, and what still needs the GPU

Date: 2026-12-25, third version, after the review of `56a72f9`. **The code for all of M7 is written and tested on the CPU: the GRPO runs, the check after seed 42, the go or no-go on Dev-Accept, and one script that runs everything in order. The GPU was not used, nothing was trained, and no arm has run on a real prompt.** The code follows the approved plan ([M7_plan.md](M7_plan.md), D91).

**It cannot start yet.** The owner has settled Model A (v2.4, seed 42) and the training temperature (0.6 in all arms), D99. The pruning rollouts are done and pass the checks (D102). There are no frozen prompts yet, so every script refuses.

**Limitation (owner, D99):** 14.75% of the outputs of Model A state a false relation. These concern parent and child IDs, and arm C rewards parent and child IDs. False relations will therefore be reported per arm.

New since the first version (`fe342d9`):
- the go or no-go check, `scripts/m7_accept.py`, with its rule, [m7_accept_rule.md](../docs/m7_accept_rule.md);
- the script for all runs, `scripts/m7_all.py`;
- the sampling of the training is one shared setting, `GRPO_SAMPLING` in `scripts/open_pools.py`. The pruning rollouts and all arms read it from there;
- the owner confirmed what "moved" means. It is in the plan, section 4, step 3.

Changed after the second version (`56a72f9`):
- C1 is left out of the 95% rule (D97), in `4ef85da`.
- **The six findings of the review are fixed.** Section 2 says what was wrong and what happens now. The GPU was not used, and I wrote no approval row.

## 1. What has to happen, in order
Each text in quotes needs a committed row of its own in `DECISIONS.md`, in exactly this form, with its own number and nothing added:

`| Dnn | APPROVED: go for the M7 GRPO runs | Owner |`

A later line with `WITHDRAWN: go for the M7 GRPO runs` takes it back. The M7 scripts check this and refuse otherwise; the refusal shows the row that is needed. `run_eval.py` (step 2) has no such check.

| | Step | Needs | Command |
|---|---|---|---|
| 1 | Settled in D99. `GRPO_SAMPLING` is at temperature 0.6 (D100). Done | "Model A is v24_42": D101. D99 itself has reasons in it, so the scripts do not count it | |
| 2 | Pruning rollouts, GPU | step 1 | `nohup setsid bash scripts/m7_prune.sh >> logs/m7_prune.log 2>&1 &` (new samples, seed 1000, D100; started again, it goes on where it stopped) |
| 3 | Checks of section 3 of the plan, CPU. Picks the version of R and says whether B'' runs | step 2 | `scripts/m7_pool.py outputs/m7/prune --model-a <decision of step 1>` |
| 4 | Freeze the pruned prompts and R's file, then commit the manifest | "freeze the pruned GRPO pool" | the same with `--freeze <decision>` |
| 5 | **Everything else, with two planned stops** | "go for the M7 smoke test and timing run" and "go for the M7 GRPO runs" | `nohup setsid .venv/bin/python -u scripts/m7_all.py --smoke <decision> --train <decision> >> logs/m7_all.log 2>&1 &` |

**Step 5 in detail:**
1. The GPU checks and the timing run, about 1 GPU hour, then the number of seeds. **Stop:** `data/manifests/m7_seeds.json` has to be committed. The script prints the GPU hours that the runs will take.
2. Seed 42 of B', C and R, then the moved check. **Stop, in any case.** Started again, it goes on only if an arm has moved.
3. Seed 42 of B'' if it runs, the other seeds one after another, C1 and C2, then the go or no-go.

The go for the runs can wait until the timing run has shown how long they take. Without it the script stops at the first run.

`scripts/m7_all.py --status` shows what is done, what is running or comes next, and the GPU hours left. It starts nothing.

## 2. The six findings of the review
Every finding has tests that fail on the old code (`4ef85da`) and pass now. The owner asked for the tests first; I wrote the fixes first and then ran the new tests on a copy of the old code.

| | What was wrong | What happens now |
|---|---|---|
| 1 | Runs could be made under unequal conditions. The code hash left out four scripts, and only that hash was compared between runs. | The hash also covers `m7_grpo.py`, `open_pools.py`, `run_eval.py` and `m4_counts.py`. Code, packages, settings, sampling, prompts (IDs and texts), R's credit file and Model A are compared with what every earlier run saved. Any difference stops M7 and asks. |
| 2 | Any owner row that contained the words counted as an approval, also "not approved" or "Owner to decide". | Only the fixed row of section 1 counts. Negations, quotations, longer texts, examples in code blocks, rows not by the owner alone, a decision number that is used twice, and withdrawn approvals are refused. |
| 3 | The resume test always allowed a gap of 10% and had no upper limit. If two equal runs drifted 34% apart, a run that had not trained at all after the resume passed. | The limit is 3 times the drift of two equal runs, and never more than 50%. The step-10 weights are at 100% by definition, so the resumed run also has to be at most half as far from the uninterrupted run as they are. If two equal runs drift more than 50%, the test stops and asks. |
| 4 | An engine that kept the old weights could pass, because a few training steps change the log-probabilities less than the limit. The loss worked out by hand was logged and never judged. | A new part of the GPU checks compares the engine directly with the present and with the starting adapter (section 5). The loss by hand is printed in every step and judged. A run stops and asks if the log-probability gap passes 0.05 in any step, before that step is saved. |
| 5 | An arm whose weights were no longer finite counted as "moved". | Stop and ask, in every script. It never counts as moved. [m7_moved_rule.md](../docs/m7_moved_rule.md), item 7, is amended. |
| 6 | A step started by hand skipped checks that `m7_all.py` made. | There is one list of steps, and one set of checks, in `m7_grpo.py`. Every script uses them: order, uncommitted code (now with `open_pools.py`, `run_eval.py` and `m4_counts.py`), equal conditions, and only the ten seeds of the plan or the first five. |

## 3. How the script for all runs behaves
- **It goes on where things stand.** What is done is read from the files of the steps. After a stop, a crash or a restart of the computer, start the same command again.
- **Crashes.** A crashed run is resumed at once from its last checkpoint, as long as it gets on. After two crashes at the same point the script stops.
- **Approvals.** Every step checks its own approval and its place in the order. The script only hands the decision on and has no way around the check.
- **It waits** while the GPU is in use, or while code of M7 is changed but not committed.
- **It stops and asks** (exit code 3, and it does not try again) if the conditions differ from those of an earlier run, if weights are not finite, if engine and trainer are too far apart, if two equal runs drift more than 50%, or if no arm has moved.

**What this means for other work during M7:** a change under `src/`, or in the M7 scripts, `run_eval.py`, `open_pools.py` or `m4_counts.py`, that is left uncommitted holds up the next step. Once it is committed it stops M7 until the owner decides, if it is part of the code hash. That now includes `run_eval.py`, `open_pools.py` and `m4_counts.py`.

## 4. Tested on the CPU
**The full test suite passes: 566 tests in one run, 117 of them for M7.** The M7 tests use a tiny random model, made-up prompts and stand-ins for the vLLM engine and the GPU meter.

| Requirement | What the tests show |
|---|---|
| The arm is the only difference between B', C, R and B'' | The four arms of a seed have the same settings hash and the same trainer arguments. |
| Both versions of R | The credits read from the file equal those of the approved script, for both versions and three seeds. R never sees the gold ID of a wrong answer. |
| beta 0 | Part 1 holds for all six arms. Part 2: wrong reference values change nothing at beta 0 and clearly change loss and gradient at 0.02. Part 3: a run stops if a KL value or a reference pass appears. |
| The loss is Dr. GRPO | Unsloth's loss matches the formula worked out by hand to within 0.001%, its gradient to within 1% (rounding of 16-bit numbers), at temperature 0.6 and at 1.0. |
| One shared sampling setting | The engine gets exactly the shared values, at 0.6 and at 1.0. Rollouts made with other values are refused, and so is a change after the freeze. |
| Exact resume | A run that crashes in step 5 and continues from step 4 ends with the same weights, log and answers as one that never stopped, bit for bit. A damaged checkpoint stops the run. |
| Prompts and their order | They come only from `scripts/open_pools.py`. The order depends on the seed and never on the arm. Changed or uncommitted prompt files, or prompts that read differently than at the freeze, are refused. |
| Refusals | No start without a committed approval in the fixed form, with uncommitted code, with a busy GPU, before the GPU checks have passed, or out of the planned order. The same for every step that is started by hand. A finished run cannot be started again. |
| Equal conditions | After a change of any single condition nothing starts, neither through `m7_all.py` nor by hand. |
| The engine has the present weights | A stand-in engine that keeps the first weights passes the old limit on the gap and fails the new check, with TRL's trainer and with Unsloth's. |
| Log of section 7 of the plan | Every field is present in every step. |
| "Moved" check | Prints only "moved" or "not moved" for each arm. No score is shown or logged. The scores do stand in the files under `outputs/m7`, so nobody should open those before the check. |
| Go or no-go on Dev-Accept | The rule at its limits, worked out by hand. C1 is reported and cannot cause a no-go. Dev-Accept stays closed until every planned run is finished. Every model answers once, also after a crash. No accuracy, difference or interval is shown. |
| Script for all runs | The order of the plan, both stops, resume, refusals, waiting. If it is killed, the running step finishes and no second script can start meanwhile. |

- **The whole milestone in small:** one test runs the real scripts through `m7_all.py` with two seeds, 10 runs, a crash on the way and both stops, up to the go.
- **Unsloth:** another test uses Unsloth's own version of the trainer, the one that trains on the GPU.
- **Can the tests fail?** I put 48 errors into a copy of the code, one at a time, for example a skipped approval check, a wrong limit or a missing resume. The tests caught all 48. For the six fixes I did the same with 42 more errors, and all 42 were caught.
- **The first full run had 12 failures, all in M7 tests.** The cause was the tests: other test files had left a counter and an environment variable behind in the same process. Earlier I had run the M7 files and the other files separately, so I had not seen it. The M7 tests now reset both. No M7 script was changed for this.
- **A stand-in was too simple.** The engine of the tests invented its log-probabilities. It now works them out from the weights that it was given. One expected value in the beta-0 test, the change of the loss at beta 0.02, went from above 0.1 to above 0.01 because of this (it is 0.03; the limit in the code itself is 0.0001).

## 5. Still needs the GPU
Step 5 runs these checks on the real model first and prints PASS or FAIL for each. No training run can start before all have passed.

| Check | Passes if |
|---|---|
| beta 0, all three parts | as in section 4, on the real model; part 3 covers every logged step |
| Exact resume (D16), 20 steps against 10 + stop + 10 | prompts, learning rates, loaded state and random state are equal; the first step after the resume gives the same answers (5 points of tolerance); at the end the weights differ by at most 3 times what two equal runs differ, and by at most 50% of the distance trained. If two equal runs differ by more than 50%: stop and ask |
| The engine really uses Model A | at least 90% valid format in step 1 |
| Engine and trainer agree in every step | log-probabilities at most 0.05 apart on average (M1: 0.013 to 0.021). The same limit stops a training run |
| **The engine follows the training** (new) | after 10 steps with their own, higher learning rate (2e-4), the engine's log-probabilities of all 48 answers are clearly closer to the present adapter than to the starting one (95% bootstrap interval of the difference above 0) and at most 0.05 from the present one |
| **The loss is the one worked out by hand** (new) | within 2% of its size in every logged step. Its size is the same sum without the signs of the advantages, because the loss itself can be close to 0 |
| Timing (D13) | no limit; gives the time per step for the seed rule |
| GPU memory | every part runs through; the peak is reported |

**Why the new check has its own learning rate:** at 1e-5 the old and the new weights give log-probabilities that differ less than rounding does, so no test could tell them apart. The part takes a few more GPU minutes.

The resume test cannot ask for identical weights: on this GPU two equal calls give slightly different gradients. In M6 two equal SFT runs ended 6.1% of the trained distance apart, resumed ones 6.0 to 6.9%, and one on other data 106%.

## 6. Found while testing
1. **A silent precision error is possible, and runs now check for it.** If Unsloth does not notice the bf16 setting, it computes the loss in float16. The logged loss looks the same, but the gradient of single answers was 6 to 57% off. With our settings it uses bf16. Every run checks this before its first update and stops otherwise. The SFT runs of M6 were not affected (D94).
2. **My first version of `m7_pool.py` would have refused the planned rollouts.** It expected answers for all 6,000 prompts, while the planned command leaves the 13 long ones out. It now takes both forms.
3. **The Dev-Select answers could be made without an approval,** although the script said that nothing starts without one. Fixed: they now need the go for the runs.
4. **Nothing noticed if the training code changed between two runs.** Now no run starts, and none is resumed, with other code than the runs before it. My first version of this check was too narrow (section 2, finding 1).
5. **A second trainer in the same process became very slow**, because TRL leaves settings for distributed training behind. They are now removed.

## 7. Readings
**Settled by the owner on 2026-12-25 (D97):**
- **C1 cannot cause a no-go.** Its valid format is reported. The 95% limit stays for every other final model, C2 included.
- **The script stops before seed 42 too,** because the number of seeds has to be committed first.
- **Changed code holds up or stops M7,** as section 3 says. While M7 runs, no other chat may edit `src/` or the M7 scripts.

**My choices about the fixes, accepted by the owner on 2026-12-25, with one change to come:**
- **How M7 goes on after weights that are not finite.** I added one more approval, "go on with M7 after weights that are not finite in C_42", with the name of the run. Without it, only a change of the code could answer the stop, and that change would itself stop M7. The arm then has no answers, counts as not moved, and counts as wrong on every item.
- **The plan now says the same** (section 4): such a run stops and asks the owner first. It is then reported and counted, and never repeated or dropped because of its result.
- **To be changed: after a stop because of the log-probability gap** the same command still goes on from the last checkpoint, and nothing blocks it. The owner wants this to need its own approval row as well (section 8).
- **2% for the loss** is my choice. The review asked for a judged loss and named no limit.

**Mine, about the go or no-go and the order:**
- **A run whose weights are no longer finite**, if the owner lets M7 go on, has 0% valid format, so it means no-go, except for C1.
- **The check only rules out large losses**, about 5 to 8 points. Smaller ones often pass. The rule has the table.
- **It shows no accuracy, difference or interval,** because the two differences from Model A side by side would give C minus B'.
- **"go for the M7 GRPO runs" also covers** the answers on Dev-Select and Dev-Accept.

**As before:**
- **Settings that the plan does not name** are those of the M1 test, the same in every arm: linear learning-rate schedule with 10% warm-up, weight decay 0.001, gradient clipping at 1.0, importance-sampling correction on.
- **Every answer has its own random seed**, made from training seed, step and position. So the arms of one seed also share their random numbers.
- **Entropy** is estimated from the sampled tokens.
- **Answer types** use the training parser during training and the evaluation parser on Dev-Select.
- **The timing run** uses arm C and a seed that is not used for training. Steps 6 to 45 count.
- **A run whose weights are no longer finite** ends there and is not repeated.
- **B''**, if it runs, has to finish seed 42 before the next seed starts, but the moved check covers only B', C and R.
- **After any change** of code, settings, packages or prompts, the GPU checks have to run again.

## 8. Open
- **The approvals of section 1.** Only the one for Model A stands in the fixed form (D101). It approves nothing else.
- **A stop for the log-probability gap must need its own approval row** before the run goes on (owner, 2026-12-25). Not built yet: it waits for the reviewer's recheck, and then everything is fixed together. It has to be in before the GPU checks, because it changes the hashed training code.
- **A separate script for the false relations per arm (D99)**, outside the hashed training code, needed before M10. No M7 script computes them yet. They are reported only after the last training run.

## 9. Files and SHA-256
Rules, written before any run:

| Rule | SHA-256 |
|---|---|
| `docs/m7_moved_rule.md` | `0b859169c731aa1e0d5285592ae4c17a1fe704b4bac637830b273e1015cc775b` |
| `docs/m7_accept_rule.md` | `fe80eb4f084b21fd23e2b7156358013f78186c424d69982a9e251527ae216d31` |

The first one was `35dc621cd3c9faebc38dd8af2d08ed585e8915d5a64b97212903d632962f3223` until the review; item 7 changed (finding 5). Before that it was `39447953…`; there only the last section changed, where the owner's confirmation replaces "my reading". The second one was `6b774b60e05d631035740a14d7ea02234a68c48770fc84a181712b1e8f9ed723` before D97. The message of commit `a15da68` has placeholders where two hashes should stand. They are `35dc621c…` and `6b774b60…`.

| File | What it does | SHA-256 |
|---|---|---|
| `src/ctirl/train/grpo.py` | settings, arms, prompt order, log, trainer, tests of beta 0, resume and engine | `766740afa7af8af75e487ad062dba8e6fb5f80296f31f91386e9ea86f76c1f6f` |
| `scripts/m7_pool.py` | checks on the rollouts, freeze, rewards of each arm | `b745967871fee761bf42300a8f3e17938f7dc0301d168966a392099f1bce28fb` |
| `scripts/m7_grpo.py` | order and checks before every step, GPU checks, seed rule, runs, Dev-Select | `d1998ba7cf809d61d436665d2d7ac1bd67c8ffe56dc030cefa685f46d562e309` |
| `scripts/m7_moved.py` | moved or not moved | `c5e48249b7caf0a119db344bc8e54d1408e9c90d240b24d33f0102d04801484e` |
| `scripts/m7_accept.py` | go or no-go on Dev-Accept | `9703e5e02f9214981b9e4127838e414948d13f49d7b408de0e4c01cd9284ec66` |
| `scripts/m7_all.py` | everything in order | `66d9ada601dc0b8dfa3445ee91cfa18aa6a66fed43d3bf0e25aeed0f5b25b764` |
| `scripts/m7_smoke.sh` | the GPU checks and the timing run | `2a1083b7a951d27190f9cbbdeeab73d6595eb54e06be2602fc4052e8a45d816e` |

Tests: `tests/test_m7_grpo.py`, `test_m7_pool.py`, `test_m7_moved.py`, `test_m7_runs.py`, `test_m7_accept.py`, `test_m7_all.py`, `test_m7_unsloth.py`, with the stand-ins in `tests/tiny_grpo.py`, `tests/tiny_plan.py` and `tests/tiny_world.py`. The scoring, the parsers and the credits of B', B'' and C are unchanged.
