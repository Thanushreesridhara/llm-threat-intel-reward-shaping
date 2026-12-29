# M7 code: what is tested, and what still needs the GPU

Date: 2026-12-29, sixth version, after the first GPU checks (D106). **The code for all of M7 is written and tested on the CPU: the GRPO runs, the check after seed 42, the go or no-go on Dev-Accept, and one script that runs everything in order. This report covers only the CPU tests.** The code follows the approved plan ([M7_plan.md](M7_plan.md), D91).

**The training cannot start yet.** Model A (v2.4, seed 42) and the training temperature (0.6 in all arms) are settled (D99), and the pool is frozen (D103): 4,308 prompts, R in the even version, no B''. The GPU checks failed at the resume test in a first run (D106) and **passed after the change of that test** (D109, [M7_gpu_checks.md](M7_gpu_checks.md)). What is missing is the go for the runs and the number of seeds.

**Changed conditions and stops that the owner has let pass: none so far.** Every report on M7 has to have this line and list each of them. `scripts/m7_all.py --status` prints them.

**Limitation (owner, D99):** 14.75% of the outputs of Model A state a false relation. These concern parent and child IDs, and arm C rewards parent and child IDs. False relations will therefore be reported per arm.

New since the first version (`fe342d9`):
- the go or no-go check, `scripts/m7_accept.py`, with its rule, [m7_accept_rule.md](../docs/m7_accept_rule.md);
- the script for all runs, `scripts/m7_all.py`;
- the sampling of the training is one shared setting, `GRPO_SAMPLING` in `scripts/open_pools.py`. The pruning rollouts and all arms read it from there;
- the owner confirmed what "moved" means. It is in the plan, section 4, step 3.

Changed after the second version (`56a72f9`):
- C1 is left out of the 95% rule (D97), in `4ef85da`.
- **The six findings of the review are fixed** (`5154a5f`).

**Changed after the third version, on 2026-12-29:**
- Fourth version, `74bc1ba`: the six points that the owner named after the reviewer's recheck.
- Fifth version, `b6ded4b`: gaps that the reviewer found in two of these fixes, and another clock.
- **Sixth version: the resume test trains on saved answers (D107), and more ways of writing a decision number count.** Section 2 has all of them.

## 1. What has to happen, in order
Each text in quotes needs a committed row of its own in `DECISIONS.md`, in exactly this form, with its own number and nothing added:

`| Dnn | APPROVED: go for the M7 GRPO runs | Owner |`

**A later row suspends it.** Any later row of the owner that names the approval by its number, or by exactly its words, is enough, whatever else it says. Only a row that is itself an approval in the fixed form is not. A new row with a new number approves it again. The M7 scripts check this and refuse otherwise; the refusal shows the row that is needed. `run_eval.py` (step 2) has no such check.

**To stop everything:** `| Dnn | STOP M7 | Owner |`. Nothing in M7 starts until a later row `| Dnn | RESUME M7 | Owner |` is committed. A step that is already running goes on to its end.

**After a stop, M7 goes on only with a row for exactly that case.** The scripts print the row with all names and hashes filled in:

| After | Words of the approval |
|---|---|
| a log-probability gap above 0.05 | `go on with M7 after the log-probability stop in C_42 at step 3` |
| a KL error | `go on with M7 after the KL stop in C_42 at step 3` |
| the same stop in the same run and step once more | the same words with `, time 2` |
| a stop in the GPU checks | the same words, with `GPU check straight` in place of `C_42` |
| weights that are not finite | `go on with M7 after weights that are not finite in C_42` |
| changed conditions | `go on with M7 with changed conditions <old hash> to <new hash>, because <reason>` |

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

`scripts/m7_all.py --status` shows every open question with the row that it needs, every stop and change that the owner has let pass, what is done, what is running or comes next, and the GPU hours left. It starts nothing.

## 2. What the reviews found, and what happens now
### The resume test after the first GPU checks (D107, 2026-12-29)
The tests came first: 24 test cases failed on the code of `b6ded4b`, one of them with an engine that, like the real one, does not repeat its answers.

**The problem (D106):** the engine gives other answers although weights, prompts and seeds are equal. So two equal runs drifted 92% apart, and the weights said nothing about the resume.

**What happens now, in the resume test only:**
- The uninterrupted run saves its answers with tokens and log-probabilities, in `replay.jsonl`.
- The repeated and the resumed run train on exactly these answers. What is left between two equal runs is the GPU's own rounding.
- **The engine still answers every prompt itself.** Nothing is trained on those answers. They are compared with the trainer in every step, and the limit is the usual 0.05. A larger gap stops the run like any other. So does a missing value.
- **All limits are unchanged.** Two conditions are new: every step has used the saved answers, and the engine's own answers stay within 0.05 of the trainer in every step after the resume.

**A real run cannot do this.** The trainer refuses saved answers unless the folder is `repeat` or `resumed` of the GPU checks, the seed is that of the GPU checks, and the file is that of `straight` beside it. There is no option on the command line. If the log of any other run ever had replayed answers, M7 would stop and ask.

**What the 0.05 cannot show:** at the learning rate of the runs, ten steps change the log-probabilities by less than this limit. The limit does find an engine without the adapter or with a very different one, but an engine that still had Model A's weights could pass. So the resumed run also reports how far its engine has moved from Model A to the resumed weights. This figure is for information and has no limit. The part "engine follows the training", with its higher learning rate, tests the same thing with a limit, but not after a resume.

**Decision numbers:** "D110's", "Decisions 109 and 110", "#110", "Approval 110", "decision no. 110" and similar forms now name an approval, also in lists and ranges.

### The second recheck, of `74bc1ba` (fixed on 2026-12-29)
The tests came first again: 53 test cases failed on the code of `74bc1ba`. The reviewer's text was given in the chat and is not in `M7_review.md`.

| | What was wrong | What happens now |
|---|---|---|
| 1 | The stops were read only from `stops.jsonl`. With that file deleted or emptied, a run finished without a row, and a stopped GPU check passed. With another step or run in the file, a row for the wrong one was enough. | The scripts also read the logs of all runs and GPU checks: `metrics.jsonl`, `metrics.redone.jsonl` and the kept `.broken` folders. A gap above the limit, a missing gap value or a KL error without a stop for the same run, kind and step blocks like a saved stop. **The row has to name what the log says.** `--status` says that the file has no stop for it. A log that cannot be read blocks too. |
| 2 | Withdrawals were found by a list of words. 68 of 73 wordings that the reviewer chose to find gaps left the approval standing, for example "Ignore D110". | The list is gone. See "Withdrawals" below. |
| 3 | Step times came from the normal clock, which jumps on this computer. The reviewer measured that `time.monotonic()` would be worse: about 7% too fast. | Step times and the training time use `CLOCK_MONOTONIC_RAW`, which agrees with a stopwatch. The normal time stays in the log for reading. |

**What the comparison cannot see:** if both the file of stops and the row in the log are deleted, nothing is left to compare.

### The recheck of `5154a5f` (fixed on 2026-12-29)
This time the tests came first. For each point at least one test failed on the code of `333a087` because of what the code did. One further test of point 1 failed there only because it uses a new argument.

| | What was wrong | What happens now |
|---|---|---|
| 1 | After a stop because of the log-probability gap, the same command simply went on. The row of the log with the gap was moved aside. A GPU check that had stopped was repeated, and its result did not say so. | Every stop is saved in `outputs/m7/stops.jsonl`, with the complete row of the log, before anything else is written. As long as it has no approval row for its run and step, **nothing starts**: no GPU check, no run, no Dev-Select, no check of the results, neither through `m7_all.py` nor by hand. Stops in GPU checks for an earlier version of the code count too. |
| 2 | A KL value or a reference pass counted as a crash, and `m7_all.py` tried again by itself. | It is saved and blocks like a stop for the gap. A failed beta-0 part of the GPU checks means stop and ask too. |
| 3 | Only the line `WITHDRAWN: <exact words>` took an approval back. "D110 is withdrawn, no runs" was ignored. | See "Withdrawals" below. |
| 4 | Without a lower limit the resume test gave false alarms: two equal runs 1% apart and a resumed run 4% away failed. | The limit is the larger of 10% and 3 times the drift of two equal runs, and never more than 50%. The step-10 weights are at 100% by definition, so the resumed run still has to be at most half as far away as they are. |
| 5 | After a change of the conditions there was no way to go on, not even with the owner's word. | The stop stays. One row lets M7 go on, with the old hash, the new hash and the reason. See "Changed conditions" below. |
| 6 | `m7_pool.py` also took rollouts with the old seed 42. | It takes only 1000, the seed that D100 fixed. The seed goes into the manifest as well. |

**Withdrawals** (as of the second recheck). An approval is suspended by any later row of the owner that names it, by number (in any of the forms above, also in lists and ranges) or by exactly its words. What the row says about it does not matter. An approval in the fixed form is the only exception.

- **What counts as a row of the owner:** "Owner" in the last cell, or "(owner" in the text, the two ways in which the log marks them. A line outside the table counts too.
- **A row of Claude suspends nothing,** also if it reports that the owner withdrew something. Before, such a row counted. D102 shows why it cannot: it reports on the rollouts, names D101 and mentions the owner.
- **For everyone who writes rows:** a row of the owner that only mentions an approval suspends it too. So leave the numbers of standing approvals out of such rows.
- **An approval "of a withdrawal" does not suspend anything,** because it has the fixed form. Write the withdrawal as a plain row.

It also counts if it is saved in `DECISIONS.md` but not committed yet, and if the approval's own row was changed or its number is used twice. If the approval of the freeze or of Model A is suspended while M7 runs, M7 stops as well. A step that is already running is not interrupted. D101 and D103 stand.

**STOP M7** is read generously: a cell of any row that begins with these words, in capitals or not, or a row of the owner that has them anywhere, also if it is not committed yet. **RESUME M7** counts only in the exact form, committed, with a number of its own. It does not bring back an approval that was suspended by its number.

**Changed conditions.** The hash covers the training code, the packages, the settings, the prompts, R's credit file, Model A and the sampling. After an approved change:
- **The GPU checks run again** under the new conditions. Finished runs stay as they are.
- **An unfinished run goes on from its last checkpoint.** Its `config.json` keeps the old conditions and the step up to which they held. If its prompts, inputs or number of steps changed, it cannot go on, and the script asks.
- **A second change needs a row from every old hash** to the newest one. A chain of rows is not enough.
- **The reason has to be plain words.** A placeholder, a question or a condition ("if", "until", "not yet") is no approval.
- **Every report lists it:** the result of the GPU checks, the moved check, the go or no-go, `--status` and the last lines of `m7_all.py`. Their files have it under `allowed_by_the_owner`, with old hash, new hash, what differs, reason, decision and runs. The rules of the moved check and of the go or no-go say so now (section 9).

### The first review, of `56a72f9` (fixed on 2026-12-25)
Every finding has tests that fail on the old code (`4ef85da`) and pass now. The owner asked for the tests first; I wrote the fixes first and then ran the new tests on a copy of the old code.

| | What was wrong | What happens now |
|---|---|---|
| 1 | Runs could be made under unequal conditions. The code hash left out four scripts, and only that hash was compared between runs. | The hash also covers `m7_grpo.py`, `open_pools.py`, `run_eval.py` and `m4_counts.py`. Code, packages, settings, sampling, prompts (IDs and texts), R's credit file and Model A are compared with what every earlier run saved. Any difference stops M7 and asks. |
| 2 | Any owner row that contained the words counted as an approval, also "not approved" or "Owner to decide". | Only the fixed row of section 1 counts. Negations, quotations, longer texts, examples in code blocks, rows not by the owner alone, a decision number that is used twice, and withdrawn approvals are refused. (Withdrawals: corrected on 2026-12-29.) |
| 3 | The resume test always allowed a gap of 10% and had no upper limit. If two equal runs drifted 34% apart, a run that had not trained at all after the resume passed. | The limit was set to 3 times the drift of two equal runs, and never more than 50%. (Corrected on 2026-12-29: at least 10%.) The step-10 weights are at 100% by definition, so the resumed run also has to be at most half as far from the uninterrupted run as they are. If two equal runs drift more than 50%, the test stops and asks. |
| 4 | An engine that kept the old weights could pass, because a few training steps change the log-probabilities less than the limit. The loss worked out by hand was logged and never judged. | A new part of the GPU checks compares the engine directly with the present and with the starting adapter (section 5). The loss by hand is printed in every step and judged. A run stops and asks if the log-probability gap passes 0.05 in any step, before that step is saved. |
| 5 | An arm whose weights were no longer finite counted as "moved". | Stop and ask, in every script. It never counts as moved. [m7_moved_rule.md](../docs/m7_moved_rule.md), item 7, is amended. |
| 6 | A step started by hand skipped checks that `m7_all.py` made. | There is one list of steps, and one set of checks, in `m7_grpo.py`. Every script uses them: order, uncommitted code (now with `open_pools.py`, `run_eval.py` and `m4_counts.py`), equal conditions, and only the ten seeds of the plan or the first five. |

## 3. How the script for all runs behaves
- **It goes on where things stand.** What is done is read from the files of the steps. After a stop, a crash or a restart of the computer, start the same command again.
- **Crashes.** A crashed run is resumed at once from its last checkpoint, as long as it gets on. After two crashes at the same point the script stops.
- **Approvals.** Every step checks its own approval and its place in the order. The script only hands the decision on and has no way around the check.
- **It waits** while the GPU is in use, or while code of M7 is changed but not committed.
- **It stops and asks** (exit code 3, and it does not try again) if the conditions differ from those of an earlier run, if weights are not finite, if engine and trainer are too far apart, if a KL error appears, if an approval was suspended, if STOP M7 stands, if two equal runs drift more than 50%, or if no arm has moved. **Started again, it stops at once until the owner's row is there.** If several questions are open, it names them all. Two cases have no such row, as before: if no arm has moved, or if two equal runs drift too far, the owner has to decide what happens to the plan.

**What this means for other work during M7:** a change under `src/`, or in the M7 scripts, `run_eval.py`, `open_pools.py` or `m4_counts.py`, that is left uncommitted holds up the next step. Once it is committed it stops M7 until the owner's row for changed conditions is there, if it is part of the code hash. That now includes `run_eval.py`, `open_pools.py` and `m4_counts.py`.

## 4. Tested on the CPU
**The full test suite passes: 685 tests, run in two halves at the same time, 248 of them in the M7 files.** The M7 tests use a tiny random model, made-up prompts and stand-ins for the vLLM engine and the GPU meter.

| Requirement | What the tests show |
|---|---|
| The arm is the only difference between B', C, R and B'' | The four arms of a seed have the same settings hash and the same trainer arguments. |
| Both versions of R | The credits read from the file equal those of the approved script, for both versions and three seeds. R never sees the gold ID of a wrong answer. |
| beta 0 | Part 1 holds for all six arms. Part 2: wrong reference values change nothing at beta 0 and clearly change loss and gradient at 0.02. Part 3: a run stops if a KL value or a reference pass appears. |
| The loss is Dr. GRPO | Unsloth's loss matches the formula worked out by hand to within 0.001%, its gradient to within 1% (rounding of 16-bit numbers), at temperature 0.6 and at 1.0. |
| One shared sampling setting | The engine gets exactly the shared values, at 0.6 and at 1.0. Rollouts made with other values are refused, and so is a change after the freeze. |
| Exact resume | A run that crashes in step 5 and continues from step 4 ends with the same weights, log and answers as one that never stopped, bit for bit. A damaged checkpoint stops the run. With an engine that does not repeat itself, the resume test passes through the saved answers. |
| Saved answers | Refused for a real run, a training seed, another part of the GPU checks, a file from elsewhere and a folder behind a link, both by the script and by the trainer. Missing answers or other prompts stop the test. An engine that is 0.06 off after the resume is found. |
| Prompts and their order | They come only from `scripts/open_pools.py`. The order depends on the seed and never on the arm. Changed or uncommitted prompt files, or prompts that read differently than at the freeze, are refused. |
| Refusals | No start without a committed approval in the fixed form, with uncommitted code, with a busy GPU, before the GPU checks have passed, or out of the planned order. The same for every step that is started by hand. A finished run cannot be started again. |
| Equal conditions | After a change of any single condition nothing starts, neither through `m7_all.py` nor by hand. Ten rows with a wrong or missing hash, or without a proper reason, do not help; the right one does. A run that crashed in step 3 goes on under approved new conditions and keeps the old ones on record. |
| Stops | A stop in a GPU check and one in a run block every command. Rows for another step or another run do not help. A second stop at the same step needs a second row. The rows with the gap are kept. |
| Withdrawals | 53 rows of the owner that name an approval suspend it, 10 other rows do not. 8 ways of writing STOP M7 stop everything, and 9 rows that only resemble RESUME M7 do not lift it. |
| Stops against the logs | For both kinds, runs, GPU checks and kept folders: without the file, with an empty one, and with another step, run or kind in it, M7 asks for the row that the log calls for. |
| Resume limit | 15 pairs of drift and gap around the limits. |
| The engine has the present weights | A stand-in engine that keeps the first weights passes the old limit on the gap and fails the new check, with TRL's trainer and with Unsloth's. |
| Log of section 7 of the plan | Every field is present in every step. |
| "Moved" check | Prints only "moved" or "not moved" for each arm. No score is shown or logged. The scores do stand in the files under `outputs/m7`, so nobody should open those before the check. |
| Go or no-go on Dev-Accept | The rule at its limits, worked out by hand. C1 is reported and cannot cause a no-go. Dev-Accept stays closed until every planned run is finished. Every model answers once, also after a crash. No accuracy, difference or interval is shown. |
| Script for all runs | The order of the plan, both stops, resume, refusals, waiting. If it is killed, the running step finishes and no second script can start meanwhile. |

- **The whole milestone in small:** one test runs the real scripts through `m7_all.py` with two seeds, 10 runs, a crash on the way and both stops, up to the go.
- **Unsloth:** another test uses Unsloth's own version of the trainer, the one that trains on the GPU.
- **Can the tests fail?** I put 48 errors into a copy of the code, one at a time, for example a skipped approval check, a wrong limit or a missing resume. The tests caught all 48. For the six fixes I did the same with 42 more errors, and all 42 were caught.
- **For the changes of 2026-12-29 I put in 44 more errors, and all 44 were caught.** One was first caught by a test that should not have noticed it. That showed a mistake in my first version of the withdrawal rule: a row like "NOT APPROVED: go on with M7 after …" also cancelled the go for the GPU checks. Such a refusal is now clear about what it means, and a later row can no longer change how an earlier one is read.
- **The computer's clock broke one full run.** It jumps back by about 1.5 seconds every 31 seconds (WSL). The library deletes old checkpoints by the time of their files, so in a test run that lasts one second it deleted the newest one. The tests now go by the step number; they also pass with a clock that always runs backwards. **I did not change the training code for this:** in a real run there are about 7 minutes between two checkpoints. If it ever happened, the run would crash and go on from the checkpoint before.
- **One test of another chat had to change:** `tests/test_open_pool_eval.py` made its rollouts with seed 42 and expected `m7_pool.py` to take them. It now uses the seed of D100, one line.
- **On 2026-12-25 the first full run had 12 failures, all in M7 tests.** The cause was the tests: other test files had left a counter and an environment variable behind in the same process. Earlier I had run the M7 files and the other files separately, so I had not seen it. The M7 tests now reset both. No M7 script was changed for this.
- **A stand-in was too simple.** The engine of the tests invented its log-probabilities. It now works them out from the weights that it was given. One expected value in the beta-0 test, the change of the loss at beta 0.02, went from above 0.1 to above 0.01 because of this (it is 0.03; the limit in the code itself is 0.0001).

- **For the three fixes of the second recheck I put in 19 errors, and 18 were caught.** The 19th removed a check for STOP M7 that a second check repeats, so nothing changed.
- **For the replay and the number formats I put in 20 errors, and 19 were caught.** The 20th concerned the figure for information after the resume. It has a test now.

## 5. Still needs the GPU
Step 5 runs these checks on the real model first and prints PASS or FAIL for each. No training run can start before all have passed.

| Check | Passes if |
|---|---|
| beta 0, all three parts | as in section 4, on the real model; part 3 covers every logged step. If one fails: stop and ask |
| Exact resume (D16), 20 steps against 10 + stop + 10 | prompts, learning rates, loaded state and random state are equal; the first step after the resume gives the same answers (5 points of tolerance); the repeated and the resumed run train on the saved answers in every step; the engine's own answers after the resume are at most 0.05 from the trainer; at the end the weights differ by at most 3 times what two equal runs differ or 10% of the distance trained, whichever is more, and never by more than 50%. If two equal runs differ by more than 50%: stop and ask |
| The engine really uses Model A | at least 90% valid format in step 1 |
| Engine and trainer agree in every step | log-probabilities at most 0.05 apart on average (M1: 0.013 to 0.021). The same limit stops a training run or a GPU check, and nothing starts before the owner's row |
| **The engine follows the training** (new) | after 10 steps with their own, higher learning rate (2e-4), the engine's log-probabilities of all 48 answers are clearly closer to the present adapter than to the starting one (95% bootstrap interval of the difference above 0) and at most 0.05 from the present one |
| **The loss is the one worked out by hand** (new) | within 2% of its size in every logged step. Its size is the same sum without the signs of the advantages, because the loss itself can be close to 0 |
| Timing (D13) | no limit; gives the time per step for the seed rule |
| GPU memory | every part runs through; the peak is reported |

**Why the new check has its own learning rate:** at 1e-5 the old and the new weights give log-probabilities that differ less than rounding does, so no test could tell them apart. The part takes a few more GPU minutes.

The resume test cannot ask for identical weights, even with saved answers: on this GPU two equal calls give slightly different gradients. In M6 two equal SFT runs ended 6.1% of the trained distance apart, resumed ones 6.0 to 6.9%, and one on other data 106%.

## 6. Found while testing
1. **A silent precision error is possible, and runs now check for it.** If Unsloth does not notice the bf16 setting, it computes the loss in float16. The logged loss looks the same, but the gradient of single answers was 6 to 57% off. With our settings it uses bf16. Every run checks this before its first update and stops otherwise. The SFT runs of M6 were not affected (D94).
2. **My first version of `m7_pool.py` would have refused the planned rollouts.** It expected answers for all 6,000 prompts, while the planned command leaves the 13 long ones out. It now takes both forms.
3. **The Dev-Select answers could be made without an approval,** although the script said that nothing starts without one. Fixed: they now need the go for the runs.
4. **Nothing noticed if the training code changed between two runs.** Now no run starts, and none is resumed, with other code than the runs before it, unless the owner approves the change. My first version of this check was too narrow (section 2, finding 1).
5. **A second trainer in the same process became very slow**, because TRL leaves settings for distributed training behind. They are now removed.
6. **Two GPU checks that broke off within the same second got the same name for their kept folder, and the script crashed.** Nothing was lost. The fault is older than the sixth version. It showed as one failure in two full test runs of the same code. Now the next free number is used, with a test at a fixed clock that failed first.

## 7. Readings
**Settled by the owner on 2026-12-25 (D97):**
- **C1 cannot cause a no-go.** Its valid format is reported. The 95% limit stays for every other final model, C2 included.
- **The script stops before seed 42 too,** because the number of seeds has to be committed first.
- **Changed code holds up or stops M7,** as section 3 says. While M7 runs, no other chat may edit `src/` or the M7 scripts.

**My choices about the fixes of the second recheck, for the owner to confirm:**
- **An approval is also suspended by exactly its words,** not only by its number.
- **A fault that only the log shows can be approved** with the usual row for that run and step. Otherwise nobody could go on after the file is lost.

**My choices about the first fixes of 2026-12-29, for the owner to confirm:**
- **An approval after a stop does not raise the limit.** The run goes on from its last checkpoint and does the step again. If the gap is above 0.05 again, it stops again and needs a new row. If the cause does not go away, only changed code or a changed limit helps, and that is a change of the conditions. **To look at before approving:** the checkpoint can contain earlier steps with a gap just under the limit. Their values are in `metrics.jsonl` of the run.
- **A KL error is saved and blocks in the same way.** The owner asked for "stop and ask"; without the saved stop, a restart would have gone on.
- **A step in the name of a KL stop can be 0:** the error was found before the first step.
- **An unfinished run may go on under approved new conditions,** with its first part made under the old ones. The reports name the run and the step.

**My choices about the first fixes, accepted by the owner on 2026-12-25:**
- **How M7 goes on after weights that are not finite.** I added one more approval, "go on with M7 after weights that are not finite in C_42", with the name of the run. The arm then has no answers, counts as not moved, and counts as wrong on every item.
- **The plan now says the same** (section 4): such a run stops and asks the owner first. It is then reported and counted, and never repeated or dropped because of its result.
- **2% for the loss** is my choice. The review asked for a judged loss and named no limit.

**Mine, about the go or no-go and the order:**
- **A run whose weights are no longer finite**, if the owner lets M7 go on, has 0% valid format, so it means no-go, except for C1.
- **The check only rules out large losses**, about 5 to 8 points. Smaller ones often pass. The rule has the table.
- **It shows no accuracy, difference or interval,** because the two differences from Model A side by side would give C minus B'.
- **"go for the M7 GRPO runs" also covers** the answers on Dev-Select and Dev-Accept.

**As before:**
- **Settings that the plan does not name** are those of the M1 test, the same in every arm: linear learning-rate schedule with 10% warm-up, weight decay 0.001, gradient clipping at 1.0, importance-sampling correction on.
- **Every answer has its own random seed**, made from training seed, step and position. So the arms of one seed also share their random numbers. (Corrected on 2026-12-29: the engine repeats only about half of the texts even with equal weights and seeds, so they share only part of the sampling.)
- **Entropy** is estimated from the sampled tokens.
- **Answer types** use the training parser during training and the evaluation parser on Dev-Select.
- **The timing run** uses arm C and a seed that is not used for training. Steps 6 to 45 count.
- **A run whose weights are no longer finite** ends there and is not repeated.
- **B''**, if it runs, has to finish seed 42 before the next seed starts, but the moved check covers only B', C and R.
- **After any change** of code, settings, packages or prompts, the GPU checks have to run again.

## 8. Open
- **The fixes of the fifth and the sixth version have not been rechecked by the reviewer in this repository.** The number formats of the sixth come from the reviewer.
- **Not noticed (reviewer):** committed changes to `src/ctirl/eval/stats.py`, `scripts/m7_accept.py` and the rule of the go or no-go, because they are outside the hash. They affect the evaluation, not the training. The owner did not ask for a change here.
- **The go for the GRPO runs.** The owner gives it separately.
- **The hash of `m7_pool.py` in the frozen manifest is that of `74bc1ba`,** the version that froze the pool. Later versions changed only how approvals are read, not which prompts are kept.
- **A separate script for the false relations per arm (D99)**, outside the hashed training code, needed before M10. No M7 script computes them yet. They are reported only after the last training run.

## 9. Files and SHA-256
Rules, written before any run:

| Rule | SHA-256 |
|---|---|
| `docs/m7_moved_rule.md` | `7838b8a12baf1286e0f7662ee2fafa21f4d1a2f004c04c58d7bc3bc633ffe58d` |
| `docs/m7_accept_rule.md` | `cb03b75c08121bf2f12320e6fa96b8eb89d768779156ee1bcd1f40a7c0d7aa02` |

Until 2026-12-29 they were `0b859169c731aa1e0d5285592ae4c17a1fe704b4bac637830b273e1015cc775b` and `fe80eb4f084b21fd23e2b7156358013f78186c424d69982a9e251527ae216d31`. Only item 6 of each changed: the result now lists what the owner has let pass.

Before that, the first one was `35dc621cd3c9faebc38dd8af2d08ed585e8915d5a64b97212903d632962f3223` until the review; item 7 changed (finding 5). Before that it was `39447953…`; there only the last section changed, where the owner's confirmation replaces "my reading". The second one was `6b774b60e05d631035740a14d7ea02234a68c48770fc84a181712b1e8f9ed723` before D97. The message of commit `a15da68` has placeholders where two hashes should stand. They are `35dc621c…` and `6b774b60…`.

| File | What it does | SHA-256 |
|---|---|---|
| `src/ctirl/train/grpo.py` | settings, arms, prompt order, log, trainer, tests of beta 0, resume and engine | `b060a7d2de3656a8f7b97a9eb91e70e945bb2365b53b2cc98ec7f55517934577` |
| `scripts/m7_pool.py` | checks on the rollouts, freeze, rewards of each arm | `74e9161fb1fdd65681993d0a2741c847d39f07c8723d446062c266b5b18da32b` |
| `scripts/m7_grpo.py` | order and checks before every step, GPU checks, seed rule, runs, Dev-Select | `ec4ea1a96791cc23695ca96fe6f3540f76b03f7db934cdb2f98fb1a119393bfb` |
| `scripts/m7_moved.py` | moved or not moved | `705925d38f5f9459450f710a339659dddb252d606d6c58817dca9d38eb1554a4` |
| `scripts/m7_accept.py` | go or no-go on Dev-Accept | `03ac337a66ea2db2ce444cd154f1536827fc7b32798cca7b51a38195f430020f` |
| `scripts/m7_all.py` | everything in order | `7930be5b1bf760789027d7c939fc212d703a5acc772ec39fd014edeb9338b77d` |
| `scripts/m7_smoke.sh` | the GPU checks and the timing run | `2a1083b7a951d27190f9cbbdeeab73d6595eb54e06be2602fc4052e8a45d816e` |

Tests: `tests/test_m7_grpo.py`, `test_m7_pool.py`, `test_m7_moved.py`, `test_m7_runs.py`, `test_m7_accept.py`, `test_m7_all.py`, `test_m7_unsloth.py`, with the stand-ins in `tests/tiny_grpo.py`, `tests/tiny_plan.py` and `tests/tiny_world.py`. The scoring, the parsers and the credits of B', B'' and C are unchanged.
