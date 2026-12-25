# M7 code: what is tested, and what still needs the GPU

Date: 2026-12-25, second version. **The code for all of M7 is written and tested on the CPU: the GRPO runs, the check after seed 42, the go or no-go on Dev-Accept, and one script that runs everything in order. The GPU was not used, nothing was trained, and no arm has run on a real prompt.** The code follows the approved plan ([M7_plan.md](M7_plan.md), D91).

**It cannot start yet.** Model A and the training temperature are open (D95). Until they are settled there are no rollouts and no frozen prompts, and every script refuses.

New since the first version (`fe342d9`):
- the go or no-go check, `scripts/m7_accept.py`, with its rule, [m7_accept_rule.md](../docs/m7_accept_rule.md);
- the script for all runs, `scripts/m7_all.py`;
- the sampling of the training is one shared setting, `GRPO_SAMPLING` in `scripts/open_pools.py`. The pruning rollouts and all arms read it from there;
- the owner confirmed what "moved" means. It is in the plan, section 4, step 3.

Changed after the second version (`56a72f9`): C1 is left out of the 95% rule (D97). In the code only `scripts/m7_accept.py` and its tests changed, and the rule was amended.

## 1. What has to happen, in order
The texts in quotes have to stand, word for word, in a committed owner row of `DECISIONS.md`. The M7 scripts check this and refuse otherwise. `run_eval.py` (step 2) has no such check.

| | Step | Needs | Command |
|---|---|---|---|
| 1 | Settle Model A and the training temperature. If it is not 1.0, change `GRPO_SAMPLING` | "Model A is quote_42" or "Model A is v24_42" | |
| 2 | Pruning rollouts, GPU | step 1 | `scripts/run_eval.py --system adapter --adapter outputs/m6/sft/<chosen>/adapter --tasks grpo-train --samples 8 --training-sampling --chunk 500 --prompt-tokens-max 1536 --out outputs/m7/prune` |
| 3 | Checks of section 3 of the plan, CPU. Picks the version of R and says whether B'' runs | step 2 | `scripts/m7_pool.py outputs/m7/prune --model-a <decision of step 1>` |
| 4 | Freeze the pruned prompts and R's file, then commit the manifest | "freeze the pruned GRPO pool" | the same with `--freeze <decision>` |
| 5 | **Everything else, with two planned stops** | "go for the M7 smoke test and timing run" and "go for the M7 GRPO runs" | `nohup setsid .venv/bin/python -u scripts/m7_all.py --smoke <decision> --train <decision> >> logs/m7_all.log 2>&1 &` |

**Step 5 in detail:**
1. The GPU checks and the timing run, about 1 GPU hour, then the number of seeds. **Stop:** `data/manifests/m7_seeds.json` has to be committed. The script prints the GPU hours that the runs will take.
2. Seed 42 of B', C and R, then the moved check. **Stop, in any case.** Started again, it goes on only if an arm has moved.
3. Seed 42 of B'' if it runs, the other seeds one after another, C1 and C2, then the go or no-go.

The go for the runs can wait until the timing run has shown how long they take. Without it the script stops at the first run.

`scripts/m7_all.py --status` shows what is done, what is running or comes next, and the GPU hours left. It starts nothing.

## 2. How the script for all runs behaves
- **It goes on where things stand.** What is done is read from the files of the steps. After a stop, a crash or a restart of the computer, start the same command again.
- **Crashes.** A crashed run is resumed at once from its last checkpoint, as long as it gets on. After two crashes at the same point the script stops.
- **Approvals.** Every step checks its own approval and its place in the order. The script only hands the decision on and has no way around the check.
- **It waits** while the GPU is in use, or while code of M7 is changed but not committed.
- **It stops and asks** if the training code has changed since the first run, because the arms could then not be compared.

**What this means for other work during M7:** a change under `src/`, or in the M7 scripts, `run_eval.py` or `open_pools.py`, that is left uncommitted holds up the next step. A committed change to the training code stops M7 until the owner decides.

## 3. Tested on the CPU
79 tests cover M7 and all pass, and so did the 440 other tests that the repository had at `56a72f9`. They use a tiny random model, made-up prompts and stand-ins for the vLLM engine and the GPU meter.

| Requirement | What the tests show |
|---|---|
| The arm is the only difference between B', C, R and B'' | The four arms of a seed have the same settings hash and the same trainer arguments. |
| Both versions of R | The credits read from the file equal those of the approved script, for both versions and three seeds. R never sees the gold ID of a wrong answer. |
| beta 0 | Part 1 holds for all six arms. Part 2: wrong reference values change nothing at beta 0 and clearly change loss and gradient at 0.02. Part 3: a run stops if a KL value or a reference pass appears. |
| The loss is Dr. GRPO | Unsloth's loss matches the formula worked out by hand to within 0.001%, its gradient to within 1% (rounding of 16-bit numbers), at temperature 0.6 and at 1.0. |
| One shared sampling setting | The engine gets exactly the shared values, at 0.6 and at 1.0. Rollouts made with other values are refused, and so is a change after the freeze. |
| Exact resume | A run that crashes in step 5 and continues from step 4 ends with the same weights, log and answers as one that never stopped, bit for bit. A damaged checkpoint stops the run. |
| Prompts and their order | They come only from `scripts/open_pools.py`. The order depends on the seed and never on the arm. Changed or uncommitted prompt files, or prompts that read differently than at the freeze, are refused. |
| Refusals | No start without a committed owner decision, with uncommitted code, with a busy GPU, before the GPU checks have passed, or out of the planned order. A finished run cannot be started again. |
| Log of section 7 of the plan | Every field is present in every step. |
| "Moved" check | Prints only "moved" or "not moved" for each arm. No score is shown or logged. The scores do stand in the files under `outputs/m7`, so nobody should open those before the check. |
| Go or no-go on Dev-Accept | The rule at its limits, worked out by hand. C1 is reported and cannot cause a no-go. Dev-Accept stays closed until every planned run is finished. Every model answers once, also after a crash. No accuracy, difference or interval is shown. |
| Script for all runs | The order of the plan, both stops, resume, refusals, waiting. If it is killed, the running step finishes and no second script can start meanwhile. |

- **The whole milestone in small:** one test runs the real scripts through `m7_all.py` with two seeds, 10 runs, a crash on the way and both stops, up to the go.
- **Unsloth:** another test uses Unsloth's own version of the trainer, the one that trains on the GPU.
- **Can the tests fail?** I put 48 errors into a copy of the code, one at a time, for example a skipped approval check, a wrong limit or a missing resume. The tests caught all 48.

## 4. Still needs the GPU
Step 5 runs these checks on the real model first and prints PASS or FAIL for each. No training run can start before all have passed.

| Check | Passes if |
|---|---|
| beta 0, all three parts | as in section 3, on the real model; part 3 covers every logged step |
| Exact resume (D16), 20 steps against 10 + stop + 10 | prompts, learning rates, loaded state and random state are equal; the first step after the resume gives the same answers (5 points of tolerance); at the end the weights differ by at most 10% of the distance trained, or by at most 3 times what two equal runs differ |
| The engine really uses Model A | at least 90% valid format in step 1 |
| Engine and trainer have the same weights | log-probabilities at most 0.05 apart on average (M1: 0.013 to 0.021) |
| Timing (D13) | no limit; gives the time per step for the seed rule |
| GPU memory | every part runs through; the peak is reported |

The resume test cannot ask for identical weights: on this GPU two equal calls give slightly different gradients. In M6 two equal SFT runs ended 6.1% of the trained distance apart, resumed ones 6.0 to 6.9%, and one on other data 106%.

## 5. Found while testing
1. **A silent precision error is possible, and runs now check for it.** If Unsloth does not notice the bf16 setting, it computes the loss in float16. The logged loss looks the same, but the gradient of single answers was 6 to 57% off. With our settings it uses bf16. Every run checks this before its first update and stops otherwise. The SFT runs of M6 were not affected (D94).
2. **My first version of `m7_pool.py` would have refused the planned rollouts.** It expected answers for all 6,000 prompts, while the planned command leaves the 13 long ones out. It now takes both forms.
3. **The Dev-Select answers could be made without an approval,** although the script said that nothing starts without one. Fixed: they now need the go for the runs.
4. **Nothing noticed if the training code changed between two runs.** Now no run starts, and none is resumed, with other code than the runs before it.
5. **A second trainer in the same process became very slow**, because TRL leaves settings for distributed training behind. They are now removed.

## 6. Readings
**Settled by the owner on 2026-12-25 (D97):**
- **C1 cannot cause a no-go.** Its valid format is reported. The 95% limit stays for every other final model, C2 included.
- **The script stops before seed 42 too,** because the number of seeds has to be committed first.
- **Changed code holds up or stops M7,** as section 2 says. While M7 runs, no other chat may edit `src/` or the M7 scripts.

**Mine, to correct if wrong, about the go or no-go and the order:**
- **A run whose weights are no longer finite** has 0% valid format, so it means no-go, except for C1.
- **The check only rules out large losses**, about 5 to 8 points. Smaller ones often pass. The rule has the table.
- **It shows no accuracy, difference or interval,** because the two differences from Model A side by side would give C minus B'.
- **"go for the M7 GRPO runs" also covers** the answers on Dev-Select and Dev-Accept.

**As before:**
- **Settings that the plan does not name** are those of the M1 test, the same in every arm: linear learning-rate schedule with 10% warm-up, weight decay 0.001, gradient clipping at 1.0, importance-sampling correction on.
- **Every answer has its own random seed**, made from training seed, step and position. So the arms of one seed also share their random numbers.
- **Entropy** is estimated from the sampled tokens.
- **Answer types** use the training parser during training and the evaluation parser on Dev-Select.
- **The timing run** uses arm C and a seed that is not used for training. Steps 6 to 45 count.
- **A run whose weights are no longer finite** ends there. It counts as finished, as wrong on every item and as "moved".
- **B''**, if it runs, has to finish seed 42 before the next seed starts, but the moved check covers only B', C and R.
- **After any change** of code, settings, packages or prompts, the GPU checks have to run again.

## 7. Open
**Model A and the training temperature (D95).**
- The code works with either model, and at 0.6 or 1.0.
- At 1.0, `m7_pool.py` stops today, because the quote model failed the test of D93. If the owner allows 1.0 all the same, this check has to learn to accept that decision. I have not built that in.

## 8. Files and SHA-256
Rules, written before any run:

| Rule | SHA-256 |
|---|---|
| `docs/m7_moved_rule.md` | `35dc621cd3c9faebc38dd8af2d08ed585e8915d5a64b97212903d632962f3223` |
| `docs/m7_accept_rule.md` | `fe80eb4f084b21fd23e2b7156358013f78186c424d69982a9e251527ae216d31` |

The first one was `39447953…` before. Only its last section changed: the owner's confirmation replaces "my reading". The second one was `6b774b60e05d631035740a14d7ea02234a68c48770fc84a181712b1e8f9ed723` before D97. The message of commit `a15da68` has placeholders where two hashes should stand. They are the first one in the table and the one before D97.

| File | What it does | SHA-256 |
|---|---|---|
| `src/ctirl/train/grpo.py` | settings, arms, prompt order, log, trainer, beta-0 and resume tests | `276e2991daf0373446537e214732e65a96544c8549270b062020bc66a03359b1` |
| `scripts/m7_pool.py` | checks on the rollouts, freeze, rewards of each arm | `6f1475103ec3c86bb4ec8fdabd1a49e9d230a91d1262d6dcdebe04ed4ba91de6` |
| `scripts/m7_grpo.py` | GPU checks, seed rule, runs, Dev-Select | `b7218679eef15773f37a05d7a844e809694f9b4da8aee03c2d41a19045995a03` |
| `scripts/m7_moved.py` | moved or not moved | `2eacc7ebd4919e6f816a7ac6f30b9928f947ae37ff08be2661d4e30a9e040a7f` |
| `scripts/m7_accept.py` | go or no-go on Dev-Accept | `da929912d9823203fcd32bb6590f171a64b072043bdf8c66e6965c2c197df7fb` |
| `scripts/m7_all.py` | everything in order | `15cf63473dd447bf8a83546c2eabeba577bd572d5c9e32c06610fc81bf1ac6b6` |
| `scripts/m7_smoke.sh` | the GPU checks and the timing run | `35450f0836ed1ad87c804366369cff99d7be2b67ac65f0f72c7ef9f814233af8` |

Tests: `tests/test_m7_grpo.py`, `test_m7_pool.py`, `test_m7_moved.py`, `test_m7_runs.py`, `test_m7_accept.py`, `test_m7_all.py`, `test_m7_unsloth.py`, with the stand-ins in `tests/tiny_grpo.py` and `tests/tiny_world.py`. The scoring, the parsers and the credits of B', B'' and C are unchanged.
