# M7 code: what is tested, and what still needs the GPU

Date: 2026-12-25. **The code for the GRPO runs and its CPU tests are written. The GPU was not used, nothing was trained, and no arm has run on a real prompt.** The code follows the approved plan ([M7_plan.md](M7_plan.md), D91).

**Checked before writing code:** the plan is marked approved, and it contains the step-500 final model, the rule for crashed runs, the 5-or-10-seed rule and the donor version of R ("clustered").

## 1. What has to happen, in order
The texts in quotes have to stand, word for word, in a committed owner row of `DECISIONS.md`. The M7 scripts check this and refuse otherwise. `run_eval.py` (step 2) has no such check.

| | Step | Needs | Command |
|---|---|---|---|
| 1 | Settle Model A. The rule of D87 names the quote set, but not clearly (fewer prompts with both right and wrong answers), so the owner decides | "Model A is quote_42" or "Model A is v24_42" | |
| 2 | Pruning rollouts, GPU | step 1; D88 approved them only after a clear choice, so the decision has to cover them too | `scripts/run_eval.py --system adapter --adapter outputs/m6/sft/<chosen>/adapter --tasks grpo-train --samples 8 --chunk 500 --prompt-tokens-max 1536 --out outputs/m7/prune` |
| 3 | Checks of section 3 of the plan, CPU. Picks the version of R and says whether B'' runs | step 2 | `scripts/m7_pool.py outputs/m7/prune --model-a <decision of step 1>` |
| 4 | Freeze the pruned prompts and R's file, then commit the manifest | "freeze the pruned GRPO pool" | the same with `--freeze <decision>` |
| 5 | **GPU checks and timing run, about 1 GPU hour** | "go for the M7 smoke test and timing run" | `nohup setsid bash scripts/m7_smoke.sh <decision> >> logs/m7_smoke.log 2>&1 &` |
| 6 | Fix the number of seeds, once, and commit it | step 5 passed | `scripts/m7_grpo.py seeds` |
| 7 | Seed 42 of B', C and R, and of B'' if it runs | "go for the M7 GRPO runs" | `scripts/m7_grpo.py train --arm C --seed 42 --go <decision>` |
| 8 | Has any arm moved? | step 7 | `scripts/m7_grpo.py devselect --arm C --seed 42`, the same for `Bp` and `R`, `devselect --model-a`, then `scripts/m7_moved.py` |

The script then lets the other seeds start one at a time, and C1 and C2 last. After a crash, add `--resume`.

## 2. Tested on the CPU
48 new tests pass, and so do the 414 that existed. They use a tiny random model, made-up prompts and a stand-in for the vLLM engine.

| Requirement | What the tests show |
|---|---|
| The arm is the only difference between B', C, R and B'' | The four arms of a seed have the same settings hash and the same trainer arguments. |
| Both versions of R | The credits read from the file equal those of the approved script, for both versions and three seeds. R never sees the gold ID of a wrong answer. |
| beta 0 | Part 1 holds for all six arms. Part 2: wrong reference values change nothing at beta 0 and clearly change loss and gradient at 0.02. Part 3: a run stops if a KL value or a reference pass appears. |
| The loss is Dr. GRPO | Unsloth's loss matches the formula worked out by hand to within 0.002%, its gradient to within 1% (rounding of 16-bit numbers). |
| Exact resume | A run that crashes in step 5 and continues from step 4 ends with the same weights, log and answers as one that never stopped, bit for bit. A damaged checkpoint stops the run. |
| Prompts and their order | They come only from `scripts/open_pools.py`. The order depends on the seed and never on the arm. Changed or uncommitted prompt files are refused. |
| Refusals | No start without a committed owner decision, with uncommitted code, with a busy GPU, before the GPU checks have passed, or out of the planned order. A finished run cannot be started again. |
| Log of section 7 of the plan | Every field is present in every step. |
| "Moved" check | Prints only "moved" or "not moved" for each arm. The scores that the evaluation prints are neither shown nor logged. They do stand in its files under `outputs/m7`, so nobody should open those before the check. |

One test runs the whole milestone in small through the real commands. Another runs the trainer on Unsloth's own version of the TRL trainer, which is the one that trains on the GPU.

## 3. Still needs the GPU
The command of step 5 runs these checks on the real model and prints PASS or FAIL for each. No training run can start before all have passed.

| Check | Passes if |
|---|---|
| beta 0, all three parts | as in section 2, on the real model; part 3 covers every logged step |
| Exact resume (D16), 20 steps against 10 + stop + 10 | prompts, learning rates, loaded state and random state are equal; the first step after the resume gives the same answers (5 points of tolerance); at the end the weights differ by at most 10% of the distance trained, or by at most 3 times what two equal runs differ |
| The engine really uses Model A | at least 90% valid format in step 1 |
| Engine and trainer have the same weights | log-probabilities at most 0.05 apart on average (M1: 0.013 to 0.021) |
| Timing (D13) | no limit; gives the time per step for the seed rule |
| GPU memory | every part runs through; the peak is reported |

The resume test cannot ask for identical weights: on this GPU two equal calls give slightly different gradients. In M6 two equal SFT runs ended 6.1% of the trained distance apart, resumed ones 6.0 to 6.9%, and one on other data 106%.

## 4. Found while testing
1. **A silent precision error is possible, and runs now check for it.** If Unsloth does not notice the bf16 setting, it computes the loss in float16. The logged loss looks the same, but the gradient of single answers was 6 to 57% off. With our settings it uses bf16. Every run checks this before its first update and stops otherwise.
2. **My first version of `m7_pool.py` would have refused the planned rollouts.** It expected answers for all 6,000 prompts, while the planned command leaves the 13 long ones out. It now takes both forms, and a test covers the whole command.
3. **A second trainer in the same process became very slow**, because TRL leaves settings for distributed training behind. They are now removed.

## 5. My readings, to correct if wrong
- **Settings that the plan does not name** are those of the M1 test, the same in every arm: linear learning-rate schedule with 10% warm-up, weight decay 0.001, gradient clipping at 1.0, importance-sampling correction on.
- **"Differ" in the moved check** means the squared distance between the shares of the answers. The plain share of unequal answers never notices an arm that only becomes surer of Model A's usual answer. Reason and made-up examples: [m7_moved_rule.md](../docs/m7_moved_rule.md).
- **Every answer has its own random seed**, made from training seed, step and position. So the arms of one seed also share their random numbers.
- **Entropy** is estimated from the sampled tokens.
- **Answer types** use the training parser during training and the evaluation parser on Dev-Select.
- **The timing run** uses arm C and a seed that is not used for training. Steps 6 to 45 count.
- **A run whose weights are no longer finite** ends there. It counts as finished, as wrong on every item and as "moved".
- **B''**, if it runs, has to finish seed 42 before the next seed starts, but the moved check covers only B', C and R.
- **After any change** of code, settings, packages or prompts, the GPU checks have to run again.

## 6. Open
- **Higher sampling temperature for GRPO?** It would change the plan. In the code it is one number for all arms. The pool script accepts only rollouts made with the sampling of the evaluation (0.6), so it would have to be settled which temperature the pruning and the rates of R use.
- **Not written yet:** the go or no-go check on Dev-Accept (step 5 in section 4 of the plan), and a script that starts all runs one after another.

## 7. Files and SHA-256
Rule for the moved check, written before any run: `docs/m7_moved_rule.md`, `3944795389bb25353f8dd14d5715d95d144136a87de0b00572609bbcf886b663`.

| File | What it does | SHA-256 |
|---|---|---|
| `src/ctirl/train/grpo.py` | settings, arms, prompt order, log, trainer, beta-0 and resume tests | `56e00db546afd36fdd5ae6c964b95b871a4a002e7d0401e86d4fe3e577a52f47` |
| `scripts/m7_pool.py` | checks on the rollouts, freeze, rewards of each arm | `7cd6a039c449fbc7844797bec0370045065be098c8f7dd26b905de05e6f60433` |
| `scripts/m7_grpo.py` | GPU checks, seed rule, runs, Dev-Select | `d31bab9f3413bcb59beb495a21642736d2c1ab8464e3e3279943845048fbe66e` |
| `scripts/m7_moved.py` | moved or not moved | `2eacc7ebd4919e6f816a7ac6f30b9928f947ae37ff08be2661d4e30a9e040a7f` |
| `scripts/m7_smoke.sh` | the one command for step 5 | `35450f0836ed1ad87c804366369cff99d7be2b67ac65f0f72c7ef9f814233af8` |

Tests: `tests/test_m7_grpo.py`, `test_m7_pool.py`, `test_m7_moved.py`, `test_m7_runs.py`, `test_m7_unsloth.py`, with the stand-ins in `tests/tiny_grpo.py`. The scoring, the parsers and the credits of B', B'' and C are unchanged.
