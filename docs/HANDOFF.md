# Handoff for a new chat (2026-12-25, evening)

Read in this order: `CLAUDE.md`, `docs/BRIEF.md` (local, git-ignored), the last rows of `DECISIONS.md` (D84 to D101), `reports/M6.md`, `reports/M7_plan.md`, `reports/M7_code.md`.

## Where the project stands
- **M0 to M4: done.** M4 is frozen (tag `m4-freeze`, on the remote too). The backup of the ID lists is in the `backups` folder of the home directory, on the same disk as the repository.
- **M5: closed with an exception (D84).** v2.4 **failed the 100-trace audit. Never write that it passed.**
- **M6: Model A is the v2.4 model with seed 42 (owner, D99).** GRPO training samples at temperature 0.6 in all arms. The quote set is more accurate but gives fewer prompts with both right and wrong answers, and the quote model **failed the test at temperature 1.0 (D95)**; no exception was made. The costs of v2.4 are in D99. Its false relations concern parent and child IDs, which arm C rewards, so **false relations are reported per arm.**
- **M7: the plan is approved (D91, D99). Nothing has been trained.** The GRPO code is tested on the CPU (`reports/M7_code.md`); its GPU checks have not run. The pruning rollouts: see "Pruning rollouts" below.

## Pruning rollouts (D99, D100)
- **Running since 18:39 on 2026-12-25.** The computer is switched off at 20:10; the job is stopped at 19:55 if it is not finished. How many blocks are saved: `ls outputs/m7/prune/chunks | wc -l`.
- **Start or resume, the same command:** `cd` to the repository, check that no other GPU job runs, then
  `nohup setsid bash scripts/m7_prune.sh >> logs/m7_prune.log 2>&1 &`
- It takes the 5,987 prompts of at most 1,536 tokens, 8 new answers each (seed 1000), in 12 blocks of up to 500, about 3.5 minutes per block. Saved blocks are in `outputs/m7/prune/chunks` and are not made again. The log ends with "DONE".
- **Next step after "DONE", CPU:** the checks of the plan, section 3:
  `scripts/m7_control_r.py outputs/m7/prune/grpo-train.jsonl --pool grpo --cut-tokens 1024` (both versions of R, and which one the rule picks) and
  `scripts/m7_advantages.py outputs/m7/prune/grpo-train.jsonl --gold-field gold --where mode=sampled --cut-tokens 1024` (row "not always exact": B'' against C). `scripts/m7_pool.py outputs/m7/prune --model-a <decision>` makes the same checks; the decision is D101, the owner's short row for Model A.
  Fill the open cells of the plan, report, stop.
- **The pool is not to be fixed yet.** That waits for the reviewer's check of `scripts/m7_pool.py` and the owner's go.

## Waiting for the owner
1. The short approval rows in the fixed form that the M7 scripts accept (`reports/M7_code.md`, section 1). Only the owner gives them. The one for Model A is there (D101) and approves nothing else. SFT-choice has been used twice. A third use needs the owner's word again.
2. The go for GRPO training, after M6 is accepted.
3. Before M10: which examples B2 gets on the holdout (`reports/M7_plan.md`, section 10).

## Files that exist only on this disk
| | |
|---|---|
| SFT sets | `outputs/m5_v2/sft_traces_v24.jsonl` (SHA-256 `56fb9a61…`), `outputs/m6/sft_quote_v24.jsonl` (`2b53301a…`); read-only, manifests in `data/manifests/` |
| Models | `outputs/m6/sft/<v24 or quote>_<42, 1337 or 80085>/adapter`; hashes in `data/manifests/m6_sft_models.json` |
| Their answers | `outputs/m6/eval/<set>_<seed>/sft-choice.jsonl`; at temperature 1.0 in `quote_42_t1` and `v24_42_t1`; Dev-Select in `quote_42_dev` and `b1_dev` |
| Rollouts for information only | `outputs/m6/options/<quote_42_t1, v24_42_t1 or v24_42_t06>/grpo-train.jsonl`, made with `run_eval.py --information-only`. `scripts/m7_pool.py` refuses them. Do not remove the mark; `scripts/m6_options.py` prints their table |
| SFT-choice | `outputs/m6/sft_choice_ids.json`, read-only. Without it `scripts/open_pools.py` gives out no GRPO prompts |

The gradients of the float16 check in `outputs/m6/precision` (7.8 GB) can be deleted. `scripts/m6_precision.py` makes them again in about 8 minutes.

## Next work
1. Finish the pruning rollouts and report the checks of section 3 (above).
2. **The reviewer rechecks the M7 code** (`5154a5f`: the six findings of the review of `56a72f9`), `scripts/m7_pool.py` included. No M7 code changes before that.
3. **Then fix everything together:** what the recheck finds, and the change that the owner has asked for: a stop for the log-probability gap needs its own approval row before the run goes on. Today the same command simply goes on from the last checkpoint. Tests that fail on the old code come first.
4. The owner decides on fixing the pool.
5. Before M10: a separate script for the false relations per arm (D99), outside the hashed training code.
6. `reports/M7_code.md`, section 1, lists every later step, its command and the owner's row that the scripts look for in `DECISIONS.md`. Use one GPU job at a time.

**The sampling of GRPO training has one place: `GRPO_SAMPLING` in `scripts/open_pools.py`** (temperature 0.6, D99). Pruning and the M7 scripts read it from there.

## Rules that are easy to break
- Paid calls need approval for each run: provider, model, estimate. None is approved now.
- SFT-choice prompts never enter GRPO training. They decide between the two SFT sets and nothing else, unless the owner says so.
- An answer counts as right at pruning only within the first 1,024 tokens. The evaluation score uses 4,096.
- `docs/m6_choice_rule.md`, `docs/m6_relation_rule.md` and their scripts are hashed. `scripts/m6_choice.py decide` stops if they differ from the committed version.
- v6 and the 200 prompts of the D82 pilot are spent. `excluded()` in `scripts/m5_v3.py` covers all reads up to D81, v6 included; the pilot prompts (`outputs/m5_v3/pilot_prompts.json`) must be added.
- Several chats share this checkout. Commit your own files by path, never with `git add -A`.
- **While M7 runs, no other chat may edit `src/` or the M7 scripts** (owner, D97). An uncommitted change there, or in `scripts/run_eval.py`, `scripts/open_pools.py`, `docs/m7_*` or `uv.lock`, holds up the next step. A committed change to the training code stops M7 until the owner decides. `scripts/m7_all.py --status` shows whether M7 is running.
- Never commit `outputs/`, `logs/`, trace text, item text or ID lists. Never print keys. Never modify `docs/PLAN.md`.
- Benchmarks and sealed pools are for M10 only.
- DevOps, AI infrastructure and release work has a separate owner (D51, D52).

## Checks
- `python scripts/verify_frozen.py` checks the benchmarks and the five pools.
- `python -m pytest -q tests` runs the tests.
