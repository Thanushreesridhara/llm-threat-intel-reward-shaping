# Handoff for a new chat (2026-12-25, evening)

Read in this order: `CLAUDE.md`, `docs/BRIEF.md` (local, git-ignored), the last rows of `DECISIONS.md` (D84 to D98), `reports/M6.md`, `reports/M7_plan.md`, `reports/M7_code.md`.

## Where the project stands
- **M0 to M4: done.** M4 is frozen (tag `m4-freeze`, on the remote too). The backup of the ID lists is in the `backups` folder of the home directory, on the same disk as the repository.
- **M5: closed with an exception (D84).** v2.4 **failed the 100-trace audit. Never write that it passed.**
- **M6: six SFT models are trained and compared; Model A is not settled (D92, D95).** The quote set is more accurate, so it wins under the rule of D87. But its models give far fewer prompts with both right and wrong answers, and for that case the rule says stop and ask. The quote model was then tested at temperature 1.0 and **failed the test (D95)**. The six training runs were checked for the float16 fault and are not affected (D94). Three options were compared on the GRPO prompts, for information only (D96, D98).
- **M7: the plan is approved (D91). Nothing has been trained.** The real pruning rollouts (D88, D90) have not run, because they need a settled Model A and sampling temperature. The GRPO code is written and tested on the CPU by another chat (`reports/M7_code.md`); its GPU checks have not run.

## Waiting for the owner
1. **Which model becomes Model A, and at which temperature GRPO samples** (`reports/M6.md`, section 8, with a table and a recommendation that decides nothing). SFT-choice has been used twice. A third use needs the owner's word again.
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

## Next work, once Model A and the temperature are settled
`reports/M7_code.md`, section 1, lists every step, its command and the owner's words that the scripts look for in `DECISIONS.md`. Use one GPU job at a time, and check first that no other job is running.
1. **Pruning rollouts** (15 to 40 minutes, resumable). The filter leaves out the 13 prompts that are too long:
   `scripts/run_eval.py --system adapter --adapter outputs/m6/sft/<chosen>/adapter --tasks grpo-train --samples 8 --training-sampling --chunk 500 --prompt-tokens-max 1536 --out outputs/m7/prune`
2. **Checks of the M7 plan, section 3** (CPU):
   `scripts/m7_advantages.py outputs/m7/prune/grpo-train.jsonl --gold-field gold --where mode=sampled --cut-tokens 1024` (row "not always exact") and
   `scripts/m7_control_r.py outputs/m7/prune/grpo-train.jsonl --pool grpo --cut-tokens 1024` (picks the version of control R). `scripts/m7_pool.py` makes the same checks and later freezes the pool.
3. Fill the open cells of the plan, report and stop. Freezing the pruned pool, the GPU checks and training need the owner's go.

**The sampling of GRPO training has one place: `GRPO_SAMPLING` in `scripts/open_pools.py`.** Pruning (`--training-sampling`) and the M7 scripts read it from there. It says temperature 1.0 since the test of D93 and is not settled. If the owner chooses 0.6, change the value there and in its test (`tests/test_open_pool_eval.py`). If the owner makes an exception for 1.0, `scripts/m7_pool.py` needs a change first: it stops as long as the test of D93 has failed.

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
