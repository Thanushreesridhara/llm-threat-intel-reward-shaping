# Handoff for a new chat (2026-12-25)

Read in this order: `CLAUDE.md`, `docs/BRIEF.md` (local, git-ignored), the last rows of `DECISIONS.md` (D75 to D85), `reports/M7_plan.md`, Rounds 7 to 9 of `reports/M5_v2.md`.

## Where the project stands
- **M0 to M4: done.** M4 is frozen (tag `m4-freeze`, on the remote too). The backup of the ID lists was checked on 2026-12-25: its hash matches `data/manifests/m4_backup.txt` and its five files match the frozen pools. It is in the `backups` folder of the home directory, on the same disk as the repository.
- **M5: closed with an exception (D84).** The set for SFT is **v2.4**. **It failed the 100-trace audit. Never write that it passed.**
- **M6 (Model A, SFT): not started.** No SFT code exists in `src/ctirl/train/`. It needs the owner's go.
- **M7: not started.** It waits for M6. `scripts/smoke_grpo.py` is the only GRPO code (M1 profile, toy reward).

## The SFT set
| | |
|---|---|
| File | `outputs/m5_v2/sft_traces_v24.jsonl` (local, read-only, never committed; no backup outside this disk) |
| SHA-256 | `56fb9a61036db868c631341901a0cad4288f59c815e03842774a20d1fc477ffa` |
| Manifest | `data/manifests/m5_sft_traces_v24.json` |
| Size | 2,702 traces, 1,464 of 2,000 prompts, about 0.75 M tokens per epoch |
| Failed criteria | answer follows 93, relations correct 86 (limit 95 each) |
| Read of v6 | 3 clear failures of 30; 8 under the stricter count |
| Fallback | 625 prompts had 16 samples, all others 8 |
| Limitation | no claim that the model's explanations are reliable |

v1 and v2 are frozen references. They are not used for SFT and not merged with v2.4.

## Waiting for the owner
1. Approve or change the **draft choice rule** for the comparison SFT run (`reports/M7_plan.md`, section 5). No SFT before that.
2. Dev-Select only (proposed) or all 500 validation items for that choice.
3. The go for M6.
4. Whether M7 code (trainer, exact-resume test) may be written before M6 is accepted. By the gate rule it may not start without the owner's word.

## Next work, after the go for M6
1. Write and hash the rule for the code-built reasoning, test it on made-up sentences, build the comparison set.
2. Write the SFT script with the brief's settings (M6), resumable and logged. Measure the throughput; 0.3 h per run is a guess.
3. Train run T (v2.4) and run Q (comparison), seed 42. Evaluate both on the validation set. Apply the approved rule.
4. Train Model A for seeds 1337 and 80085 on the chosen set. Report M6 and stop at the gate.

## Rules that are easy to break
- Paid calls need approval for each run: provider, model, estimate. None is approved now. D82 was the final data round, and its approval ended with the failed pilot.
- v6 is spent. New samples exclude every earlier read, audit and pilot file. `excluded()` in `scripts/m5_v3.py` covers all of them up to D81, v6 included; the 200 prompts of the D82 pilot (`outputs/m5_v3/pilot_prompts.json`) must be added.
- `m5_v2.py --freeze` keeps its default check. `--exception` needs a committed decision and is for v2.4 only.
- Never commit `outputs/`, `logs/`, trace text, item text or ID lists. Never print keys. Never modify `docs/PLAN.md`.
- Benchmarks and sealed pools are for M10 only.
- DevOps, AI infrastructure and release work has a separate owner (D51, D52).

## Checks
- `python scripts/verify_frozen.py` checks the benchmarks and the five pools.
- `python -m pytest -q tests` runs the tests.
