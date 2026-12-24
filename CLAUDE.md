# Process rules for this repository

This file covers process only. The rules in full are in `docs/BRIEF.md` (local, git-ignored; read it first if it is present). Decisions, with reasons and dates, are in `DECISIONS.md`; read the latest entries before acting. Milestone reports are in `reports/`. If this file and a later decision disagree, the decision holds.

## Ask the owner first
- Any paid or hosted API call: name the provider, the model and the estimated cost, for each run. Every paid script stops and asks at an agreed checkpoint.
- Starting a gated milestone, SFT or RL training, or a judge-model screen.
- Freezing a data set, changing a frozen one, or merging trace sets.
- Publishing anything outside this repository.
- Network access beyond the hosts the brief allows.

## Secrets and data
- Never read out, print, log or commit keys or tokens. They come from environment variables only.
- Never commit anything from `outputs/`, `logs/`, checkpoints, or `data/` other than `data/manifests/` and `data/PROVENANCE.md`.
- Committed reports carry counts and hashes. They carry no trace text, item text or item ID lists.
- Frozen files are read-only and have a SHA-256 manifest. Do not edit or overwrite them.
- Benchmarks and sealed test splits are never used for tuning, prompt design, filtering, early stopping or model selection. Decisions use the validation pools.
- Pin versions of data, ontologies, models and packages, and record them.

## Rules, filters and gates
1. Write a rule before computing with it. Commit its text and SHA-256 first.
2. Test the code on made-up sentences before running it on data.
3. Read a sample of what the rule flags by hand, and report how many are really wrong. Draw a new sample for each version of the rule.
4. Record each amendment with its reason and a new hash before the next run. Keep to the agreed number of amendments.
5. Register any fallback in advance. If a gate fails, report it. Never loosen a gate to pass it.
6. Say when a result is in-sample, meaning the rule was written after seeing those items.
7. A file the owner has read, or that was used for an audit, is spent. New samples exclude every earlier one.
8. Freeze only after the coverage gates, the audit and the independent read have all passed.

## Working
- Stop where the instructions say stop. Do not start the next step.
- If something is unclear, write the question down, take the smallest reversible assumption, and flag it.
- Long jobs must be resumable and logged. State the estimated GPU hours before a batch.
- Never modify `docs/PLAN.md`.
- Never stop processes you did not start.
- Commit and push finished, tested work. Never force-push or rewrite history.
- DevOps, AI infrastructure and release work has a separate owner (D51, D52). Ask before starting any. Those commits carry `[devops]`, `[ai-infra]` or `[release]`.

## Reports
State what was run, the numbers, what failed, what was decided, and what is open. Correct earlier mistakes openly.
