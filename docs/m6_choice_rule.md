# M6: which set trains Model A (D87, 2026-12-25)

Replaces the choice rule of D85 and D86. Written and hashed before the SFT-choice set is drawn and before any full SFT run. Code: `scripts/m6_choice.py`, `scripts/run_eval.py`, `scripts/open_pools.py`, `src/ctirl/eval/stats.py`, `src/ctirl/eval/answer_types.py`. False relations: `docs/m6_relation_rule.md`.

## The owner's rule
- Take 1,000 stratified prompts from the GRPO pool as an SFT-choice set and keep them out of all GRPO training. The frozen pool file is not changed. This is the owner's exception to the rule that decisions use the validation pools only.
- Train both sets, v2.4 and quote, with seeds 42, 1337 and 80085: six runs, identical settings. Evaluate all six on SFT-choice, 5 samples per prompt.
- If the 95% interval for the paired accuracy difference, covering prompts and seeds, excludes 0, the more accurate set wins.
- Otherwise the set with fewer false relations in its models' outputs wins.
- A set whose format validity is more than 1 point lower cannot win.
- Model A is the seed-42 model of the winning set.
- Report how many prompts get mixed right and wrong answers. If the winner has clearly fewer, stop and ask.

## How it is computed
1. **Draw.** Strata: family, leaf or parent-level label, and all CWE pillars or all tactics of the item. Places in proportion to stratum size, what is left to the largest remainders, then random within a stratum, seed 870001. The ID list stays local; its hash is in `data/manifests/m6_sft_choice.json`. `open_pools.py` gives pruning and GRPO only the other 6,000 prompts and stops if the list or its hash is missing.
2. **Generation.** The evaluation prompt, thinking on, temperature 0.6, top-p 0.95, top-k 20, cap 4,096 tokens, one engine seed for all six. **The 4,096-token view decides.** The 1,024 view is reported.
3. **Accuracy.** Share of a prompt's 5 answers that equal the gold ID, read with the evaluation parser.
4. **Interval.** For each prompt and seed, d = quote minus v2.4, with the same training seed on both sides. Mean of the 1,000 x 3 table with a two-way random-effects interval: variance (MS prompts + max(MS seeds - MS rest, 0)) / 3,000, a t quantile, Satterthwaite degrees of freedom (`crossed_interval`).
5. **Format validity.** Share of outputs with the full format reward, mean of the three seeds. "More than 1 point lower" compares these means.
6. **False relations.** Share of all outputs with at least one false relation, mean of the three seeds.
7. **Mixed prompts.** Share of prompts with at least one right and one wrong answer among the 5, mean of the three seeds.

**Why this interval.** On made-up data (1,000 prompts, 3 seeds, a true difference of 0), the share of 95% intervals that contain 0:

| Spread between seeds | Prompts only | Bootstrap over prompts and seeds | This interval |
|---|---|---|---|
| 0 points | 95.5% | 97.7% | 97.6% |
| 1 point | 87.2% | 94.5% | 95.1% |
| 2 points | 69.9% | 87.3% | 92.1% |
| 3 points | 54.9% | 84.1% | 93.2% |

It finds a true difference of 3 points with a chance of about 65% if the seeds spread by 1 point, and 37% if they spread by 2. For 5 points: 92% and 64%.

## When the choice is clear (condition for the pruning rollouts)
The owner's text leaves room here. I take the stricter reading. The choice is **not** clear, and I stop and ask, if one of these holds:
- the set named by accuracy or by false relations is barred by its format validity;
- the tie-break was needed and the 95% interval (same method) for the difference in false relations includes 0;
- the winner has clearly fewer mixed prompts: the 95% interval (same method) for the difference, winner minus loser, lies entirely below 0.

## Known before the run
- **In a tie, the quote set is almost sure to win.** Its reasoning never states a relation, so its models should state none. The tie-break says nothing about accuracy.
- **The quote rule is weak in places.** In a hand read of 40 quotes, about 10 do not hold the detail that decides the answer, and 280 of 2,702 rows have the first sentence of the description instead of a quote. The rule is unchanged (owner). The quotes were also picked with the help of the teacher's text.
- **No clear difference does not prove that the reasoning errors of v2.4 are harmless.**
- Near-duplicate texts between SFT-choice and the other 6,000 GRPO prompts were not looked for. So SFT-choice is not a clean test set for a model trained with GRPO.
