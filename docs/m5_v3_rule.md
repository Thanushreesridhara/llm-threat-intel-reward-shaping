# M5 v3: teacher traces without hierarchy talk (D82, 2026-12-24)

Written and hashed before any call. This is the final data round. The code is `scripts/m5_v3.py`. No earlier rule, gate or filter is changed. v2.4 stays unfrozen with its failed audit, which is not scored again. v6 stays unread.

## 1. Teacher prompt
Only the teacher's system message changes. The user message is the student prompt of D73, character for character. The parts not listed below (role, pinned versions, "reason only from the given text", reply form, 200 words) are those of D73. New text of the think instructions:

> In the think block: (1) quote the words in the description that matter; (2) name the chosen ID and at most one alternative; (3) say which stated detail matches, or which detail the text lacks. Choose an ID if the text states the detail that defines it. Never say how IDs relate to each other. These terms are banned in the think block, even where the task message uses them: parent, child, broader, narrower, more specific, more general, sub-technique, descendant, sibling. At most 200 words.

The D73 sentences about "a more specific child ID" and "the broader ID" are gone from the system message. The user message still has such wording, because the student prompt stays the same.

## 2. Filters
**New, hard reject:** a trace with a banned term anywhere: parent, child, broader, narrower, more specific, more general, sub-technique, descendant, sibling. Upper and lower case, plurals, "children", "childless", "grandparent", "grandchild", "more specifically", "more generally", "subtechnique", and any hyphen or space inside the terms count. There is no exception for a quote from the description ("parent process") or for a pinned name with such a word ("Parent PID Spoofing"): the instruction says any trace. How many rejected traces have the term only inside such a quote or name is reported.

**Kept, unchanged:** D68 (format, valid ID, exact label, at most 800 tokens, not cut off, leakage), D72 (instruction copy, version talk), D73, D74 (seven hard filters), D76. The copy rule compares with the new system message, because that is the text the teacher sees.

**Not a filter, only reported:** traces that name more than two IDs; near-synonyms that are not banned (generic, general, subtype, variant, category, base, subset, "less specific", "falls under", "type of").

## 3. Pilot
- **Prompts:** 200 SFT-pool prompts, seed 820001: 100 NVD over the CWE branches and 100 ATT&CK over the tactics, with the quotas of the D68 pilot. No prompt from an earlier read, audit, validation, pilot or unused file, v6 included. If a branch or tactic is too small after that, random prompts of the same family fill it.
- **Calls:** `deepseek/deepseek-v4.1-flash-1214` through OpenRouter on `deepinfra/fp8`, arm B settings, 2 samples, seed offset 300. 400 calls.
- **Pass rule (a), kept rate:** kept calls / 400 under section 2 must be no more than 5.0 points below the kept rate of the arm B calls (samples 0 and 1) on the same 200 prompts under the v2.4 code filters (D68 to D76). *Reading, fixed here:* the Kimi screen was also part of v2.4, but it was not run on every sample and is not run here, so it is left out on both sides. This makes the comparison figure higher and the rule stricter. The figure without the arm B calls that the screen flagged is given for information.
- **Pass rule (b), hand read:** 40 kept traces, 20 NVD and 20 ATT&CK, one per prompt, seed 820002, read by Claude. At most 2 fail "answer follows", **and** at most 2 fail "grounded" or "relations correct". *Reading, fixed here:* the second limit is for both criteria together, a trace that fails both counts once. A doubtful case counts as a fail.
  - **Answer follows** fails if the trace gives no reason for the ID; if its reasons support another ID; or if it says the text states a detail that defines a different ID under the answer in the pinned graph and still gives the answer.
  - **Grounded** fails if a quote or a claimed detail is not in the description, or if an ID gets a wrong name or meaning.
  - **Relations correct** fails if one stated or clearly implied relation between IDs is wrong in the pinned graph. A trace that states no relation passes.
- If (a) or (b) fails: stop and report. The prompt is not tuned and there is no second pilot.
- The pilot replies are not used in the final selection.

## 4. Full run, only after a pass
All 2,000 SFT-pool prompts, 8 new samples each (seed offset 400), same model, provider and settings. **One checkpoint for pilot and full run together: $3.** Every reply is saved when it arrives; the same command continues after a stop. No credit and network trouble: wait and try again. Any other error, or format-valid below 85% over 200 calls: stop.

## 5. Selection and gates
The filters of section 2, then the existing selection rule unchanged (D77 preference, the D74 order, D78, at most two traces per prompt). Gates unchanged: prompts with a trace at least 1,397, ATT&CK leaf at least 75.8%, CWE leaf at least 79.3%. If a gate fails: report it. No fallback round, no looser gate, no trace from an older set.

## 6. Contradiction screen, estimate only
Counted: selected traces whose think block names, by ID or by pinned name, an ID that lies under the answer in the pinned graph. Cost: that number times the measured cost per call of the D80 screen. Nothing is sent.

Then stop. No export, audit, freeze, SFT or M7.
