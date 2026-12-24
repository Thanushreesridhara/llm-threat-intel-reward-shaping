# M5 claim-extraction screen: use rule (D79, 2026-12-24)

Written and hashed before any paid call. **Nothing has been sent.** The model copies out what a trace says; it never judges truth. Code checks the copied claims against the pinned graph (CWE views 1000 and 1003; ATT&CK techniques and sub-techniques). Code: `scripts/m5_extract.py`; toy tests: `tests/test_m5_extract.py`.

**In-sample:** the prompt, the checks and the labels were written after reading every known failure below. Passing this validation shows that the screen can find failures of a known kind. It is not an independent test. That is the owner's next read of a fresh 30.

## What the model gets and returns
Input: one trace (think block and answer). No item text, no gold label, no item ID, no teacher name. Settings: temperature 0, reasoning effort low, 6,000 tokens at most, structured output, one named provider, no fallback, zero data retention. The screen model must not be the teacher. One run; the prompt is not tuned on the result.

Prompt, word for word:

```
You extract statements from one reasoning trace about MITRE CWE or ATT&CK IDs. Copy out what the trace says. Do not judge whether it is true, and do not correct it or add knowledge of your own.

1. claims: every statement that one ID or named entry is broader, narrower, a parent, a child, a descendant, a sub-technique, a variant, more general or more specific in relation to another. Include short forms: "the broader X", "a more specific child such as Y", "the specific child Z", "its child W", "parent technique V". One entry per pair: "a child such as A or B" gives two entries.
- quote: the exact sentence or clause, copied character for character from the trace.
- relation_word: the word or phrase that states the relation, as written.
- lower: the ID said to be narrower (the child). upper: the ID said to be broader (the parent). Use the ID if the trace gives one, otherwise the name as written.
- lower_source and upper_source: "stated" if that side is in the quote; "implied" if it is not in the quote but the sentences next to it make clear which named ID is meant; "unknown" if the trace does not say, or if it means children or parents that it does not name. Write "unknown" as the ID in that case. Do not guess.
- negated: true if the trace says the relation does not hold ("X is not a child of Y", "X has no children"). "A child such as Y does not apply" is not negated: it still calls Y a child.

2. candidates: every ID the trace considers as a possible answer, once each.
- detail_in_text: what the trace says about the detail that defines this ID. "stated" if the trace says the text gives that detail. "stated_then_qualified" if the trace says the text gives it and then plays it down or calls it not explicit enough. "not_stated" if the trace says the text does not give it. "not_said" if the trace does not say.
- quote: the exact words of the trace that show this, or an empty string for "not_said".

3. final_answer: the ID in the answer tag.

Reply with one JSON object that follows the schema.
```

Schema: `claims` (quote, relation_word, lower, lower_source, upper, upper_source, negated), `candidates` (id, detail_in_text, quote), `final_answer`.

## What the code does with a reply
- **Unusable:** the reply does not follow the schema, or its final answer is not the trace's answer. The trace is then not flagged, and it is counted. In validation this counts as a miss.
- **Claims ignored:** the quote is not verbatim in the think block (case, spacing and quote marks aside), the relation word is not in the quote, or the claim is negated. A stated side must be in the quote and an implied side must be in the trace, or that side counts as unknown. A side is an ID or an exact pinned name.
- **Both sides known:** false if the lower ID is not a descendant of the upper ID, or if they are the same ID. Pairs from two graphs are not judged.
- **Only the lower side known:** for an ID that is not the answer, false if it is under no other ID named in the trace. For the answer, false only if it has no parent at all (D76, A2).
- **Only the upper side known:** false only if it is called a "parent" and has no children (D73). "The broader X" with no stated or implied partner is not judged.
- **Contradiction:** the trace says the text states the defining detail of an ID (also if it then plays it down), that ID is a descendant of the answer, and the quote is verbatim.
- A trace is **flagged** if it has at least one false claim or one contradiction.

## Validation set: 99 traces, all from spent files, validation only
The 30 traces of each owner read v2, v3 and v5, and the 9 wrong relations of the D75 audit. Labels, fixed here:

| Source | Relation or contradiction failures (counted) | Not counted |
|---|---|---|
| v2 read | [2], [8], [13], [30] relation | [11] style, [21] names no ID |
| v3 read | [12] relation; [21], [25] contradiction | [9] borderline |
| v5 read | [19], [26], [30] relation; [20] contradiction | |
| D75 audit | [7], [20], [25], [33], [39], [52], [91], [92], [93] relation | |

That is **20 known failures**, 3 not counted and 76 passing traces. The split by kind is my reading of the traces, because the owner gave item numbers without reasons. The owner may correct it before the run.

## Use rule
The screen is used only if **both** hold. Otherwise it is not used.
1. It flags at least 70% of the known failures: **at least 14 of 20**.
2. Of 20 flagged sentences read by hand, at least 80% are real: **at least 16 of 20**. The 20 are drawn at random (seed 7900) from the distinct flagged sentences of the validation run. If there are fewer than 20, all are read and the 80% applies to them. "Real" means the sentence, read in its trace, states or clearly implies the relation and the relation fails in the pinned graph, or the contradiction is there.

Also reported, without a limit: passing traces flagged, unusable replies, claims ignored, and known failures missed. A different model or prompt after a failed validation is a new owner decision, not a second try.

## If the use rule is met
A full screen needs its own approval of the cost. It is a hard reject on top of the v2.3 rules (D76 hard reject, D77 preference, D78 drop). Kept calls are screened in rank order until each prompt has two clean traces or none left. This gives the same selection as screening every kept call, with fewer calls. The 9 flagged traces disclosed in D78 are screened like all others.

Gates, unchanged: prompts with a trace at least 1,397; ATT&CK leaf at least 75.8%; CWE leaf at least 79.3%.

**Pre-registered fallback:** if a coverage gate fails after the screen, no gate and no rule is loosened. The prompts without a clean trace are listed (locally; the count is reported) with the cost of 8 more teacher samples for each, with the unchanged arm B prompt and settings and new seeds. Then stop for the owner's approval. New samples go through the same rules and the same screen.

Nothing is frozen by this rule. A freeze still needs the audit and a fresh independent read.
