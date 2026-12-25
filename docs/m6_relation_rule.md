# M6: when an output states a false relation (D87, 2026-12-25)

Written and hashed before any output of a trained model is scored. Code: `scripts/m6_relations.py`. No model is used. The measure is the tie-break of `docs/m6_choice_rule.md`.

**What is read.** The text inside `<think>`. If an output has no closed think block, the whole output without its tags. The chosen ID is the answer as the evaluation reads it.

**What counts as false.** At least one of these checks finds a relation between IDs that is not in the pinned graph (ATT&CK Enterprise v17.1, and CWE 4.17 with the views 1000 and 1003):

| Check | From | Finds |
|---|---|---|
| parent or child claim; relation claim | D73 | "X is a child of Y", "X is broader than Y" where the graph says no |
| parent without children; descendant list; related to itself | D74 | "X is the parent" where X has no children; "children of X (e.g. Y)" where Y is not under X |
| one ID in the sentence | D76 | "a more specific child such as X" where X is under no ID of the text |
| two or more IDs in the sentence | D77 | the same kinds of claim in longer sentences |
| **N1, new** | this file | an ID with **no children** is called broader, more general, more generic or parent |

The code of D73 to D77 is used as it is.

**N1 in detail.** A sentence is split off after `.`, `!` or `?`. Two forms count:
1. the word (`broader`, `more general`, `more generic`, `parent`), then optionally one of `technique`, `weakness`, `class`, `category`, `entry`, `CWE`, `ID`, `one`, then optionally a marker (`such as`, `like`, `e.g.`, `i.e.`, `for example`, `namely`, `named`, `called`, a colon or an opening parenthesis), then at most two of `technique`, `weakness`, `class`, `category`, `entry`, `CWE`, `ID`, `one`, `the`, `a`, `an`, then the ID;
2. the ID (with its name in parentheses or between commas), then `is`, `are`, `as`, `being` or `would be`, then optionally `also`, `itself`, `only`, `just` and an article, then the word, and no `of`, `than` or `to` within the next three words (a claim with a partner belongs to D73 and D77).

It is skipped if `not`, `no`, `never`, `nor`, `neither`, `without` or `n't` stands within the 30 characters before the word. An ID that is not in the pinned graph is not judged.

**Not counted.** "No sub-technique detail is named" for an ID that has none (the D74 wording), wrong names, and unknown IDs. They are not relations between two entries.

**Rate.** Outputs with at least one false relation, divided by all outputs. The share of outputs that state any relation is reported beside it: a sentence with a relation word and an ID or pinned name.

**Checks before use.** Tests on made-up sentences. Then N1 is run on the teacher's 16,000 saved replies (arm B), and I read 30 flagged sentences from prompts that no earlier read or audit used. If more than 3 of the 30 are not false claims, N1 is narrowed once, with a new hash, and read again on a new sample. After the six models are scored, I read 30 of their flagged outputs and report how many are really false. That read changes nothing.

**Limits.** The code cannot read every sentence, so the rate is a lower bound. The quote set never states a relation in its reasoning, so its models should be near 0 by construction.

## Amendment 1 (2026-12-25, before any output of a trained model is scored)
First version: SHA-256 `d3bbceed...` (rule), `3dc94ef0...` (code).
- **Wrong field, code only.** The reader for the hand read took the answer part of the teacher's replies instead of the think block. It flagged 22 of 16,000 replies. Of the 12 it could show, 11 were false claims and 1 was debatable. Fixed; the rule is not affected.
- **Negation, rule and code.** On five cases already known from the owner's v6 read (a spent file, so this is in-sample) N1 found three. One miss has no ID next to the word and cannot be judged. The other is "... the text does not state, so the broader X ...": the `not` belongs to the clause before. The skip now applies only if no comma, semicolon or colon stands between the negation and the word.
- The read of 30 flagged sentences follows on the corrected version, with a new seed.
