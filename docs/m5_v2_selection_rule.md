# M5 v2 trace selection rule, round 2, amended (D73 and D74, 2026-12-24)

Written after the owner read `independent_read_30_v2.txt` (6 clear failures). That file is spent. This rule replaces the earlier selection (lowest sample index among kept traces). The text and its SHA-256 are committed before any sample is exported.

**Amendment D74 (after a failed gate):** the `boilerplate` rule was a hard filter in the first version of this file. It removed 935 calls and 27 ATT&CK prompts for a mild flaw, and the ATT&CK leaf gate failed (74.8% against the limit of 75.8%). It is now a selection preference (rank 2 below). All other filters stay. The gate stays at 5 points. Two other rules were also corrected on the owner's request: `narrower_child` flagged 168 calls, nearly all of them the sentence "no detail defining a narrower child, so the broader X", which is correct; it now flags only a chosen ID that is called a narrower child and also the broader ID in the same trace. `self_relation` ignored context in 7 calls where a first mention sat inside "sub-technique of X" or "child of X/Y".

## Hard filters (a trace that trips one is rejected)
Round 1 (unchanged): D68 format, valid ID, exact gold, length and leakage; the 6-word instruction-copy rule; version meta-talk; wrong ID name, wrong parent or wrong broader/narrower claim against the pinned graph; loops; self-correction markers; speculation about older or current versions; a parent ID called "the most specific".

Round 2 (new, seven hard filters):
1. `parent_no_children`: "X is a parent ..." where X has no children in the pinned graph.
2. `bad_descendants`: "children/descendants of X (e.g., Y)" where Y is not under X, or Y is X.
3. `self_relation`: an ID listed as its own child or parent.
4. `narrower_child`: the chosen ID is called a "narrower child" ("a narrower child like X", "X is a narrower child") and is also called the broader or parent ID in the same trace.
5. `no_id`: the think block names no ID at all (neither the chosen ID nor a candidate ID).
6. `first_person`: "I'll", "I will" or "Let me".
7. `however_but`: two or more of "however" (anywhere) or "But" (sentence start).

**Not a filter (D74):** `boilerplate`: "No sub-technique / child / more specific / narrower ... detail is named / stated / given" while the chosen ID has no children in the pinned graph. It is a selection preference (rank 2).

## Definitions
- **Relation claim:** a sentence with a relation word (child, children, parent, descendant, broader, narrower, more specific, more general) and at least one ID or one resolvable pinned name (a pinned name of 10 or more characters, matched in lower case). A sentence with no ID or name is not a claim.
- **Verified:** the sentence has at least two distinct IDs and some pair of them is related in the pinned graph (a path in either direction). Otherwise the claim is **unverifiable** (this includes a claim that names only one ID).
- **Hedge words:** however, but, although, though, arguably, perhaps, possibly, probably, likely, might, maybe, seem(s), appear(s), could be, still, yet, nevertheless, caution (case-insensitive, counted by occurrence in the think block).
- **Description span:** a verbatim run of 4 or more words (lower case, letters and digits) from the item description appears in the think block.

## Selection
For each prompt, among the traces that pass all hard filters (distinct text), choose up to 2 by this order, each key compared in turn:
1. no unverifiable relation claim (zero unverifiable claims first);
2. no boilerplate on a leaf (D74);
3. has a description span;
4. fewer hedge words;
5. shorter think block (Qwen tokens);
6. lowest sample index.

## Gates (D73, unchanged; a failed gate is reported, no rule is loosened)
- Prompts with a trace: at least 1,397 (v1).
- Leaf coverage: ATT&CK at least 75.8% and CWE at least 79.3% (v1 80.8% and 84.3%, less 5 points).
- All six audit criteria at 95 of 100 or above.
- The owner's fresh read of 30 traces finds at most 3 clear failures.
