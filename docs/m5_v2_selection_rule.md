# M5 v2 trace selection rule, round 2 (D73, 2026-12-24)

Written after the owner read `independent_read_30_v2.txt` (6 clear failures). That file is spent. This rule replaces the earlier selection (lowest sample index among kept traces). The text and its SHA-256 are committed before any sample is exported.

## Hard filters (a trace that trips one is rejected)
Round 1 (unchanged): D68 format, valid ID, exact gold, length and leakage; the 6-word instruction-copy rule; version meta-talk; wrong ID name, wrong parent or wrong broader/narrower claim against the pinned graph; loops; self-correction markers; speculation about older or current versions; a parent ID called "the most specific".

Round 2 (new):
1. `parent_no_children`: "X is a parent ..." where X has no children in the pinned graph.
2. `bad_descendants`: "children/descendants of X (e.g., Y)" where Y is not under X, or Y is X.
3. `self_relation`: an ID listed as its own child or parent.
4. `narrower_child`: the chosen ID is called a "narrower child" in the same sentence.
5. `no_id`: the think block names no ID at all (neither the chosen ID nor a candidate ID).
6. `first_person`: "I'll", "I will" or "Let me".
7. `however_but`: two or more of "however" (anywhere) or "But" (sentence start).
8. `boilerplate`: "No sub-technique / child / more specific / narrower ... detail is named / stated / given" while the chosen ID has no children in the pinned graph.

## Definitions
- **Relation claim:** a sentence with a relation word (child, children, parent, descendant, broader, narrower, more specific, more general) and at least one ID or one resolvable pinned name (a pinned name of 10 or more characters, matched in lower case). A sentence with no ID or name is not a claim.
- **Verified:** the sentence has at least two distinct IDs and some pair of them is related in the pinned graph (a path in either direction). Otherwise the claim is **unverifiable** (this includes a claim that names only one ID).
- **Hedge words:** however, but, although, though, arguably, perhaps, possibly, probably, likely, might, maybe, seem(s), appear(s), could be, still, yet, nevertheless, caution (case-insensitive, counted by occurrence in the think block).
- **Description span:** a verbatim run of 4 or more words (lower case, letters and digits) from the item description appears in the think block.

## Selection
For each prompt, among the traces that pass all hard filters (distinct text), choose up to 2 by this order, each key compared in turn:
1. no unverifiable relation claim (zero unverifiable claims first);
2. has a description span;
3. fewer hedge words;
4. shorter think block (Qwen tokens);
5. lowest sample index.

## Gates (D73, unchanged; a failed gate is reported, no rule is loosened)
- Prompts with a trace: at least 1,397 (v1).
- Leaf coverage: ATT&CK at least 75.8% and CWE at least 79.3% (v1 80.8% and 84.3%, less 5 points).
- All six audit criteria at 95 of 100 or above.
- The owner's fresh read of 30 traces finds at most 3 clear failures.
