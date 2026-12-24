# M5 v2.1 rule: false single-ID relation claims (D76, 2026-12-24)

Written after the owner's v3 read and the D75 audit, before any computation with this rule. v2 stays frozen (SHA-256 `b78e4402...`). This rule only builds a v2.1 candidate; nothing is frozen. All earlier hard filters and the D74 selection order are unchanged.

## What it rejects
A **single-ID relation claim** is a sentence of the think block (split after `.`, `!`, `?`) that names exactly one distinct ID or pinned name (names of 10 or more characters, lower case, as in D73), and in which a relation phrase is attached to that ID. **Attached** means one of:
- after the phrase: the phrase, then optionally a comma, then optionally `such as`, `like`, `e.g.`, `i.e.`, `for example`, `including`, `named`, `called`, a parenthesis, then optionally `the`, `a`, `an`, `CWE`, `technique`, `weakness`, `class`, `ID`, then the ID or name. Nothing else may sit between them. ("no detail defining a narrower child, so the broader CWE-190" is therefore not a claim about a child.)
- before the phrase: the ID or name, optionally a parenthesis, optionally `is`, `are`, `as`, `being`, `would be`, then optionally `a`, `an`, `the`, `broad`, `broader`, then the phrase.

Phrases: DOWN (the ID is below something) = `more specific`, `narrower`, `child`, `children`, `descendant(s)`, `sub-technique(s)`, `subtype(s)`, `variant(s)`. UP (the ID is above something) = `broader`, `more general`, `more generic`, `parent`.

**Negation:** a phrase with `not`, `no`, `n't`, `never`, `nor`, `neither` or `without` within the 30 characters before it is skipped ("X is not a child").

**Anchors:** the chosen ID (the answer) and every ID named anywhere in the same think block, except the ID being checked, in the same graph (CWE views 1000 and 1003, or ATT&CK techniques and sub-techniques, the graphs the rewards use).

**False claim (hard reject):**
- DOWN: the ID is not a descendant of any anchor. With no anchor the claim cannot be checked and passes.
- UP: the ID has no descendants in the pinned graph, or the ID is not the chosen ID and is not an ancestor of any anchor. (A chosen ID called "the broader CWE-190" is correct if it has children; that is the normal sentence for a parent-level label.)

An ID or name not in the pinned ontology is not judged here (D73 already handles it).

## Review step (D76)
Before applying the rule, 20 flagged sentences are read by hand. If the rule flags correct sentences, it is narrowed and the change is recorded below as an amendment, with a new hash, before the narrowed rule is applied.

## Gates (unchanged, D73)
Prompts with a trace at least 1,397; ATT&CK leaf coverage at least 75.8%; CWE leaf at least 79.3%. A failed gate is reported and no rule is loosened. v2.1 is not frozen until the owner has read a fresh 30 (at most 3 clear failures) and the audit passes.

## Amendment A1 (2026-12-24, after the review of 20 flagged sentences)
The first version of this rule (the text above, hash `eca67e2d...`) flagged 1,156 kept calls. I read 20 flagged sentences: **0 of 20 were false claims.** 16 were UP claims ("so choose the broader CWE-502", "the broader technique T1105"): the trace calls its own answer broader, relative to children it does not name, and a single-ID check cannot test that (the leaf cases are the D74 boilerplate preference). One more ("the broader T1003 is also plausible") was correct. 2 were DOWN claims read in the wrong direction ("a T1071 sub-technique" and "the Web Protocols sub-technique" mean a sub-technique of the named ID, not the named ID being one). Narrowed as follows; this section replaces the earlier text wherever they differ:
- **UP claims are dropped.** No broader or parent claim is checked or rejected by this rule.
- **DOWN claims are checked only when the ID comes after the phrase** (`more specific child such as X`, `children like X`, `narrower child X`, `sub-technique T1234.001`), with the same "attached" wording as above. The "ID, then phrase" form (`X is a child`, `the X sub-technique`) is dropped.
- Everything else is unchanged: one ID or name per sentence, the same negation skip, the same anchors, DOWN false if the ID is under no anchor, no anchor means pass.
The narrowed rule is reviewed again (a fresh 20 flagged sentences) before it is applied.

## Amendment A2 (2026-12-24, after the second review of 20 flagged sentences)
With A1 the rule flagged 84 kept calls. I read 20 flagged sentences: **6 were false claims** (a technique called a sub-technique, T1041 and T1119; a rejected candidate called a "specific child" that is not under the answer, CWE-476 under CWE-20, CWE-918 under CWE-611, CWE-122 under CWE-190, T1547.001 under T1112) and **14 were correct sentences flagged wrongly**: the chosen ID is called "the more specific child" or "the sub-technique" of a parent the trace never names (T1218.011, T1543.003, T1021.001, T1562.004, T1505.003, ...), so no named anchor can be its parent. Narrowed again; this section replaces the earlier text wherever they differ:
- **The named ID is not the chosen ID** (a candidate called a child or more specific): as before, false if it is under no anchor (anchors: the chosen ID and every other ID in the trace, same graph; no anchor means pass).
- **The named ID is the chosen ID:** only the phrases `child`, `children`, `descendant(s)`, `sub-technique(s)`, `subtype(s)`, `variant(s)` are checked ("more specific" and "narrower" are dropped), and the claim is false only if the chosen ID has **no parent at all** in the pinned graph (a technique called a sub-technique, a root weakness called a child). The parent need not be named.
The rule is reviewed a third time (a fresh 20 flagged sentences) before it is applied.

## Amendment A3 (2026-12-24, implementation fix and a third narrowing)
**Implementation bug, found when the rule flagged none of the owner's 30 read items or the 100 audited traces:** the code that matches "such as", "like", "e.g." between the phrase and the ID did not allow the space before the marker, so those forms never matched. The rule text above already allowed them; only the code was wrong. The reviews under A1 and A2 therefore covered only the direct form ("the specific child CWE-476"). The code is fixed (the rule text is unchanged for this part), which raises the flagged calls from 14 to 66.
**Review of 20 of the 66:** 17 were false claims (a candidate called "a more specific child such as X" that is under no anchor: CWE-191, 827, 470, 863, 646, 602, 1022, 565, 88, 915, 345, 1275, 862, 122; T1119 called a sub-technique), and 3 were correct sentences about the chosen ID having no children ("rather than any sub-technique (T1082 has none)", "child sub-technique (T1489 has none)", "a child such as T1082 sub-techniques").
**Narrowing:** when the named ID is the chosen ID, the claim is skipped if the sentence contains `none`, `has no`, `have no`, or the ID is directly followed by `sub-techniques`, `children`, `variants` or `subtypes`. Nothing else changes. The rule is reviewed a fourth time on a fresh 20 before it is applied.

## Amendment A4 (2026-12-24, last narrowing)
Fourth review of 20 flagged sentences (59 flagged calls with A3): **19 false claims, 1 correct sentence** ("a sub-technique such as T1082's children": the possessive names the answer's own children). Two of the 19 are reversed relations (CWE-345 called a child of CWE-494, CWE-672 called a child of CWE-416; both are the parents). Narrowing: when the named ID is the chosen ID, the claim is also skipped if the ID is directly followed by `'s` or `\u2019s`. This only removes flags. No further review is done before the run; the flagged calls are counted and 20 of them are read again after the run (see the report).
