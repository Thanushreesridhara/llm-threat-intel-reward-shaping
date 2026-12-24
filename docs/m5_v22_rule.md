# M5 v2.2 rule: false relation claims in sentences that name two or more IDs (D77, 2026-12-24)

Written before any computation with this rule. It extends D76 (`docs/m5_v21_rule.md`, unchanged, still a hard reject). v2 stays frozen and v2.1 stays unfrozen. All earlier hard filters and the D74 selection order are unchanged, except for the pre-registered fallback below. **In-sample:** the rule was written after the owner's v3 read and the D75 audit, and with the sentences of the 9 audited wrong relations in view.

## Scope
A sentence of the think block (split after `.`, `!`, `?`, as in D76) that has a relation word and names two or more distinct IDs or pinned names (same mention test as D76, so D76 and D77 never judge the same sentence). Relation words: the D76 DOWN phrases, plus `parent`, `broader`, `more general`, `more generic`. Only literal IDs are judged; a pinned name counts towards the two but is not judged. An ID followed by its name, in parentheses or in Title Case, counts as one item. A **list** is IDs joined by `,`, `and`, `or`, `/`. A comma-only list counts only up to its first item unless it closes a parenthesis. An item after `and` that starts a new clause (followed by `is`, `covers`, `describes`, `fits`, `applies`, ...) is not in the list.

"Child word" below means child, children, descendant(s), sub-technique(s), subtype(s) or variant(s), with optional adjectives such as "more specific" or "narrower".

## Stated relations that are checked
Explicit (both ends are in the sentence). The lower ID must be a descendant of the upper ID:
- E1: `LIST is/are/as (a) child word of/under B`. A singular child word takes only the nearest ID, a plural one takes the whole list. Also `child word LIST of B`.
- E2: `A is (the) parent of LIST`; `A is broader / more general than LIST`; `A is more specific / narrower than B`.
- E3: `A ... and its child word LIST`, `A's child word LIST` (A is the nearest ID before "its", no other ID and no `;` between, at most 80 characters); `A and its (broader) parent B`; `LIST and their parent B`.
- E4: `child word of B such as / like / e.g. / including / ( LIST`.

Implicit (only the lower end is stated). Anchors as in D76: the chosen ID and every other ID in the think block, same graph:
- I1: `child word such as LIST`, `child word LIST`, `more specific LIST`, `narrower LIST` (the D76 "attached" wording).
- I2: `LIST is/are/as (a/the) child word`, with the verb or "as" required and no `of`/`under` after it. A singular child word takes only the nearest ID.
- For I1 and I2, an ID that is not the chosen ID is false if it is under no anchor (no anchor means pass). If the ID is the chosen ID, A2 applies: child words only, false only if it has no parent at all.

"The broader X", "the parent X" and "X is the broad parent" with no stated partner are not checked (D76, A1).

## Skips (the same as A1 to A4)
- Negation: `not`, `no`, `n't`, `never`, `nor`, `neither`, `without` within the 30 characters before the relation phrase.
- The chosen ID in an implicit claim: skipped if the sentence has `none`, `has no` or `have no`, or if the ID is directly followed by `sub-techniques`, `children`, `variants`, `subtypes` or `'s`.
- An ID that is not in the pinned graph, or a pair from two different graphs, is not judged.

A sentence is **false** if any stated relation in it fails. A sentence in scope from which no relation can be read is **not flagged**; the number of such sentences is reported.

## Use
1. Up to three amendments, each recorded here with a new hash committed before the next run. 20 flagged sentences are read by hand after each version. No adjusting after the third.
2. The final rule is applied as a **hard reject** on top of D76.
3. **Pre-registered fallback:** if that fails any coverage gate, the rule is applied instead as the **first selection preference** (before "no unverifiable relation claim"), as in D74, and that is reported. D76 stays a hard reject.

## Gates (unchanged)
Prompts with a trace at least 1,397; ATT&CK leaf coverage at least 75.8%; CWE leaf coverage at least 79.3%. The candidate is not frozen until the owner has read a fresh 30.

## Amendment 1 (2026-12-24, after 20 flagged sentences of the first version)
First version (hash `8dacbc09...`): 371 of 7,996 kept calls flagged; **10 of 20 read were real false claims, 10 were not.** All 10 had one cause: the list after the child word took in the next, separate candidate ("CWE-89 and its child CWE-564, or CWE-943"; "T1204, with child T1204.002, and T1059"). Changes, for lists that come **after** the relation phrase:
- After a **singular** child word with no marker (`such as`, `like`, `e.g.`, `including`, ...), only the first ID is taken.
- In every other such list, `, and` or `, or` (comma plus conjunction) ends the list, unless an earlier item was joined by a bare comma ("X, Y, or Z" is one list).
- `child word LIST of B` (E1) takes a single ID, not a list.
