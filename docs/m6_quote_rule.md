# M6: comparison set, reasoning built by code (D86, 2026-12-25)

Written and hashed before the set is built. Code: `scripts/m6_quote_set.py`. No model is used.

**Rows.** The 2,702 rows of the frozen v2.4 file, in the same order, with the same prompt and the same answer. Only the text inside `<think>` changes.

**Text.** One fixed form for every row, laid out like v2.4:

```
<think>
The text says: "<quote>". This matches <ID>, <official name>.
</think>

<answer><ID></answer>
```

**Quote.** Always a verbatim piece of the description.
1. Words are runs of letters and digits, compared without case. Take the longest run of words that the description shares with the think block of the v2.4 row. If two runs are equally long, take the first one in the description.
2. Copy it from the description, extended on both sides to the next white space, so that no token is cut. Then strip white space, quotes, backticks and the characters `.,;:` from both ends.
3. **No usable quote:** the shared run has fewer than 4 words. Then use the first sentence of the description (it ends at `.`, `!` or `?` followed by white space). If that sentence has fewer than 4 words, use the whole description. In both cases stop after 30 words. The number of these rows is reported.
4. A quote that contains one of the four answer tags stops the build.

**Official name.** The pinned name: CWE 4.17, or ATT&CK v17.1. A sub-technique has the form that MITRE shows, "Command and Scripting Interpreter: PowerShell".

**Not done.** No row is dropped or added. If both rows of a prompt give the same text, both stay, so that each prompt has the same weight and both runs have the same number of steps. The number is reported.

**Checks before the file is written.** The hash of the v2.4 file; the same IDs, sample numbers and answers in the same order; every quote is a substring of its description; the format reward of every row is +0.5.

**Limits.** The quote is chosen with the help of the teacher's text, so this set is not fully independent of the teacher. The reasoning states a match and gives no argument for it.
