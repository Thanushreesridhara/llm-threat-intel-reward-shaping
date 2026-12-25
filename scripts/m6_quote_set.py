"""D86: the comparison SFT set. Same rows and answers as v2.4; the reasoning is a verbatim quote plus the official ID name. Rule: docs/m6_quote_rule.md.

  m6_quote_set.py --build   write outputs/m6/sft_quote_v24.jsonl (local, read-only) and its manifest; refuses if the rule or code is not committed
  m6_quote_set.py --check   verify the file against the manifest and against a fresh build
"""

# ruff: noqa: E501
import argparse
import hashlib
import json
import os
import re
import statistics as st
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
SOURCE, SOURCE_MANIFEST = ROOT / "outputs/m5_v2/sft_traces_v24.jsonl", ROOT / "data/manifests/m5_sft_traces_v24.json"
OUT, MANIFEST = ROOT / "outputs/m6/sft_quote_v24.jsonl", ROOT / "data/manifests/m6_sft_quote_v24.json"
RULE_FILES = ["docs/m6_quote_rule.md", "scripts/m6_quote_set.py"]
MIN_WORDS, MAX_WORDS = 4, 30
TAGS = ("<think>", "</think>", "<answer>", "</answer>")
_WORD = re.compile(r"[A-Za-z0-9]+")
_EDGE = " \t\r\n.,;:\"'`\u201c\u201d\u2018\u2019"


def shared_run(description: str, think: str) -> tuple[str, int]:
    """(quote, words in the run): the longest run of words of the description that the think block has too."""
    d, t = list(_WORD.finditer(description)), [m.group(0).lower() for m in _WORD.finditer(think)]
    words = [m.group(0).lower() for m in d]
    best, end, prev = 0, 0, [0] * (len(words) + 1)
    for w in t:
        cur = [0] * (len(words) + 1)
        for j, x in enumerate(words, 1):
            if x == w:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best or (cur[j] == best and j < end):
                    best, end = cur[j], j
        prev = cur
    if not best:
        return "", 0
    a, b = d[end - best].start(), d[end - 1].end()
    while a > 0 and not description[a - 1].isspace():
        a -= 1
    while b < len(description) and not description[b].isspace():
        b += 1
    return description[a:b].strip(_EDGE), best


def first_sentence(description: str) -> str:
    text = description.strip()
    m = re.search(r"[.!?](?=\s)", text)
    s = text[: m.end()] if m else text
    if len(_WORD.findall(s)) < MIN_WORDS:
        s = text
    tokens = list(re.finditer(r"\S+", s))
    return s[: tokens[min(len(tokens), MAX_WORDS) - 1].end()].strip(_EDGE)


def quote_of(description: str, think: str) -> tuple[str, bool]:
    """(quote, usable): usable is False if the fallback of the rule was needed."""
    q, n = shared_run(description, think)
    usable = n >= MIN_WORDS
    q = q if usable else first_sentence(description)
    if not q or q not in description or any(tag in q for tag in TAGS):
        raise ValueError("no verbatim quote without an answer tag")
    return q, usable


def trace_of(quote: str, answer: str, name: str) -> str:
    return f'<think>\nThe text says: "{quote}". This matches {answer}, {name}.\n</think>\n\n<answer>{answer}</answer>'


def rows_from(source: list[dict], items: dict, names: dict) -> tuple[list[dict], list[bool]]:
    from ctirl.rewards.format import VALID, reward_format

    out, usable = [], []
    for t in source:
        item = items[t["id"]]
        think = re.search(r"<think>(.*?)</think>", t["trace"], re.DOTALL).group(1)
        answer = re.search(r"<answer>(.*?)</answer>", t["trace"], re.DOTALL).group(1)
        assert answer == item["gold"], "the answer differs from the label"
        q, ok = quote_of(item["text"], think)
        trace = trace_of(q, answer, names[answer][-1])
        assert reward_format(trace) == VALID
        out.append({"id": t["id"], "sample": t["sample"], "trace": trace, "source": "m6-quote"})
        usable.append(ok)
    return out, usable


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make() -> tuple[str, dict]:
    import m5_full as M
    import m5_rules as R

    want = json.loads(SOURCE_MANIFEST.read_text())["sha256"]
    if sha(SOURCE) != want:
        raise SystemExit("the v2.4 file does not match its manifest")
    source = [json.loads(x) for x in SOURCE.read_text().splitlines()]
    items = {r["id"]: r for r in M.all_rows()}
    rows, usable = rows_from(source, items, R.ontology()[0])
    body = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    texts = Counter((r["id"], r["trace"]) for r in rows)
    words = [len(re.search(r"<think>(.*?)</think>", r["trace"], re.DOTALL).group(1).split()) for r in rows]
    rec = {"file": "outputs/m6/sft_quote_v24.jsonl (local, not committed)", "sha256": hashlib.sha256(body.encode()).hexdigest(), "rows": len(rows), "prompts": len({r["id"] for r in rows}),
           "built_from": want, "rows_without_a_usable_quote": usable.count(False), "how_handled": "first sentence of the description, at most 30 words (docs/m6_quote_rule.md)",
           "rows_without_a_usable_quote_by_family": dict(Counter(items[r["id"]]["family"] for r, ok in zip(rows, usable, strict=True) if not ok)),
           "prompts_where_both_rows_are_equal": sum(n == 2 for n in texts.values()), "think_words_median_and_max": [st.median(words), max(words)],
           "rule_sha256": sha(ROOT / RULE_FILES[0]), "code_sha256": sha(ROOT / RULE_FILES[1])}
    return body, rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        body, rec = make()
        old = json.loads(MANIFEST.read_text())
        ok = sha(OUT) == old["sha256"] == rec["sha256"]
        print("comparison set", "MATCHES" if ok else "DIFFERS FROM", "its manifest and a fresh build")
        return 0 if ok else 1
    if a.build:
        if subprocess.run(["git", "status", "--porcelain", *RULE_FILES], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip():
            print("the rule or its code is not committed; nothing built")
            return 1
        if OUT.exists() or MANIFEST.exists():
            print("the set or its manifest exists; not overwritten")
            return 1
        body, rec = make()
        OUT.parent.mkdir(parents=True, exist_ok=True)
        for path, text in ((OUT, body), (MANIFEST, json.dumps(rec, indent=1) + "\n")):
            path.write_text(text)
            os.chmod(path, 0o444)
        print(json.dumps(rec, indent=1))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
