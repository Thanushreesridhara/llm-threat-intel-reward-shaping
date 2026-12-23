"""Measure sentence length in a Markdown file against two Simplified Technical English limits.

  ste_check.py docs/ARCHITECTURE.md [--descriptive 25] [--procedure 20]

Procedure steps are the items of numbered lists. Descriptive sentences are the sentences of paragraphs and bullet items.
Skipped: fenced code (including Mermaid), tables, headings, blank lines. Counting rules:
- a backticked span counts as one word, so identifiers, flags, paths and commands stay whole;
- a Markdown link counts as its link text; emphasis marks are removed;
- a sentence ends at . ! or ? followed by a space and a capital letter, a backtick or a bracket (not after "e.g." or "Dr.");
- a numbered item is one step even if it holds more than one sentence; its length is the whole item.
Prints the two shares and every sentence over its limit with the line number and word count.
"""

# ruff: noqa: E501
import argparse
import re
import sys
from pathlib import Path

ABBREV = ("e.g.", "i.e.", "Dr.", "vs.", "etc.", "No.")


def clean(text: str) -> str:
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"`([^`]*)`", lambda m: m.group(1).replace(" ", "\u00a0") or "x", text)
    return text.replace("**", "").replace("*", "")


def words(text: str) -> int:
    return len(clean(text).split())


def sentences(text: str) -> list[str]:
    out, start = [], 0
    for m in re.finditer(r"[.!?](?=\s+[A-Z`(\[\"'])", text):
        end = m.end()
        if text[:end].endswith(ABBREV) or re.search(r"\b[A-Z]\.$", text[:end]):
            continue
        out.append(text[start:end].strip())
        start = end
    tail = text[start:].strip()
    return out + ([tail] if tail else [])


def collect(path: Path):
    desc, steps = [], []
    in_code, para, para_line = False, [], 0

    def flush():
        nonlocal para
        if para:
            for s in sentences(" ".join(para)):
                desc.append((para_line, s))
        para = []

    for n, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.rstrip()
        if line.lstrip().startswith("```"):
            flush()
            in_code = not in_code
            continue
        if in_code or not line.strip() or line.startswith("#") or line.lstrip().startswith("|"):
            flush()
            continue
        numbered = re.match(r"\s*\d+\.\s+(.*)", line)
        bullet = re.match(r"\s*[-*]\s+(.*)", line)
        if numbered:
            flush()
            steps.append((n, numbered.group(1)))
        elif bullet:
            flush()
            para_line = n
            para = [bullet.group(1)]
            flush()
        else:
            if not para:
                para_line = n
            para.append(line.strip())
    flush()
    return desc, steps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("file", type=Path)
    ap.add_argument("--descriptive", type=int, default=25)
    ap.add_argument("--procedure", type=int, default=20)
    a = ap.parse_args()
    desc, steps = collect(a.file)
    for label, items, limit in (("descriptive sentences", desc, a.descriptive), ("procedure steps", steps, a.procedure)):
        over = [(n, words(s), s) for n, s in items if words(s) > limit]
        share = 100 * (len(items) - len(over)) / max(len(items), 1)
        print(f"{label}: {len(items)} counted, {len(items) - len(over)} at {limit} words or fewer = {share:.1f}%; over the limit: {len(over)}")
        for n, w, s in over:
            print(f"  line {n}, {w} words: {s[:160]}{'...' if len(s) > 160 else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
