# ruff: noqa: E501
"""M4 freeze: write the five partition files, the expected-count file and the hash manifest (D65).

Partition files (IDs, labels, metadata, text hashes; no text) go to data/m4/pools/ (git-ignored, local until M13) and are
made read-only. The expected counts are read from the approved tables in reports/M4.md, not from the data, so
`scripts/verify_frozen.py` compares the frozen files with what the owner approved. Only the manifest and the
expected-count file are committed. Refuses to run if the partition files already exist (a later change is an amendment).
"""

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["holdout", "temporal", "validation", "sft", "grpo"]


def table(text: str, title: str) -> list[list[str]]:
    start = text.index(title)
    rows = []
    for line in text[start:].split("\n")[1:]:
        if line.startswith("|"):
            rows.append([c.strip() for c in line.strip("|").split("|")])
        elif rows:
            break
    return rows[2:] if title.startswith("**") else rows[1:]  # a bold title sits above its header row


def expected_from_report(root: Path = ROOT) -> dict:
    text = (root / "reports/M4.md").read_text()
    out = {n: {"tactics": {}, "roots": {}, "groups": {}, "group_techniques": {}} for n in NAMES}
    for row in table(text, "| Pool | Items (NVD / ATT&CK)"):
        total, nvd, attack = (int(x.replace(",", "")) for x in re.match(r"([\d,]+) \(([\d,]+) / ([\d,]+)\)", row[1]).groups())
        out[row[0]] |= {"total": total, "nvd": nvd, "attack": attack, "cwe_labels": int(row[2]), "techniques": int(row[3])}
    for row in table(text, "**Technique groups:"):
        for name, cell in zip(NAMES, row[1:], strict=True):
            m = re.match(r"(\d+)(?: \((\d+)\))?", cell)
            if int(m.group(1)):
                out[name]["groups"][row[0]] = int(m.group(1))
                out[name]["group_techniques"][row[0]] = int(m.group(2))
    four = ["holdout", "validation", "sft", "grpo"]
    for row in table(text, "**ATT&CK items per tactic, v17.1 names"):
        for name, cell in zip(four, row[1:], strict=True):
            if int(cell.replace(",", "")):
                out[name]["tactics"][row[0]] = int(cell.replace(",", ""))
    for row in table(text, "**Temporal split: ATT&CK items per gold tactic"):
        out["temporal"]["tactics"][row[0]] = int(row[1])
    for row in table(text, "**NVD items per CWE root branch"):
        for name, cell in zip(NAMES, row[1:], strict=True):
            if int(cell.replace(",", "")):
                out[name]["roots"][row[0]] = int(cell.replace(",", ""))
    return out


def main(root: Path = ROOT) -> int:
    DEST = root / "data/m4/pools"
    if DEST.exists():
        print("data/m4/pools exists: a later change is a logged amendment, not a re-freeze")
        return 1
    full = json.loads((root / "outputs/m4_draft/pools_full.json").read_text())
    DEST.mkdir(parents=True)
    lines = []
    for name in NAMES:
        path = DEST / f"{name}.json"
        path.write_text(json.dumps(full[name], indent=1, sort_keys=True) + "\n")
        path.chmod(0o444)
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root)}")
    expected = root / "data/manifests/m4_expected_counts.json"
    expected.write_text(json.dumps(expected_from_report(root), indent=1, sort_keys=True) + "\n")
    expected.chmod(0o444)
    lines.append(f"{hashlib.sha256(expected.read_bytes()).hexdigest()}  {expected.relative_to(root)}")
    manifest = root / "data/manifests/m4_partitions.sha256"
    manifest.write_text("\n".join(lines) + "\n")
    manifest.chmod(0o444)
    print(manifest.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT))  # a path argument rehearses the freeze there
