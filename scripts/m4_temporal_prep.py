"""M4: write the temporal ATT&CK candidates (usable, before stage 2b) with gold tactics and source-date flag, locally.

Output goes to outputs/m4_draft (git-ignored). Nothing is drawn here.
"""

import datetime
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from m4_counts import ATTACK, RAW  # noqa: E402
from m4_temporal import CUTOFF, candidates  # noqa: E402
from m4_temporal_dates import source_date  # noqa: E402

from ctirl.rewards.graph import load_attack_graph  # noqa: E402


def main():
    g20 = load_attack_graph(RAW / ATTACK["20.1"])
    cut = datetime.date.fromisoformat(CUTOFF)
    rows = []
    for v in candidates():
        dated = [d for d in map(source_date, v["refs"]) if d]
        newest = max(dated) if dated else None
        rows.append(
            {
                "id": v["id"],
                "text": v["text"],
                "label": v["tech"],
                "kind": v["kind"],
                "tactics": sorted(g20.nodes[v["tech"]]["tactics"]),
                "created": v["created"],
                "newest_source": newest.isoformat() if newest else None,
                "source_flag": "after" if newest and newest >= cut else ("before" if newest else "undated"),
            }
        )
    out = ROOT / "outputs/m4_draft/temporal_candidates.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "candidates written to", out)


if __name__ == "__main__":
    main()
