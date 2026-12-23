"""M4: counts of ATT&CK temporal-split candidates (procedure examples new in v20.1) by how their technique changed.

Candidates are `uses` relationships with a description that exist in the v20.1 bundle and not in the v17.1 bundle,
pointing at a technique active in v20.1. Nothing is drawn or frozen here (DECISIONS.md D54, D60).
"""

# ruff: noqa: E501
import collections
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import json  # noqa: E402

from m4_counts import ATTACK, RAW  # noqa: E402
from m4_dedup import SW_RE, test_items  # noqa: E402
from m4_pools import LINK, MIN_WORDS, norm  # noqa: E402

from ctirl.rewards.graph import load_attack_graph  # noqa: E402

CUTOFF = "2025-06-01"


def relations(version):
    bundle = json.loads((RAW / ATTACK[version]).read_text())["objects"]
    ext, active = {}, set()
    for o in bundle:
        for r in o.get("external_references", []):
            if r.get("source_name") == "mitre-attack":
                ext[o["id"]] = r["external_id"]
        if o.get("type") == "attack-pattern" and not (o.get("revoked") or o.get("x_mitre_deprecated")):
            active.add(o["id"])
    out = {}
    for o in bundle:
        if (
            o.get("type") == "relationship"
            and o.get("relationship_type") == "uses"
            and o.get("description")
            and not (o.get("revoked") or o.get("x_mitre_deprecated"))
            and o["target_ref"] in active
        ):
            text = re.sub(r"\s+", " ", LINK.sub(r"\1", re.sub(r"\(Citation: [^)]*\)", "", o["description"]))).strip()
            out[o["id"]] = {
                "id": o["id"],
                "text": text,
                "tech": ext[o["target_ref"]],
                "source": ext.get(o["source_ref"], "?"),
                "created": o["created"][:10],
                "refs": [r.get("description", "") for r in o.get("external_references", []) if r.get("source_name")],
            }
    return out


def build(verbose=True):
    """Return the usable candidates (before stage 2b), each with its technique kind; print the tables if verbose."""
    g17, g19, g20 = (load_attack_graph(RAW / ATTACK[v]) for v in ("17.1", "19.2", "20.1"))
    act = lambda g: {n for n, d in g.nodes(data=True) if not (d["revoked"] or d["x_mitre_deprecated"])}  # noqa: E731
    a17 = act(g17)
    changed = {n for n in a17 if n in g19 and n in act(g19) and g19.nodes[n]["tactics"] != g17.nodes[n]["tactics"]}
    unchanged = {n for n in a17 if n in act(g20) and g20.nodes[n]["tactics"] == g17.nodes[n]["tactics"]}
    gone = a17 - act(g20)
    r17, r20 = relations("17.1"), relations("20.1")
    new = {k: v for k, v in r20.items() if k not in r17}
    test_sw = {m for _, _, u in test_items() for m in SW_RE.findall(u)}
    say = print if verbose else (lambda *a, **k: None)
    say(
        f"v20.1 usable relations {len(r20)}; not in v17.1: {len(new)}; "
        f"created on or after {CUTOFF}: {sum(v['created'] >= CUTOFF for v in new.values())}"
    )

    def kind(t):
        if t not in a17:
            return "technique new since v17.1"
        if t in changed:
            return "technique with changed tactic set (195)"
        if t in unchanged:
            return "technique unchanged (468)"
        return "other (v17.1 technique revoked or deprecated later)"

    def table(name, rows):
        if not verbose:
            return
        c = collections.Counter(kind(v["tech"]) for v in rows)
        d = {k: len({v["tech"] for v in rows if kind(v["tech"]) == k}) for k in c}
        print(f"\n{name}: {len(rows)} items")
        for k, n in sorted(c.items(), key=lambda x: -x[1]):
            print(f"  {k}: {n} items on {d[k]} techniques")

    allnew = list(new.values())
    table("all relations new in v20.1", allnew)
    after = [v for v in allnew if v["created"] >= CUTOFF]
    table(f"created on or after {CUTOFF}", after)
    ten = [v for v in after if len(v["text"].split()) >= MIN_WORDS]
    table("... and 10 words or more", ten)
    clean = [v for v in ten if v["source"] not in test_sw]
    table("... and not tied to a test software page", clean)
    seen, dedup = set(), []
    for v in clean:
        if norm(v["text"]) not in seen:
            seen.add(norm(v["text"]))
            dedup.append(v)
    table("... and exact duplicates removed (the usable temporal ATT&CK candidates, before stage 2b)", dedup)
    for v in dedup:
        v["kind"] = kind(v["tech"])
    if not verbose:
        return dedup
    print(
        f"\nTechniques: 195 changed-tactic techniques in total {len(changed)}; v17.1 techniques gone by v20.1 {len(gone)}"
    )
    cov = {
        k: len({v["tech"] for v in dedup if kind(v["tech"]) == k})
        for k in ("technique with changed tactic set (195)", "technique unchanged (468)")
    }
    print("Techniques covered by the usable candidates:", cov)
    top = collections.Counter(v["tech"] for v in dedup if v["tech"] in changed).most_common(5)
    print("Most frequent changed-tactic techniques among them:", top)
    print(
        "Share on the five most frequent changed-tactic techniques:",
        round(sum(c for _, c in top) / max(1, sum(v["tech"] in changed for v in dedup)), 3),
    )

    return dedup


def candidates():
    return build(False)


def main():
    build(True)


if __name__ == "__main__":
    main()
