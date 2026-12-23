"""Check every frozen file against its SHA-256 manifest, and the M4 partitions against the approved counts.

Exits non-zero on any difference. The partition check (D65) needs the local embeddings in outputs/m4_draft and fails if
they are missing: the five partitions must be disjoint by ID and by cosine similarity (below 0.85), none of their
items may be flagged against a benchmark prompt, the counts must equal the approved table
(data/manifests/m4_expected_counts.json), caps must hold, and no temporal-split CVE may sit in another partition.
"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["holdout", "temporal", "validation", "sft", "grpo"]
THRESHOLD, CUTOFF, CAP_SHARE = 0.85, "2025-06-01", 0.03


def verify(manifest: Path, root: Path = ROOT) -> list[str]:
    problems, listed = [], set()
    for line in manifest.read_text().splitlines():
        digest, relative = line.split("  ", 1)
        path = root / relative
        listed.add(path)
        if not path.is_file():
            problems.append(f"missing: {relative}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            problems.append(f"changed: {relative}")
        elif path.stat().st_mode & 0o222:
            problems.append(f"writable: {relative}")
    # A file added beside frozen ones is as much a change as an edited one.
    top = {root.joinpath(*p.relative_to(root).parts[:3]) for p in listed}
    for directory in sorted(d for d in top if d.is_dir()):
        extra = (p for p in directory.rglob("*") if p.is_file() and p not in listed)
        problems += [f"unlisted: {p.relative_to(root)}" for p in extra]
    return problems


def within_pool_duplicates(ids: dict[str, list[str]]) -> list[str]:
    """Permanent check (D65): no id may appear twice inside one partition. The first M4 draw failed exactly this."""
    return [f"duplicate ids inside {n}: {len(v) - len(set(v))}" for n, v in ids.items() if len(v) != len(set(v))]


def verify_partitions(root: Path = ROOT) -> list[str]:
    import collections

    import numpy as np

    pools = {n: json.loads((root / f"data/m4/pools/{n}.json").read_text()) for n in NAMES}
    expected = json.loads((root / "data/manifests/m4_expected_counts.json").read_text())
    problems = []
    ids = {n: [i["id"] for part in ("nvd", "attack") for i in pools[n][part]] for n in NAMES}
    problems += within_pool_duplicates(ids)
    for k, a in enumerate(NAMES):
        for b in NAMES[k + 1 :]:
            common = set(ids[a]) & set(ids[b])
            if common:
                problems.append(f"{a} and {b} share {len(common)} ids")
    # counts equal the approved table
    for n in NAMES:
        p, e = pools[n], expected[n]
        got = {
            "total": len(ids[n]), "nvd": len(p["nvd"]), "attack": len(p["attack"]),
            "cwe_labels": len({i["label"] for i in p["nvd"]}), "techniques": len({i["label"] for i in p["attack"]}),
            "tactics": dict(collections.Counter(t for i in p["attack"] for t in i["tactics"])),
            "roots": dict(collections.Counter(r for i in p["nvd"] for r in i["roots"])),
            "groups": dict(collections.Counter(i["group"] for i in p["attack"])),
            "group_techniques": {g: len({i["label"] for i in p["attack"] if i["group"] == g})
                                 for g in {i["group"] for i in p["attack"]}},
        }
        for key, value in got.items():
            if value != e[key]:
                problems.append(f"{n}: {key} is {value}, approved table says {e[key]}")
        # caps: 3% of the pool per CWE and per technique; temporal 4 per CWE, 3 per technique (4 for new techniques)
        limit_n = 4 if n == "temporal" else int(CAP_SHARE * len(ids[n]))
        for label, c in collections.Counter(i["label"] for i in p["nvd"]).items():
            if c > limit_n:
                problems.append(f"{n}: {label} has {c} items, cap {limit_n}")
        for label, c in collections.Counter(i["label"] for i in p["attack"]).items():
            group = next(i["group"] for i in p["attack"] if i["label"] == label)
            cap = (4 if group == "new" else 3) if n == "temporal" else int(CAP_SHARE * len(ids[n]))
            if c > cap:
                problems.append(f"{n}: {label} has {c} items, cap {cap}")
    # temporal CVEs only in the temporal split; its NVD items all published on or after the cutoff
    for n in NAMES:
        for i in pools[n]["nvd"]:
            if (i["published"] >= CUTOFF) != (n == "temporal"):
                problems.append(f"{n}: {i['id']} published {i['published']} is on the wrong side of the cutoff")
    # similarity: embeddings of every item, local
    out = root / "outputs/m4_draft"
    try:
        matrix = np.concatenate([np.load(out / "pool_embeddings.npy"), np.load(out / "temporal_embeddings.npy")])
        index = {i: k for k, i in enumerate(json.loads((out / "pool_embedding_ids.json").read_text())
                                            + json.loads((out / "temporal_embedding_ids.json").read_text()))}
        flagged = set(json.loads((out / "temporal_flags.json").read_text()))
        for part in json.loads((out / "stage2b_flags.json").read_text()).values():
            flagged |= set(part)
    except FileNotFoundError as error:
        return problems + [f"cannot check similarity, local file missing: {error.filename}"]
    for n in NAMES:
        for i in ids[n]:
            if i not in index:
                problems.append(f"{n}: {i} has no embedding")
            if i in flagged:
                problems.append(f"{n}: {i} is flagged against a benchmark prompt")
    if problems:
        return problems
    block = {n: matrix[[index[i] for i in ids[n]]].astype(np.float32) for n in NAMES}
    for k, a in enumerate(NAMES):
        for b in NAMES[k + 1 :]:
            for start in range(0, len(block[a]), 2000):
                peak = float((block[a][start : start + 2000] @ block[b].T).max())
                if peak >= THRESHOLD:
                    problems.append(f"{a} and {b} have a pair with cosine {peak:.3f} (threshold {THRESHOLD})")
                    break
    return problems


def main() -> int:
    manifests = sorted((ROOT / "data/manifests").glob("*.sha256"))
    if not manifests:
        print("FAIL: no manifests found")
        return 1
    failed = False
    for manifest in manifests:
        problems = verify(manifest)
        print(f"{manifest.name}: {'OK' if not problems else 'FAIL'}")
        for problem in problems[:20]:
            print("  " + problem)
        failed |= bool(problems)
    if (ROOT / "data/manifests/m4_partitions.sha256").exists():
        problems = verify_partitions()
        print(f"m4 partitions (ids, similarity at {THRESHOLD}, counts, caps): {'OK' if not problems else 'FAIL'}")
        for problem in problems[:20]:
            print("  " + problem)
        failed |= bool(problems)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
