"""M4 draft pools: a DRAFT allocation for review. Nothing is frozen or hashed (DECISIONS.md D54, D58).

Rules from the owner (2026-12-23): pools SFT 2,000 / raw GRPO 7,000 / validation 500 / sealed holdout 1,750;
about half the items from ATT&CK procedure examples and half from NVD CVEs, in every pool; at most 3% of a pool's
size per CWE (the same 3% cap is applied per technique as a proposal, not an instruction); procedure texts under
10 words are excluded; every dedup-flagged item and every procedure tied to a test software page is removed.
Pools are disjoint, drawn in a fixed order with seed 42 from items that predate the temporal cutoff (2025-06-01).
Output: counts to `logs/m4_pools.txt`, ids to `outputs/m4_draft/pools_draft.json` (git-ignored, redrawn at the freeze).
"""

# ruff: noqa: E501
import collections
import json
import random
import re
import sys
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from m4_counts import ATTACK, CWE_ZIP, RAW  # noqa: E402
from m4_dedup import CVE_RE, SW_RE, MinHash, bands, load_nvd, report_cves, shingles, test_items  # noqa: E402

from ctirl.rewards.cwe import load_cwe_graph  # noqa: E402
from ctirl.rewards.graph import load_attack_graph  # noqa: E402

SEED, CUTOFF, CAP_SHARE, MIN_WORDS = 42, "2025-06-01", 0.03, 10
POOLS = [("holdout", 1750), ("validation", 500), ("sft", 2000), ("grpo", 7000)]  # drawn in this order
LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
OUT = ROOT / "outputs/m4_draft"
STAGE2B = OUT / "stage2b_flags.json"
RARE = {"reconnaissance", "impact", "lateral-movement"}  # pooled as one "rare-tactics" group (D60)
FLOORS = {"sft": 40, "grpo": 200}  # rare-tactic ATT&CK items reserved for these pools before the holdout is drawn
SIM_THRESHOLD = 0.85  # fixed after the hand check (D63); also reported at 0.90 and 0.95
PRIORITY = ["holdout", "temporal", "validation", "sft", "grpo"]  # the temporal split ranks after the holdout (D64)
TEMPORAL_ATTACK = {"changed": (180, 3), "unchanged": (192, 3), "new": (78, 4)}  # group: (target, cap per technique)
TEMPORAL_NVD = (150, 4)  # target, cap per CWE (3% of 150, rounded down)
GROUP = {"technique with changed tactic set (195)": "changed", "technique unchanged (468)": "unchanged",
         "technique new since v17.1": "new"}


def procedures():
    """Procedure examples from ATT&CK v17.1 with ids, cleaned text and the source object's ATT&CK ID."""
    bundle = json.loads((RAW / ATTACK["17.1"]).read_text())["objects"]
    ext, active = {}, set()
    for o in bundle:
        for r in o.get("external_references", []):
            if r.get("source_name") == "mitre-attack":
                ext[o["id"]] = r["external_id"]
        if o.get("type") == "attack-pattern" and not (o.get("revoked") or o.get("x_mitre_deprecated")):
            active.add(o["id"])
    rows = []
    for o in bundle:
        if (
            o.get("type") == "relationship"
            and o.get("relationship_type") == "uses"
            and o.get("description")
            and not (o.get("revoked") or o.get("x_mitre_deprecated"))
            and o["target_ref"] in active
        ):
            text = LINK.sub(r"\1", re.sub(r"\(Citation: [^)]*\)", "", o["description"]))
            rows.append(
                {
                    "id": o["id"],
                    "text": re.sub(r"\s+", " ", text).strip(),
                    "label": ext[o["target_ref"]],
                    "source": ext.get(o["source_ref"], "?"),
                    "created": o["created"][:10],
                }
            )
    return rows


def norm(text):
    return re.sub(r"\s+", " ", text.strip().lower())


def allocate(available, quota, cap):
    """Shares proportional to availability, no label above `cap` or its availability, rounded by largest remainder."""
    limit = {k: min(cap, n) for k, n in available.items() if n > 0}
    fixed, free = {}, dict(limit)
    quota = min(quota, sum(limit.values()))
    while True:  # water-filling: labels whose share exceeds their limit are fixed at it
        room = quota - sum(fixed.values())
        total = sum(available[k] for k in free)
        over = [k for k in free if room * available[k] / total > limit[k]] if total else []
        if not over:
            break
        for k in over:
            fixed[k] = limit[k]
            del free[k]
    room = quota - sum(fixed.values())
    total = sum(available[k] for k in free)
    shares = {k: room * available[k] / total for k in free} if total else {}
    alloc = {k: int(v) for k, v in shares.items()}
    spare = room - sum(alloc.values())
    for k in sorted(shares, key=lambda k: (-(shares[k] - alloc[k]), k)):
        if spare <= 0:
            break
        if alloc[k] < limit[k]:
            alloc[k] += 1
            spare -= 1
    return {k: 0 for k in available} | fixed | alloc


def draw(rng, items, label_key, quota, cap):
    by = collections.defaultdict(list)
    for it in items:
        by[it[label_key]].append(it)
    alloc = allocate({k: len(v) for k, v in by.items()}, quota, cap)
    chosen = []
    for k in sorted(by):
        chosen += rng.sample(sorted(by[k], key=lambda i: i["id"]), alloc[k])
    return chosen


def flagged_nvd(nvd, tests):
    test_cves = {m.upper() for _, t, u in tests for m in CVE_RE.findall(t + " " + u)} | report_cves()
    ttext = {norm(t) for _, t, _ in tests}
    flagged = {
        i[0]
        for i in nvd
        if i[0].upper() in test_cves or norm(i[1]) in ttext or any(m.upper() in test_cves for m in CVE_RE.findall(i[1]))
    }
    mh, table, tsh = MinHash(), collections.defaultdict(list), []
    for k, (_, t, _) in enumerate(tests):
        tsh.append(shingles(t))
        for b in bands(mh.sig(tsh[k])):
            table[b].append(k)
    for cid, text, _ in nvd:
        sh = shingles(text)
        cand = {k for b in bands(mh.sig(sh)) for k in table.get(b, ())}
        if any(len(sh & tsh[k]) / len(sh | tsh[k]) > 0.85 for k in cand):
            flagged.add(cid)
    return flagged


def load_embeddings():
    f, ids = OUT / "pool_embeddings.npy", OUT / "pool_embedding_ids.json"
    if not (f.exists() and ids.exists()):
        return None
    import numpy as np

    index = {i: k for k, i in enumerate(json.loads(ids.read_text()))}
    matrix = np.load(f)
    tf, tids = OUT / "temporal_embeddings.npy", OUT / "temporal_embedding_ids.json"
    if tf.exists() and tids.exists():  # temporal ATT&CK candidates are appended after the pool candidates
        index |= {i: len(index) + k for k, i in enumerate(json.loads(tids.read_text()))}
        matrix = np.concatenate([matrix, np.load(tf)])
    return matrix, index


def cross_pool(pools, emb, thresholds=(0.85, 0.90, 0.95)):
    """Pairs of items from different pools above each threshold; returns counts and the later-pool ids to drop."""
    import numpy as np

    matrix, index = emb
    members = [
        (i["id"], PRIORITY.index(name))
        for name in PRIORITY
        for part in ("nvd", "attack")
        for i in pools[name][part]
        if i["id"] in index
    ]
    x = matrix[[index[i] for i, _ in members]].astype(np.float32)
    pool_of = np.array([k for _, k in members])
    counts = {t: 0 for t in thresholds}
    drop = set()
    for start in range(0, len(x), 2048):
        sims = x[start : start + 2048] @ x.T
        for t in thresholds:
            rows, cols = np.nonzero(sims >= t)
            keep = (rows + start < cols) & (pool_of[rows + start] != pool_of[cols])
            counts[t] += int(keep.sum())
            if t == SIM_THRESHOLD:
                for r, c in zip(rows[keep] + start, cols[keep], strict=True):
                    later = r if pool_of[r] > pool_of[c] else c
                    drop.add(members[later][0])
    within = 0
    for start in range(0, len(x), 2048):
        sims = x[start : start + 2048] @ x.T
        rows, cols = np.nonzero(sims >= SIM_THRESHOLD)
        within += int(((rows + start < cols) & (pool_of[rows + start] == pool_of[cols])).sum())
    return counts, drop, within


def conflicting(emb, selected_ids, candidates):
    """Ids of `candidates` whose cosine similarity to any selected item is at least SIM_THRESHOLD."""
    import numpy as np

    matrix, index = emb
    sel = [index[i] for i in selected_ids if i in index]
    if not sel:
        return set()
    chosen = matrix[sel].astype(np.float32)
    bad = set()
    for start in range(0, len(candidates), 4000):
        part = candidates[start : start + 4000]
        known = [c for c in part if c["id"] in index]
        if not known:
            continue
        x = matrix[[index[c["id"]] for c in known]].astype(np.float32)
        best = (x @ chosen.T).max(axis=1)
        bad |= {c["id"] for c, b in zip(known, best, strict=True) if b >= SIM_THRESHOLD}
    return bad


def draw_temporal(rng, temporal, emb, earlier):
    """Temporal split: ATT&CK groups with a cap per technique, NVD with a cap per CWE; candidates near an earlier item go."""
    cand = temporal["attack"] + temporal["nvd"]
    bad = conflicting(emb, earlier, cand) if emb and earlier else set()
    attack = []
    for group, (target, cap) in TEMPORAL_ATTACK.items():
        items = [i for i in temporal["attack"] if i["group"] == group and i["id"] not in bad]
        by = collections.Counter(i["label"] for i in items)
        attack += draw(rng, items, "label", min(target, sum(min(cap, n) for n in by.values())), cap)
    target, cap = TEMPORAL_NVD
    nvd = draw(rng, [i for i in temporal["nvd"] if i["id"] not in bad], "label", target, cap)
    return {"nvd": nvd, "attack": attack, "cap": "3 (4 for new techniques) per technique, 4 per CWE", "removed_near_earlier": len(bad)}


def draw_all(nvd, proc, emb, seed, extra_pools=(), temporal=None):
    """Draw holdout, then the others in order; each later pool drops candidates within SIM_THRESHOLD of an earlier pool.

    `extra_pools` are (name, ids) pairs of already-drawn items that rank before every pool (for example the temporal split).
    """
    rng = random.Random(seed)
    earlier = [i for _, ids in extra_pools for i in ids]
    reserved, taken = {}, set()
    rare = [p for p in proc if set(p["tactics"]) & RARE]
    for name in ("sft", "grpo"):  # the floor is reserved first, so the holdout draw cannot use these items up
        size = dict(POOLS)[name]
        reserved[name] = draw(
            rng, [r for r in rare if r["id"] not in taken], "label", FLOORS[name], int(CAP_SHARE * size)
        )
        taken |= {r["id"] for r in reserved[name]}
    left_n, left_p = nvd, [p for p in proc if p["id"] not in taken]
    pools = {}
    for name, size in POOLS:
        cap = int(CAP_SHARE * size)
        if emb and earlier:
            bad = conflicting(emb, earlier, left_n) | conflicting(emb, earlier, left_p)
            bad |= conflicting(emb, earlier, reserved.get(name, []))
            left_n = [i for i in left_n if i["id"] not in bad]
            left_p = [i for i in left_p if i["id"] not in bad]
            if name in reserved:  # drop conflicting floor items, then top the floor up from what is left
                kept = [r for r in reserved[name] if r["id"] not in bad]
                rare_left = [r for r in left_p if set(r["tactics"]) & RARE]
                kept += draw(rng, rare_left, "label", FLOORS[name] - len(kept), int(CAP_SHARE * size))
                reserved[name] = kept
                topped = {r["id"] for r in kept}  # the topped-up items must not be drawn again below
                left_p = [i for i in left_p if i["id"] not in topped]
        n_n = draw(rng, left_n, "label", size // 2, cap)
        extra = reserved.get(name, [])
        p_n = extra + draw(rng, left_p, "label", size - size // 2 - len(extra), cap)
        ids_n, ids_p = {i["id"] for i in n_n}, {i["id"] for i in p_n}
        left_n = [i for i in left_n if i["id"] not in ids_n]
        left_p = [i for i in left_p if i["id"] not in ids_p]
        pools[name] = {"nvd": n_n, "attack": p_n, "cap": cap}
        earlier = earlier + [i["id"] for i in n_n + p_n]
        if name == "holdout" and temporal:
            pools["temporal"] = draw_temporal(random.Random(seed + 2), temporal, emb, earlier)
            earlier = earlier + [i["id"] for i in pools["temporal"]["nvd"] + pools["temporal"]["attack"]]
    val = pools["validation"]
    rng2 = random.Random(seed + 1)
    for part in ("nvd", "attack"):
        items = sorted(val[part], key=lambda i: (i["label"], i["id"]))
        rng2.shuffle(items)
        for k, it in enumerate(sorted(items, key=lambda i: i["label"])):
            it["dev"] = "Dev-Select" if k % 2 == 0 else "Dev-Accept"
    return pools


def main():
    import glob
    import gzip

    OUT.mkdir(parents=True, exist_ok=True)
    out = []
    say = out.append
    tests = test_items()
    cwe = load_cwe_graph(CWE_ZIP)
    g17 = load_attack_graph(RAW / ATTACK["17.1"])
    roots = {n: sorted(a for a in nx.ancestors(cwe, n) | {n} if cwe.in_degree(a) == 0) for n in cwe}

    published = {}
    for f in sorted(glob.glob(str(RAW / "nvd/*.json.gz"))):
        for v in json.load(gzip.open(f))["vulnerabilities"]:
            published[v["cve"]["id"]] = v["cve"]["published"][:10]
    nvd = [{"id": i, "text": t, "label": c, "published": published[i]} for i, t, c in load_nvd()]
    flags = flagged_nvd([(n["id"], n["text"], n["label"]) for n in nvd], tests)
    stage1_2a = len(flags)
    flag_attack = set()
    if STAGE2B.exists():
        b = json.loads(STAGE2B.read_text())
        flags |= set(b["nvd"])
        flag_attack = set(b["attack"])
    seen, nvd_ok, dup = set(), [], 0
    for n in sorted(nvd, key=lambda n: n["id"]):
        if n["id"] in flags:
            continue
        if norm(n["text"]) in seen:
            dup += 1
            continue
        seen.add(norm(n["text"]))
        nvd_ok.append(n)
    pre = [n for n in nvd_ok if n["published"] < CUTOFF]
    say(f"Benchmark prompts compared against: {len(tests)}")
    say(
        f"NVD usable {len(nvd)}; flagged by stages 1 and 2a {stage1_2a}; flagged by stage 2b added {len(flags) - stage1_2a}; "
        f"exact duplicate descriptions removed {dup}; published on or after {CUTOFF} (temporal split only, in no pool) "
        f"{len(nvd_ok) - len(pre)}; eligible for pools {len(pre)}"
    )

    proc = procedures()
    test_sw = {m for _, _, u in tests for m in SW_RE.findall(u)}
    short = [p for p in proc if len(p["text"].split()) < MIN_WORDS]
    leak = [p for p in proc if p["source"] in test_sw]
    both = [p for p in proc if p in short and p in leak]
    keep, seen = [], set()
    for p in sorted(proc, key=lambda p: p["id"]):
        if p in short or p in leak or p["id"] in flag_attack or norm(p["text"]) in seen:
            continue
        seen.add(norm(p["text"]))
        keep.append(p)
    say(
        f"Procedure examples {len(proc)}; under {MIN_WORDS} words {len(short)}; tied to a test software page {len(leak)}; "
        f"in both {len(both)}; flagged by stage 2b {len(flag_attack)}; remaining after all of these and exact duplicates {len(keep)}"
    )
    for p in keep:
        p["tactics"] = sorted(g17.nodes[p["label"]]["tactics"])
    rare_avail = sum(bool(set(p["tactics"]) & RARE) for p in keep)
    say(
        f"Eligible procedure examples whose technique has a rare tactic (reconnaissance, impact, lateral-movement): {rare_avail}"
    )

    emb = load_embeddings()
    tflags = set(json.loads((OUT / "temporal_flags.json").read_text()))
    t_attack = []
    for r in map(json.loads, open(OUT / "temporal_candidates.jsonl")):
        if r["id"] not in tflags:
            t_attack.append(r | {"group": GROUP[r["kind"]]})
    t_nvd = [n | {"source_flag": "published after cutoff"} for n in nvd_ok if n["published"] >= CUTOFF]
    temporal = {"attack": t_attack, "nvd": t_nvd}
    say(
        f"Temporal candidates: ATT&CK {len(t_attack)} (after stage 2b at {SIM_THRESHOLD}: {len(tflags)} removed), "
        f"NVD {len(t_nvd)}"
    )
    pools = draw_all(pre, keep, None, SEED, temporal=temporal)
    if emb:
        first_counts, _, _ = cross_pool(pools, emb)
        pools = draw_all(pre, keep, emb, SEED, temporal=temporal)
        counts, _, within = cross_pool(pools, emb)
        say(
            f"Between-pool near-duplicate pairs when pools are drawn without the check, cosine at least 0.85 / 0.90 / 0.95: "
            f"{first_counts[0.85]} / {first_counts[0.90]} / {first_counts[0.95]}. Each pool is drawn after removing "
            f"candidates with cosine >= {SIM_THRESHOLD} to any item of an earlier pool (single pass, order holdout, "
            f"validation, SFT, GRPO). Pairs left between pools at 0.85 / 0.90 / 0.95: {counts[0.85]} / {counts[0.90]} / "
            f"{counts[0.95]}; pairs at {SIM_THRESHOLD} inside a pool (not removed): {within}"
        )
    else:
        say("Between-pool embedding check: NOT RUN (embeddings not written yet)")

    g17x = g17
    g19x = load_attack_graph(RAW / ATTACK["19.2"])
    g20x = load_attack_graph(RAW / ATTACK["20.1"])
    live = lambda g: {n for n, d in g.nodes(data=True) if not (d["revoked"] or d["x_mitre_deprecated"])}  # noqa: E731
    a17, a19, a20 = live(g17x), live(g19x), live(g20x)
    changed = {n for n in a17 if n in a19 and g19x.nodes[n]["tactics"] != g17x.nodes[n]["tactics"]}
    unchanged = {n for n in a17 if n in a20 and g20x.nodes[n]["tactics"] == g17x.nodes[n]["tactics"]}

    def group_of(item):
        if item.get("group"):
            return item["group"]
        return "changed" if item["label"] in changed else ("unchanged" if item["label"] in unchanged else "other")

    say("\n## Pools (draft; seed 42; order holdout, temporal, validation, SFT, GRPO; similarity threshold 0.85)")
    for name in PRIORITY:
        p = pools[name]
        size = len(p["nvd"]) + len(p["attack"])
        n_c = collections.Counter(i["label"] for i in p["nvd"])
        a_c = collections.Counter(i["label"] for i in p["attack"])
        top = n_c.most_common(1)[0]
        top10 = sum(c for _, c in n_c.most_common(10)) / size
        rare_n = sum(bool(set(i["tactics"]) & RARE) for i in p["attack"])
        say(
            f"\n### {name}: drawn {size} (NVD {len(p['nvd'])}, ATT&CK {len(p['attack'])}); "
            f"cap {p['cap']}" + (" per CWE / per technique" if isinstance(p["cap"], int) else "")
        )
        say(
            f"- CWE labels used {len(n_c)}; largest {top[0]} {top[1]} ({top[1] / size:.1%} of the pool); top 10 hold {top10:.1%}"
        )
        say(f"- techniques used {len(a_c)}; largest {a_c.most_common(1)[0][0]} {a_c.most_common(1)[0][1]}")
        tac = collections.Counter(t for i in p["attack"] for t in i["tactics"])
        say(f"- ATT&CK items in the rare-tactics group (any of reconnaissance, impact, lateral-movement): {rare_n}")
        say(
            "- ATT&CK items per tactic (multi-tactic techniques count once per tactic"
            + ("; gold tactics as in v20.1" if name == "temporal" else "; tactics as in v17.1")
            + "): "
            + ", ".join(f"{t} {c}" for t, c in tac.most_common())
        )
        grp = collections.Counter(group_of(i) for i in p["attack"])
        gt = {g: len({i["label"] for i in p["attack"] if group_of(i) == g}) for g in grp}
        say(
            "- ATT&CK items per technique group (tactic-changed / unchanged / new since v17.1 / other): "
            + ", ".join(f"{g} {c} on {gt[g]} techniques" for g, c in grp.most_common())
        )
        br = collections.Counter(r for i in p["nvd"] for r in roots[i["label"]])
        say(
            "- NVD items per CWE root branch (an item counts once per root): "
            + ", ".join(f"{r} {c}" for r, c in br.most_common())
        )
        if name == "validation":
            d = collections.Counter(i["dev"] for part in ("nvd", "attack") for i in p[part])
            say(f"- Dev-Select {d['Dev-Select']}, Dev-Accept {d['Dev-Accept']}")
        if name == "temporal":
            sf = collections.Counter(i["source_flag"] for i in p["attack"])
            say(f"- ATT&CK items by newest cited source: {dict(sf)}; candidates removed for similarity to the holdout: {p['removed_near_earlier']}")
            after = [i for i in p["attack"] if i["source_flag"] == "after"]
            say(
                f"- SECONDARY ROW, newest cited source on or after {CUTOFF}: {len(after)} drawn ATT&CK items "
                f"(of {sum(r['source_flag'] == 'after' for r in t_attack)} candidates); per group "
                + ", ".join(f"{g} {c}" for g, c in collections.Counter(i["group"] for i in after).most_common())
                + "; per tactic "
                + ", ".join(f"{t} {c}" for t, c in collections.Counter(t for i in after for t in i["tactics"]).most_common())
            )
            say(f"- Technique intervals: {len(a_c)} techniques carry the {len(p['attack'])} ATT&CK items; intervals are over techniques as well as items (D62)")
    hold = collections.Counter(t for i in pools["holdout"]["attack"] for t in i["tactics"])
    say("\n## Reporting rule (D60)")
    say(
        "Tactics with at least 30 ATT&CK items in the sealed holdout (per-tactic results allowed): "
        + ", ".join(f"{t} {c}" for t, c in hold.most_common() if c >= 30)
    )
    say("Tactics below 30 (pooled or not reported): " + ", ".join(f"{t} {c}" for t, c in hold.most_common() if c < 30))
    say(
        f"Rare-tactics group size in the holdout: {sum(bool(set(i['tactics']) & RARE) for i in pools['holdout']['attack'])}"
    )
    trained = [n for n in PRIORITY if n != "temporal"]
    all_t = collections.Counter(t for n in trained for i in pools[n]["attack"] for t in i["tactics"])
    say("\n## Across the four pools (temporal split excluded)")
    say("ATT&CK items per tactic: " + ", ".join(f"{t} {c}" for t, c in all_t.most_common()))
    used_cwe = {i["label"] for n in trained for i in pools[n]["nvd"]}
    used_tech = {i["label"] for n in trained for i in pools[n]["attack"]}
    say(
        f"CWE labels available {len({n['label'] for n in pre})}, used {len(used_cwe)}; techniques with an eligible example "
        f"{len({p['label'] for p in keep})}, used {len(used_tech)}"
    )
    inter = [{i["id"] for part in ("nvd", "attack") for i in pools[n][part]} for n in PRIORITY]
    say(
        "Pairwise id overlaps between pools, temporal split included (must be 0): "
        + str(sum(len(a & b) for k, a in enumerate(inter) for b in inter[k + 1 :]))
    )
    cves = {n["id"] for n in nvd_ok if n["published"] >= CUTOFF}
    in_pools = {i["id"] for n in trained for i in pools[n]["nvd"]}
    say("Pool items that are temporal-split CVEs (must be 0): " + str(len(cves & in_pools)))
    (OUT / "temporal_draft.json").write_text(
        json.dumps(
            [
                {k: i.get(k) for k in ("id", "label", "group", "source_flag", "newest_source", "created")}
                for i in pools["temporal"]["attack"] + pools["temporal"]["nvd"]
            ],
            indent=1,
        )
    )
    import hashlib

    def full(i, nvd_item):
        row = {"id": i["id"], "label": i["label"], "text_sha256": hashlib.sha256(i["text"].encode()).hexdigest()}
        if nvd_item:
            row |= {"published": i["published"], "roots": roots[i["label"]]}
        else:
            row |= {"tactics": i["tactics"], "group": group_of(i)}
        for k in ("dev", "source_flag", "newest_source", "created"):
            if k in i:
                row[k] = i[k]
        return row

    (OUT / "pools_full.json").write_text(
        json.dumps(
            {
                n: {"nvd": [full(i, True) for i in p["nvd"]], "attack": [full(i, False) for i in p["attack"]]}
                for n, p in pools.items()
            },
            indent=1,
        )
    )
    (OUT / "pools_draft.json").write_text(
        json.dumps(
            {n: {k: [i["id"] for i in v] for k, v in p.items() if k in ("nvd", "attack")} for n, p in pools.items()},
            indent=1,
        )
    )
    text = "\n".join(out)
    (ROOT / "logs/m4_pools.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
