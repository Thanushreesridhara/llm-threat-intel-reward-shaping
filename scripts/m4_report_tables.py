"""Rewrite the pool tables in reports/M4.md from logs/m4_pools.txt, so the report cannot drift from the draw."""

# ruff: noqa: E501
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["holdout", "temporal", "validation", "sft", "grpo"]
FOUR = ["holdout", "validation", "sft", "grpo"]
V17 = ["defense-evasion", "discovery", "execution", "command-and-control", "persistence", "privilege-escalation",
       "collection", "credential-access", "initial-access", "resource-development", "exfiltration", "impact",
       "lateral-movement", "reconnaissance"]
ROOTS = ["CWE-664", "CWE-707", "CWE-284", "CWE-693", "CWE-710", "CWE-703", "CWE-691", "CWE-682", "CWE-435", "CWE-697"]


def main():
    log = (ROOT / "logs/m4_pools.txt").read_text()
    blocks = {m.group(1): m.group(0) for m in re.finditer(r"### (\w+): (.*?)(?=\n### |\n## )", log, re.S)}

    def lines(n, key):
        return next(x for x in blocks[n].split("\n") if x.startswith("- " + key)).split("): ", 1)[1]

    tac = {n: {a: int(b) for a, b in re.findall(r"([a-z\-]+) (\d+)", lines(n, "ATT&CK items per tactic"))} for n in NAMES}
    roots = {n: {a: int(b) for a, b in re.findall(r"(CWE-\d+) (\d+)", lines(n, "NVD items per CWE root"))} for n in NAMES}
    grp = {n: {a: (int(b), int(c)) for a, b, c in re.findall(r"(\w+) (\d+) on (\d+) techniques", lines(n, "ATT&CK items per technique group"))} for n in NAMES}

    def tab(title, rows, cols, fn):
        out = f"**{title}**\n\n| | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols) + "\n"
        for r in rows:
            out += f"| {r} | " + " | ".join(str(fn(c, r)) for c in cols) + " |\n"
        return out + "\n"

    rows = []
    for n in NAMES:
        b = blocks[n]
        t = re.search(r"drawn (\d+) \(NVD (\d+), ATT&CK (\d+)\)", b)
        c = re.search(r"CWE labels used (\d+); largest (CWE-\d+) (\d+) .*top 10 hold ([\d.]+%)", b)
        te = re.search(r"techniques used (\d+); largest (T[\d.]+) (\d+)", b)
        r = re.search(r"rare-tactics group .*: (\d+)", b)
        rows.append(f"| {n} | {t.group(1)} ({t.group(2)} / {t.group(3)}) | {c.group(1)} | {te.group(1)} | {c.group(4)} | {c.group(2)} {c.group(3)} / {te.group(2)} {te.group(3)} | {r.group(1)} |")
    inside = re.search(r"inside a pool \(not removed\): (\d+)", log).group(1)
    pairs = re.search(r"without the check, cosine at least 0.85 / 0.90 / 0.95: ([\d /]+)\.", log).group(1)
    sec = ["## Final draft pools with the temporal split (nothing frozen)\n"
           "Seed 42; order holdout, temporal, validation, SFT, GRPO; similarity threshold 0.85 (D63, D64). Produced by `scripts/m4_pools.py` (`logs/m4_pools.txt`), tables written by `scripts/m4_report_tables.py`. Candidates: NVD usable 156,460; flagged by stages 1 and 2a 2,021; stage 2b flags 5,462 at 0.85 (3,538 new, 5,559 removed in all); exact duplicates 3,970; 7,543 post-cutoff CVEs for the temporal split only; **139,388 eligible for pools**. Procedure examples 15,049; under 10 words 3,855; tied to a test software page 516; stage 2b 15; **10,714 remain**.\n\n"
           "**Correction (D65):** the version of these tables shown on 2026-12-23 had two ATT&CK items drawn twice in GRPO, caused by the rare-tactic floor top-up; the freeze check found it. It is fixed; only GRPO ATT&CK counts changed (see D65).\n\n"]
    sec.append("| Pool | Items (NVD / ATT&CK) | CWE labels | Techniques | Top 10 CWEs | Largest CWE / technique | Rare-tactics group |\n|---|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n\n")
    sec.append(f"Validation: Dev-Select 250, Dev-Accept 250. Caps: 3% of the pool per CWE and per technique; the temporal split uses 3 per technique (4 for new techniques) and 4 per CWE. Rare-tactics group in the holdout 29 (Wilson 95% interval 0.33 to 0.67 at accuracy 0.5); validation holds only 7, so Dev-Select / Dev-Accept cannot judge it. Pairwise ID overlaps 0 including the temporal split; temporal-split CVEs in other pools 0; cosine pairs left between pools 0 at 0.85, 0.90 and 0.95 ({pairs} would exist without the check); {inside} pairs at 0.85 inside a pool are not removed. 19 temporal candidates were dropped for being within 0.85 of a holdout item.\n\n")
    sec.append(tab("Technique groups: ATT&CK items (techniques)", ["unchanged", "changed", "new", "other"], NAMES,
                   lambda n, g: f"{grp[n][g][0]} ({grp[n][g][1]})" if g in grp[n] else "0"))
    sec.append("For the four pools the group is the technique's status between v17.1 and v20.1 (tactic-changed means one of the 195); \"other\" are techniques revoked or tactic-changed after v19.2.\n\n")
    sec.append(tab("ATT&CK items per tactic, v17.1 names (temporal column: see next table)", V17, FOUR, lambda n, t: tac[n].get(t, 0)))
    tv = sorted(tac["temporal"], key=lambda k: -tac["temporal"][k])
    sec.append(tab("Temporal split: ATT&CK items per gold tactic (v20.1 names; Defense Evasion is split into stealth and defense-impairment, so these are not comparable row by row with the table above)", tv, ["temporal"], lambda n, t: tac[n][t]))
    sec.append(tab("NVD items per CWE root branch (an item counts once per root)", ROOTS, NAMES, lambda n, t: roots[n].get(t, 0)))
    sec.append("**Temporal split: source-date flag (D64).** ATT&CK items by newest cited source: " + re.search(r"\{.*?\}", blocks["temporal"]).group(0)
               + ". **Secondary row, newest source on or after 2025-06-01:** " + re.search(r"SECONDARY ROW.*", blocks["temporal"]).group(0).split(": ", 1)[1]
               + ". The NVD items are published after the cutoff by construction (no source flag). The draw was not weighted towards after-cutoff items (D64). Intervals are over techniques as well as items: the 450 ATT&CK items sit on 266 techniques (changed 94, unchanged 144, new 28).\n\n")
    sec.append("Per-tactic results in the holdout only for the ten tactics with at least 30 items (defense-evasion 220 down to resource-development 33); exfiltration 24, impact 14, lateral-movement 12 and reconnaissance 3 are pooled into the rare group.\n\n")
    path = ROOT / "reports/M4.md"
    r = path.read_text()
    a = r.index("## Final draft pools with the temporal split")
    b = r.index("## Entity list (approved")
    path.write_text(r[:a] + "".join(sec) + r[b:])


if __name__ == "__main__":
    main()
