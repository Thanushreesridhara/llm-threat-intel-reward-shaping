"""D73 keep rules on a think block: wrong ID name or wrong parent against the pinned ontology, and repetitive loops.

Pinned ontology: ATT&CK Enterprise v17.1 and CWE 4.17. Names come from the STIX bundle and the CWE XML; parents from the same
graphs the rewards use. The checks are deliberately narrow: they judge only explicit claims in the think block.
  name claim    "ID (Name)", "Name (ID)" with a Title Case name, "ID: Name" or "ID - Name"
  parent claim  "ID is a sub-technique / child / variant of ID2" and "ID2 is the parent of ID"
A name claim is wrong when fewer than half of its content words occur in the real name (an all-capital acronym cannot be checked and
passes). A parent claim is wrong when ID2 is not an ancestor of ID in the pinned graph. An ID absent from the pinned ontology is wrong.
Relations: every "more general / broader / parent / more specific / child" claim between two IDs is checked in the pinned graph, in both directions.
Self-correction ("- no", "? No", "Actually", "Let me", "Wait", ...), speculation about older or current versions, and a parent ID called "the most
specific" are rejected outright. Loops: the reward's own repetition test (more than 25% repeated 4-grams, brevity.py) or any 6-word run that occurs 4 or more times (3 repeats of a long ID name are normal and are not a loop).
"""

# ruff: noqa: E501
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from functools import lru_cache
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent))

ATTACK_ID = r"T\d{4}(?:\.\d{3})?"
CWE_ID = r"CWE-\d{1,6}"
ANY_ID = rf"(?:{ATTACK_ID}|{CWE_ID})"
_ID_RE = re.compile(rf"(?<![A-Za-z0-9]){ANY_ID}(?![A-Za-z0-9]|\.\d)")
STOP = {"the", "and", "for", "with", "from", "that", "this", "its", "into", "over", "under", "via", "not", "are", "was", "has", "have", "can", "may",
        "technique", "sub", "subtechnique", "weakness", "vulnerability", "attack", "cwe", "use", "used", "using", "than", "when", "which", "also"}
_SKIP_START = re.compile(r"^(e\.g\.|i\.e\.|such as|for example|not |no |which |since |because |if |when |where |while |but |and |or |so |as |parent|child|broader|general|generic|more specific|specific|sub-?technique|technique|sibling|tactic)", re.I)

_NAME_PAREN = re.compile(rf"(?<![A-Za-z0-9])({ANY_ID})(?![A-Za-z0-9]|\.\d)\s*\(([^()\n]{{3,100}})\)")
_NAME_TITLE = re.compile(rf"((?:[A-Z][A-Za-z0-9&/'\-]*)(?:\s+(?:of|and|to|the|for|in|via|with|a|an|or|used|special|[A-Z][A-Za-z0-9&/'\-]*)){{1,10}})\s*\(({ANY_ID})\)")
_NAME_COLON = re.compile(rf"(?<![A-Za-z0-9])({ANY_ID})(?![A-Za-z0-9]|\.\d)\s*[:\u2013\u2014-]\s+([A-Z][^.;,\n(]{{2,90}})")
_REL = r"(?:sub-?techniques?|children|child|variants?|subtypes?|specializations?|special cases?)"
_CHILD_OF = re.compile(rf"(?<![A-Za-z0-9])({ANY_ID})(?![A-Za-z0-9]|\.\d)(?:(?!{ANY_ID})[^.;?\n]){{0,60}}?\b{_REL}\s+of\s+(?:the\s+|a\s+)?(?:(?:parent|broader|general)\s+)?(?:technique\s+|weakness\s+|class\s+|CWE\s+)?(?:[\w'\-]+\s+){{0,2}}?\(?({ANY_ID})(?![A-Za-z0-9]|\.\d)(?!\s*\?)")
_PARENT_OF = re.compile(rf"(?<![A-Za-z0-9])({ANY_ID})(?![A-Za-z0-9]|\.\d)(?:(?!{ANY_ID})[^.;?\n]){{0,40}}?\bparent\s+of\s+(?:the\s+|a\s+)?(?:[\w'\-]+\s+){{0,2}}?\(?({ANY_ID})(?![A-Za-z0-9]|\.\d)(?!\s*\?)")


def norm_id(i: str) -> str:
    return re.sub(r"^CWE-0+(?=\d)", "CWE-", i.upper())


TACTICS = {"reconnaissance", "resource development", "initial access", "execution", "persistence", "privilege escalation", "defense evasion", "credential access",
           "discovery", "lateral movement", "collection", "command and control", "exfiltration", "impact"}


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def _content(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {_stem(w) for w in words if len(w) >= 3 and w not in STOP}


@lru_cache(maxsize=1)
def ontology():
    """(names, graphs): names maps every pinned ID to its real name(s); graphs holds the ATT&CK and CWE graphs (parent -> child)."""
    import json

    from m4_counts import ATTACK, CWE_ZIP, RAW

    from ctirl.rewards.cwe import load_cwe_graph
    from ctirl.rewards.graph import load_attack_graph

    bundle = json.loads((RAW / ATTACK["17.1"]).read_text())["objects"]
    ga, gc = load_attack_graph(RAW / ATTACK["17.1"]), load_cwe_graph(CWE_ZIP)
    base = {}
    for o in bundle:
        if o.get("type") == "attack-pattern":
            for ref in o.get("external_references", []):
                if ref.get("source_name") == "mitre-attack":
                    base[ref["external_id"]] = o["name"]
    names = {}
    for i, n in base.items():
        names[i] = [n] + ([f"{base[i.split('.')[0]]}: {n}"] if "." in i and i.split(".")[0] in base else [])
    with zipfile.ZipFile(CWE_ZIP) as z:
        root = ET.fromstring(z.read(z.namelist()[0]))
    ns = "{http://cwe.mitre.org/cwe-7}"
    for tag in ("Weakness", "Category", "View"):
        for e in root.iter(f"{ns}{tag}"):
            if e.get("ID") and e.get("Name"):
                names[f"CWE-{e.get('ID')}"] = [e.get("Name")]
    return names, ga, gc


def name_claims(think: str) -> list[tuple[str, str]]:
    claims = []
    for m in _NAME_PAREN.finditer(think):
        claims.append((norm_id(m.group(1)), m.group(2).strip()))
    for m in _NAME_TITLE.finditer(think):
        claims.append((norm_id(m.group(2)), m.group(1).strip()))
    for m in _NAME_COLON.finditer(think):
        claims.append((norm_id(m.group(1)), m.group(2).strip()))
    return claims


def wrong_names(think: str) -> list[str]:
    names, _, _ = ontology()
    out = []
    for i, cand in name_claims(think):
        if i not in names:
            continue  # unknown IDs are reported by unknown_ids
        cand = re.split(r"[,;\u2013\u2014]| - | but | specifically ", cand)[0].strip()  # the first clause is the name; the rest is comment
        if _SKIP_START.match(cand) or len(cand.split()) > 12 or not re.match(r"[A-Z\"'`]", cand):
            continue  # not a name: a comment in parentheses, or a lower-case paraphrase
        if re.fullmatch(r"[A-Z0-9/&.\- ]{2,8}", cand) or re.match(r"[A-Z]{2,6}\b", cand):
            continue  # an acronym (or a name that starts with one, such as "WMI execution") cannot be checked
        if cand.lower() in TACTICS:
            continue  # a tactic name used as a category label, not a claim about the technique name
        c = _content(cand)
        if not c:
            continue
        if max(len(c & _content(n)) / len(c) for n in names[i]) < 0.5:
            out.append(f"{i} is not '{cand}' (pinned name: {names[i][-1]})")
    return out


def unknown_ids(think: str) -> list[str]:
    names, _, _ = ontology()
    return sorted({norm_id(m.group(0)) for m in _ID_RE.finditer(think) if norm_id(m.group(0)) not in names})


def wrong_parents(think: str) -> list[str]:
    names, ga, gc = ontology()
    out = []

    def related(child: str, parent: str) -> bool | None:
        if child not in names or parent not in names:
            return None
        g = ga if child.startswith("T") else gc
        if child.startswith("T") != parent.startswith("T"):
            return False
        if not (g.has_node(child) and g.has_node(parent)):
            return None
        return nx.has_path(g, parent, child)

    for m in _CHILD_OF.finditer(think):
        c, p = norm_id(m.group(1)), norm_id(m.group(2))
        if c != p and related(c, p) is False:
            out.append(f"{c} is not under {p}")
    for m in _PARENT_OF.finditer(think):
        p, c = norm_id(m.group(1)), norm_id(m.group(2))
        if c != p and related(c, p) is False:
            out.append(f"{p} is not the parent of {c}")
    return out


_UP = r"(?:more general|broader|more generic|parent|more abstract|general)"  # the named ID is above the other ID
_DOWN = r"(?:more specific|narrower|child|more concrete|sub-?technique|subtype|variant)"  # the named ID is below the other ID
_GAP = rf"(?:(?!{ANY_ID})[^.;?\n]){{0,80}}?"
_REL_AFTER = re.compile(rf"(?<![A-Za-z0-9])({ANY_ID})(?![A-Za-z0-9]|\.\d){_GAP}\b(?:and|vs\.?|versus|or|than|,)\s+(?:the\s+|a\s+|its\s+|their\s+)?({_UP}|{_DOWN})\s+(?:(?:technique|weakness|class|CWE|ID|one|child|parent)\s+){{0,2}}\(?({ANY_ID})(?![A-Za-z0-9]|\.\d)(?!\s*\?)", re.I)
_REL_IS = re.compile(rf"(?<![A-Za-z0-9])({ANY_ID})(?![A-Za-z0-9]|\.\d)[^.;?\n(]{{0,60}}?\b(?:is|are)\s+(?:the\s+|a\s+)?({_UP}|{_DOWN})\s+(?:(?:technique|weakness|class|CWE|ID|one)\s+)?(?:than|of)\s+(?:the\s+)?(?:(?:technique|weakness|class|CWE)\s+)?\(?({ANY_ID})(?![A-Za-z0-9]|\.\d)(?!\s*\?)", re.I)


def wrong_relations(think: str) -> list[str]:
    """Every claim that one ID is broader, parent, more specific or child relative to another ID, checked against the pinned graph."""
    names, ga, gc = ontology()
    out = []

    def path(parent: str, child: str) -> bool | None:
        if parent not in names or child not in names:
            return None
        if parent.startswith("T") != child.startswith("T"):
            return False
        g = ga if parent.startswith("T") else gc
        if not (g.has_node(parent) and g.has_node(child)):
            return None
        return nx.has_path(g, parent, child)

    for m in _REL_AFTER.finditer(think):  # "A and the more general B": B relates to A
        a, rel, b = norm_id(m.group(1)), m.group(2).lower(), norm_id(m.group(3))
        if a == b:
            continue
        ok = path(b, a) if re.fullmatch(_UP, rel) else path(a, b)
        if ok is False:
            out.append(f"{b} is not {rel} than {a}")
    for m in _REL_IS.finditer(think):  # "A is more specific than B": A relates to B
        a, rel, b = norm_id(m.group(1)), m.group(2).lower(), norm_id(m.group(3))
        if a == b:
            continue
        ok = path(a, b) if re.fullmatch(_UP, rel) else path(b, a)
        if ok is False:
            out.append(f"{a} is not {rel} than/of {b}")
    return out


_SELF = re.compile(r"[\u2014\u2013-]\s*no\b|\?\s*no\b|\bactually\b|\blet me\b|\bwait\b|\bhmm\b|\bon second thought\b|\bscratch that\b|\bi mean\b|\bI was wrong\b|\bcorrection\b", re.I)
_SPECULATE = re.compile(r"\b(?:older|newer|earlier|later|previous|prior|current|latest|updated|legacy|recent)\s+(?:versions?|releases?|editions?)\b|\b(?:formerly|previously (?:called|named|known)|used to be|was renamed|were renamed|was merged|was revoked|was deprecated|in (?:newer|older|later|earlier) ATT&CK)\b", re.I)
_MOST_SPECIFIC = re.compile(rf"(?<![A-Za-z0-9])({ANY_ID})(?![A-Za-z0-9]|\.\d)(?:(?!{ANY_ID})[^.;?\n]){{0,100}}?\bmost specific|\bmost specific(?:(?!{ANY_ID})[^.;?\n]){{0,60}}?(?<![A-Za-z0-9])({ANY_ID})(?![A-Za-z0-9]|\.\d)", re.I)


def self_correction(think: str) -> list[str]:
    return [m.group(0).strip() for m in _SELF.finditer(think)]


def speculation(think: str) -> list[str]:
    return [m.group(0) for m in _SPECULATE.finditer(think)]


def parent_called_most_specific(think: str) -> list[str]:
    """An ID that has children in the pinned graph is called 'the most specific' (D73 rule)."""
    names, ga, gc = ontology()
    out = []
    for m in _MOST_SPECIFIC.finditer(think):
        i = norm_id(m.group(1) or m.group(2))
        g = ga if i.startswith("T") else gc
        if i in names and g.has_node(i) and any(True for _ in g.successors(i)):
            out.append(f"{i} has children but is called the most specific")
    return out


def loop_flags(think: str) -> dict:
    words = think.split()
    ratio = False
    if len(words) > 16:
        grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        ratio = 1.0 - len(set(grams)) / len(grams) > 0.25  # the reward's own test (brevity.py)
    low = [w.lower().strip(".,;:()") for w in words]
    runs: dict = {}
    for i in range(len(low) - 5):
        runs[tuple(low[i : i + 6])] = runs.get(tuple(low[i : i + 6]), 0) + 1
    return {"ratio": ratio, "run3": any(v >= 4 for v in runs.values())}


def judge_think(think: str) -> dict:
    """Flags for one think block. `bad_id` is any wrong name, unknown ID or wrong parent; `loop` is either loop test."""
    wn, un, wp, lp = wrong_names(think), unknown_ids(think), wrong_parents(think), loop_flags(think)
    wr, sc, sp, pm = wrong_relations(think), self_correction(think), speculation(think), parent_called_most_specific(think)
    return {"wrong_name": wn, "unknown_id": un, "wrong_parent": wp, "wrong_relation": wr, "loop_ratio": lp["ratio"], "loop_run": lp["run3"],
            "selfcorr": sc, "speculation": sp, "parent_specific": pm,
            "bad_id": bool(wn or un or wp or wr), "loop": lp["ratio"] or lp["run3"]}


# ---------------------------------------------------------------------------------------------------------------------------
# D73 round 2 (2026-12-24): filters written AFTER the owner read outputs/m5_v2/independent_read_30_v2.txt (6 clear failures), so that file is
# spent and is not an independent test of them. Hard filters reject the trace. Relation claims are used only to rank (selection rule).
# ---------------------------------------------------------------------------------------------------------------------------
_SENT = re.compile(r"(?<=[.!?])\s+")
_PARENT_IS = re.compile(rf"(?<![A-Za-z0-9])({ANY_ID})(?![A-Za-z0-9]|\.\d)(?:\s*\([^()\n]*\))?(?:(?!{ANY_ID})[^.;?\n]){{0,40}}?\b(?:is|are)\s+(?:itself\s+)?(?:a|an|the)\s+(?:broader\s+|more general\s+)?parent\b", re.I)
_DESC_OF = re.compile(rf"\b(?:children|descendants?)\s+of\s+(?:the\s+)?(?:[\w'\-]+\s+){{0,2}}?\(?({ANY_ID})(?![A-Za-z0-9]|\.\d)\)?[^.;?\n(]{{0,40}}?\(\s*(?:e\.g\.|such as|including|like)[.,:]?\s*(?:[\w'\-]+\s+){{0,2}}?({ANY_ID})(?![A-Za-z0-9]|\.\d)", re.I)
_DESC_POSS = re.compile(rf"(?<![A-Za-z0-9])({ANY_ID})(?![A-Za-z0-9]|\.\d)(?:'s|\u2019s)?\s+(?:children|descendants?)\s*\(?\s*(?:e\.g\.|such as|including|like)[.,:]?\s*(?:[\w'\-]+\s+){{0,2}}?({ANY_ID})(?![A-Za-z0-9]|\.\d)", re.I)
_ITSELF = re.compile(rf"(?<![A-Za-z0-9])({ANY_ID})(?![A-Za-z0-9]|\.\d)[^.;?\n]{{0,30}}?\bitself\s+(?:the\s+|a\s+)?(?:parent|child)\b", re.I)
_FIRST_PERSON = re.compile(r"\bI(?:'|\u2019)ll\b|\bI will\b|\bLet me\b", re.I)
_HOWEVER = re.compile(r"\bhowever\b|(?:^|[.!?;:]\s+)but\b", re.I)
_NO_CHILD = re.compile(r"\bno\s+(?:sub-?technique|child|more[- ]specific|narrower)\b[^.;?\n]{0,50}?\b(?:detail|named|stated|given|mentioned)\b", re.I)
_REL_WORD = re.compile(r"\b(?:child|children|parent|descendants?|broader|narrower|more specific|more general)\b", re.I)
HEDGES = re.compile(r"\b(?:however|but|although|though|arguably|perhaps|possibly|probably|likely|might|maybe|seems?|appears?|could be|still|yet|nevertheless|caution)\b", re.I)
_WORDS = re.compile(r"[a-z0-9]+")


def _node(i: str):
    names, ga, gc = ontology()
    if i not in names:
        return None
    g = ga if i.startswith("T") else gc
    return g if g.has_node(i) else None


def has_children(i: str) -> bool | None:
    g = _node(i)
    return None if g is None else any(True for _ in g.successors(i))


def parent_without_children(think: str) -> list[str]:
    """'X is a parent ...' where X has no children in the pinned graph."""
    return [f"{norm_id(m.group(1))} is called a parent but has no children" for m in _PARENT_IS.finditer(think) if has_children(norm_id(m.group(1))) is False]


def bad_descendants(think: str) -> list[str]:
    """'children/descendants of X (e.g., Y)' where Y is not under X (or Y is X)."""
    out = []
    for rx in (_DESC_OF, _DESC_POSS):
        for m in rx.finditer(think):
            x, y = norm_id(m.group(1)), norm_id(m.group(2))
            g = _node(x)
            if x == y:
                out.append(f"{x} is listed as its own descendant")
            elif g is not None and _node(y) is not None and not nx.has_path(g, x, y):
                out.append(f"{y} is not under {x}")
    return out


def self_relations(think: str) -> list[str]:
    """An ID listed as its own child or parent. A first mention that sits inside 'sub-technique of X' or 'under X' is not the claimed pair (D74 fix)."""
    out = [f"{norm_id(m.group(1))} is its own parent or child" for m in _ITSELF.finditer(think)]
    for rx in (_REL_AFTER, _REL_IS, _CHILD_OF, _PARENT_OF):
        for m in rx.finditer(think):
            if norm_id(m.group(1)) == norm_id(m.group(len(m.groups()))) and not re.search(r"\b(?:of|under)\s+[^.;()]{0,25}$", think[max(0, m.start(1) - 40) : m.start(1)], re.I):
                out.append(f"{norm_id(m.group(1))} related to itself")
    return out


def narrower_child_chosen(think: str, chosen: str) -> list[str]:
    """The chosen ID is called a 'narrower child' AND is also called the broader / parent ID in the same think block (a contradiction).
    A chosen child that is correctly called a child is fine. D74 fix: the first version flagged any sentence with the chosen ID and the phrase
    'narrower child', which also caught 'no detail defining a narrower child, so the broader CWE-X' (a correct sentence)."""
    if not chosen:
        return []
    c = re.escape(chosen)
    skip = r"(?!(?:of|under|versus|vs|or|and|beyond|broader|parent|general|so|choose|than|besides)\b)"
    called_child = re.search(rf"narrower child\s*\(?\s*(?:like|such as|e\.g\.,?)\s*(?:{skip}[a-z'\-]+\s+){{0,2}}?{c}(?![A-Za-z0-9]|\.\d|'s|\u2019s)(?!\s+(?:variants?|children|descendants?|subtypes?))|{c}(?![A-Za-z0-9]|\.\d)[^.;?\n]{{0,40}}\b(?:is|as|being)\s+(?:a|the)\s+narrower child", think, re.I)
    called_broader = re.search(rf"\b(?:broader|parent|more general)\s+(?:[\w'\-]+\s+){{0,2}}?{c}(?![A-Za-z0-9]|\.\d)|{c}(?![A-Za-z0-9]|\.\d)[^.;?\n]{{0,30}}\bis\s+(?:the\s+|a\s+)?(?:broader|parent)\b", think, re.I)
    return [chosen] if called_child and called_broader else []


def names_no_id(think: str) -> bool:
    return not _ID_RE.search(think)


def first_person(think: str) -> list[str]:
    return [m.group(0) for m in _FIRST_PERSON.finditer(think)]


def however_but(think: str) -> int:
    return len(_HOWEVER.findall(think))


def boilerplate_no_child(think: str, chosen: str) -> list[str]:
    """'No sub-technique detail is named, so the parent applies' while the chosen ID has no children in the pinned graph."""
    return [m.group(0) for m in _NO_CHILD.finditer(think)] if chosen and has_children(chosen) is False else []


@lru_cache(maxsize=1)
def _name_index():
    names, _, _ = ontology()
    return sorted(((n.lower(), i) for i, ns in names.items() for n in ns if len(n) >= 10), key=lambda x: -len(x[0]))


def relation_claims(think: str) -> list[dict]:
    """Sentences with a relation word and at least one ID or resolvable name. verified: some pair of the sentence's IDs is related in the
    pinned graph (either direction); otherwise unverifiable. A sentence with no ID or name is not a claim."""
    out = []
    for s in _SENT.split(think):
        if not _REL_WORD.search(s):
            continue
        ids = {norm_id(m.group(0)) for m in _ID_RE.finditer(s)}
        low = s.lower()
        ids |= {i for n, i in _name_index() if n in low}
        if not ids:
            continue
        ok = False
        for a in ids:
            for b in ids:
                ga, gb = _node(a), _node(b)
                if a != b and ga is not None and ga is gb and (nx.has_path(ga, a, b) or nx.has_path(ga, b, a)):
                    ok = True
        out.append({"ids": sorted(ids), "verified": ok})
    return out


def span4(think: str, description: str) -> bool:
    """A verbatim run of 4 or more words from the description appears in the think block."""
    d, t = _WORDS.findall(description.lower()), _WORDS.findall(think.lower())
    grams = {tuple(d[i : i + 4]) for i in range(len(d) - 3)}
    return any(tuple(t[i : i + 4]) in grams for i in range(len(t) - 3))


def judge_think2(think: str, chosen: str) -> dict:
    """Round-2 hard filters (each a list or bool; a trace is rejected if any `hard2_*` is truthy)."""
    f = {"parent_no_children": parent_without_children(think), "bad_descendants": bad_descendants(think), "self_relation": self_relations(think),
         "narrower_child": narrower_child_chosen(think, chosen), "no_id": names_no_id(think), "first_person": first_person(think),
         "however_but": however_but(think) >= 2, "boilerplate": boilerplate_no_child(think, chosen)}
    f["hard2"] = any(bool(v) for k, v in f.items() if k != "boilerplate")  # D74: boilerplate on a leaf is a selection preference, not a filter
    return f
