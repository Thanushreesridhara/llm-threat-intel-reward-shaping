"""D77: relation claims in sentences that name two or more IDs, checked against the pinned graph. Rule text: docs/m5_v22_rule.md."""

# ruff: noqa: E501
import re
import sys
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m5_rules as R  # noqa: E402
import m5_v21 as D76  # noqa: E402

REL_WORD = re.compile(rf"\b(?:{D76.DOWN}|parent|broader|more general|more generic)\b", re.I)
_ID = R._ID_RE
_PAREN = re.compile(r"\s*\((?:[^()]|\([^()]*\))*\)")
_TITLE = re.compile(r"(?:\s*:)?\s+[A-Z][\w/\-]*(?:\s+(?:of|for|to|the|in|via|with|[A-Z][\w/\-]*)){0,8}(?<!\bof)(?<!\bthe)(?<!\bin)")

I = r"<\d+>"  # noqa: E741  one ID with its name, after normalise()
SEP = r"\s*(?:,\s*(?:and|or)\b|,|/|\band/or\b|\band\b|\bor\b)\s*(?:the\s+)?"
LIST = rf"{I}(?:{SEP}{I})*"
ADJ = r"(?:(?:more[- ]specific|narrower|specific|direct|immediate|possible|plausible)(?:,?\s+|/))*"
PLURAL = r"children|descendants|sub-?techniques|subtypes|variants"
SINGULAR = r"child|descendant|sub-?technique|subtype|variant"
TAIL = r"(?:/sub-?techniques?)?(?:\s+(?:sub-?techniques?|techniques?|weakness(?:es)?|class(?:es)?|IDs?|CWEs?))?"
CHILD = rf"{ADJ}\b(?:(?P<pl>{PLURAL})|(?:{SINGULAR}))\b{TAIL}"
MARKER = r"\s*,?\s*\(?\s*(?:such as|like|e\.g\.,?|i\.e\.,?|for example,?|including|named|called|namely)\s*"
ART = r"(?:(?:the|a|an|CWE|ID|technique|weakness|class)\s+){0,3}"
MARK = rf"(?:{MARKER}|\s*,?\s*\(?\s*){ART}"
UPPER = r"(?:the\s+)?(?:(?:broader|parent|general|more general|technique|weakness|class|CWE)\s+)*"
BE = r"(?:is|are|as|being|would be)\s+(?:(?:also|both|each|all|itself)\s+)?(?:(?:a|an|the|one)\s+)?"

E1 = re.compile(rf"(?P<low>{LIST})\s*,?\s*(?:(?:which\s+)?{BE}|both\s+|(?:a|an|the)\s+)(?P<rel>{CHILD}\s+(?:of|under))\s+{UPPER}(?P<up>{LIST})", re.I)
E1B = re.compile(rf"(?P<rel>{CHILD}){MARK}(?P<low>{I})\s+(?:of|under)\s+{UPPER}(?P<up>{I})", re.I)
E2 = re.compile(rf"(?P<up>{LIST})\s*,?\s*(?:{BE}|(?:a|an|the)\s+)(?P<rel>(?:broader|more general|general|direct|common)?\s*parents?(?:\s+(?:technique|weakness|class|CWE))?\s+of)\s+(?:both\s+|the\s+)?(?P<low>{LIST})", re.I)
E2B = re.compile(rf"(?P<up>{I})\s*{BE}(?P<rel>(?:broader|more general|more generic)(?:\s+\w+)?\s+than)\s+(?:the\s+)?(?P<low>{LIST})", re.I)
E2C = re.compile(rf"(?P<low>{I})\s*{BE}(?P<rel>(?:more specific|narrower)(?:\s+\w+)?\s+than)\s+{UPPER}(?P<up>{I})", re.I)
E3 = re.compile(rf"(?P<up>{I})(?:\s*(?:'s|\u2019s)\s+|[^<>;]{{0,80}}?\bits\s+(?:own\s+)?)(?P<rel>{CHILD}){MARK}(?P<low>{LIST})", re.I)
E3P = re.compile(rf"(?P<low>{I})[^<>;]{{0,80}}?\bits\s+(?P<rel>(?:broader|more general|direct|immediate)?\s*parent){MARK}(?P<up>{I})", re.I)
E3T = re.compile(rf"(?P<low>{LIST})[^<>;]{{0,40}}?\btheir\s+(?P<rel>(?:broader|more general|common|shared|direct)?\s*parent){MARK}(?P<up>{I})", re.I)
E4 = re.compile(rf"(?P<rel>{CHILD}\s+(?:of|under))\s+{UPPER}(?P<up>{I})(?:{MARKER}|\s*\(\s*){ART}(?P<low>{LIST})", re.I)
I1 = re.compile(rf"(?P<rel>{CHILD}|\bmore specific|\bnarrower){MARK}(?P<low>{LIST})", re.I)
I2 = re.compile(rf"(?P<low>{LIST})\s*,?\s*(?:which\s+)?{BE}(?P<rel>{CHILD})(?!\s+(?:of|under)\b)", re.I)
_CLAUSE = re.compile(r"\s*(?:is|are|covers?|describes?|fits?|applies|apply|concerns?|requires?|would|remains?|does|do|has|captures?|matches|addresses|refers?)\b", re.I)


def normalise(s: str):
    """The sentence with every ID (and its name) replaced by <k>, the IDs, and a map from new positions to old ones."""
    out, ids, pos, last = [], [], [], 0

    def put(text, starts):
        out.append(text)
        pos.extend(starts)

    for m in _ID.finditer(s):
        if m.start() < last:
            continue
        put(s[last : m.start()], range(last, m.start()))
        end = m.end()
        t = _TITLE.match(s, end)
        if t and not _ID.search(t.group(0)) and not REL_WORD.search(t.group(0)):
            end = t.end()
        p = _PAREN.match(s, end)
        if p and not _ID.search(p.group(0)) and not REL_WORD.search(p.group(0)):
            end = p.end()
        tok = f"<{len(ids)}>"
        ids.append((R.norm_id(m.group(0)), m.end()))
        put(tok, [m.start()] * len(tok))
        last = end
    put(s[last:], range(last, len(s)))
    pos.append(len(s))
    return "".join(out), ids, pos


def _items(text: str, start: int, norm: str, rel_start: int = 0, first_only: bool = False) -> list[int]:
    """Indices of the IDs in a matched list, under the comma and new-clause rules of the rule file. The new-clause rule is
    only for a list after the relation phrase; a list before it is the subject of the verb."""
    toks = list(re.finditer(I, text))
    seps = [text[a.end() : b.start()] for a, b in zip(toks, toks[1:], strict=False)]
    keep, bare = [toks[0]], False
    after = start > rel_start
    if first_only:
        return [int(toks[0].group(0)[1:-1])]
    closed = norm[start + len(text) :].lstrip().startswith(")")
    if seps and not closed and not any(re.search(r"\b(?:and|or)\b|/", x) for x in seps):
        return [int(toks[0].group(0)[1:-1])]
    for sep, t in zip(seps, toks[1:], strict=False):
        if after and re.search(r"\band\b", sep) and _CLAUSE.match(norm, start + t.end()):
            break
        if after and not bare and re.match(r"\s*,\s*(?:and|or)\b", sep):  # amendment 1: ", or Y" is a new candidate unless "X, Y, or Z"
            break
        bare = bare or not re.search(r"\b(?:and|or)\b|/", sep)
        keep.append(t)
    return [int(t.group(0)[1:-1]) for t in keep]


def _first_only(m, norm: str) -> bool:
    """Amendment 1: after a singular child word with no marker, only the first ID belongs to the claim."""
    d = m.groupdict()
    return "pl" in d and not d["pl"] and m.start("low") > m.end("rel") and not re.search(MARKER, norm[m.end("rel") : m.start("low")], re.I)


def multi_id_claims(think: str, chosen: str) -> dict:
    """{'sentences': in scope, 'unparsed': [...], 'skipped': n, 'claims': [...]}; a claim has form, low, up (None if implicit), false."""
    all_ids = {R.norm_id(m.group(0)) for m in _ID.finditer(think)} | ({chosen} if chosen else set())
    res = {"sentences": 0, "unparsed": [], "skipped": 0, "claims": []}
    for s in R._SENT.split(think):
        if not REL_WORD.search(s) or len({i for _, _, i in D76._mentions(s)}) < 2:
            continue
        res["sentences"] += 1
        norm, ids, pos = normalise(s)
        claims, n_skip, spans = [], 0, []

        def negated(m, pos=pos, s=s):
            a = pos[m.start("rel")]
            return bool(D76._NEG.search(s[max(0, a - 30) : a]))

        def explicit(form, m, plural_low=True, ids=ids, norm=norm, claims=claims, s=s):
            lows = _items(m.group("low"), m.start("low"), norm, m.start("rel"), _first_only(m, norm))
            ups = _items(m.group("up"), m.start("up"), norm, m.start("rel"))
            if not plural_low:
                lows = [int(re.findall(r"<(\d+)>", m.group("low"))[-1])]
            for lo in lows:
                for up in ups:
                    a, b = ids[up][0], ids[lo][0]
                    ga, gb = R._node(a), R._node(b)
                    if a == b or ga is None or ga is not gb:
                        continue
                    claims.append({"form": form, "low": b, "up": a, "rel": m.group("rel"), "false": not nx.has_path(ga, a, b), "sentence": s.strip()})

        for form, rx in (("E1", E1), ("E1B", E1B), ("E2", E2), ("E2B", E2B), ("E2C", E2C), ("E4", E4), ("E3", E3), ("E3P", E3P), ("E3T", E3T)):
            for m in rx.finditer(norm):
                span = m.span("rel")
                if any(a < span[1] and span[0] < b for a, b in spans):
                    continue
                spans.append(span)
                if negated(m):
                    n_skip += 1
                    continue
                if form == "E2" and not re.search(r"parents", m.group("rel"), re.I):  # a singular parent takes the nearest ID
                    near = re.findall(r"<(\d+)>", m.group("up"))[-1]
                    lows = _items(m.group("low"), m.start("low"), norm, m.start("rel"))
                    for lo in lows:
                        a, b = ids[int(near)][0], ids[lo][0]
                        ga, gb = R._node(a), R._node(b)
                        if a != b and ga is not None and ga is gb:
                            claims.append({"form": form, "low": b, "up": a, "rel": m.group("rel"), "false": not nx.has_path(ga, a, b), "sentence": s.strip()})
                    continue
                explicit(form, m, plural_low=form != "E1" or bool(m.group("pl")) or "both" in m.group(0).lower())
        for form, rx in (("I1", I1), ("I2", I2)):
            for m in rx.finditer(norm):
                span = m.span("rel")
                if any(a < span[1] and span[0] < b for a, b in spans):
                    continue
                spans.append(span)
                if negated(m):
                    n_skip += 1
                    continue
                lows = _items(m.group("low"), m.start("low"), norm, m.start("rel"), _first_only(m, norm))
                if form == "I2" and not m.group("pl"):
                    lows = [int(re.findall(r"<(\d+)>", m.group("low"))[-1])]
                for lo in lows:
                    x, end = ids[lo]
                    g = R._node(x)
                    if g is None:
                        continue
                    anchors = {a for a in all_ids if a != x and R._node(a) is g}
                    if x == chosen:
                        if not re.search(rf"\b(?:{PLURAL}|{SINGULAR})\b", m.group("rel"), re.I):
                            continue
                        if re.search(r"\bnone\b|\bhas no\b|\bhave no\b", s, re.I) or re.match(r"\s+(?:sub-?techniques|children|variants|subtypes)\b|'s|\u2019s", s[end:], re.I):
                            n_skip += 1
                            continue
                        false = not any(True for _ in g.predecessors(x))
                    else:
                        false = bool(anchors) and not any(nx.has_path(g, a, x) for a in anchors)
                    claims.append({"form": form, "low": x, "up": None, "rel": m.group("rel"), "false": false, "sentence": s.strip()})
        if claims:
            res["claims"] += claims
        elif n_skip:
            res["skipped"] += 1
        else:
            res["unparsed"].append(s.strip())
    return res
