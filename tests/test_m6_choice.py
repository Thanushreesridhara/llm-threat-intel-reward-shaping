"""The choice of the SFT set (D87): draw, false relations, and every branch of the rule. Made-up data only."""
# ruff: noqa: E501

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import m6_choice as C  # noqa: E402, N812


@pytest.fixture(scope="module")
def rel():
    import m5_rules
    import m6_relations

    try:
        m5_rules.ontology()
    except FileNotFoundError:
        pytest.skip("the pinned ATT&CK and CWE files are local")
    return m6_relations


# --- draw ---

def test_allocation_is_proportional_and_adds_up():
    got = C.allocate({"a": 700, "b": 200, "c": 97, "d": 3}, 100)
    assert got == {"a": 70, "b": 20, "c": 10, "d": 0} and sum(got.values()) == 100
    assert sum(C.allocate({k: 1 for k in "abcdefg"}, 3).values()) == 3


def test_draw_is_stratified_fixed_and_without_repeats():
    items = [{"id": f"i{k:04d}", "family": "cwe" if k % 2 else "attack", "gold": str(k % 7), "roots": ["r1"] if k % 3 else ["r2", "r1"]} for k in range(1400)]
    level = lambda i: i["gold"] in "01"  # noqa: E731
    ids = C.draw_ids(items, level, size=200)
    assert ids == C.draw_ids(list(reversed(items)), level, size=200) and len(set(ids)) == 200
    whole, part = (Counter(C.stratum(i, level(i)) for i in items if i["id"] in keep) for keep in ({i["id"] for i in items}, set(ids)))
    assert all(abs(part[k] - n / 7) < 1 for k, n in whole.items())
    assert C.draw_ids(items, level, size=200, seed=1) != ids


# --- false relations: CWE-352 and T1041 have no children, T1059 and CWE-119 have ---

@pytest.mark.parametrize("text", [
    "So the broader CWE-352 applies.", "Hence the parent T1041 is right.", "I choose the more general technique T1041.",
    "CWE-352 is the broader weakness here.", "T1041 (Exfiltration Over C2 Channel) is the parent.", "A broader technique such as T1041 fits.",
    "The parent CWE (CWE-352) covers it.", "T1059.001 is the parent technique.",
    "The text does not state the detail, so the broader CWE-352 is supported.",  # the negation belongs to the clause before
])
def test_an_id_without_children_called_broader_is_false(rel, text):
    assert [h["up"] for h in rel.parent_of_nothing(text)] and rel.judge(f"<think>\n{text}\n</think>\n<answer>CWE-352</answer>", "CWE-352")["false"]


@pytest.mark.parametrize("text", [
    "So the broader CWE-119 applies.", "Hence the parent T1059 is right.", "T1059 is the broader technique.",  # they do have children
    "CWE-352 is not the broader weakness.", "There is no broader CWE-352 here.",  # negated
    "The parent of CWE-352 is CWE-345.", "It is broader than CWE-352.", "CWE-352 is broader in scope than the text.",  # a partner, or no claim about the graph
    "CWE-352 matches the forged request.", "The broader context mentions T1041.", "The parent process runs T1041.",
])
def test_true_negated_and_other_sentences_are_not_flagged(rel, text):
    assert rel.parent_of_nothing(text) == []


def test_the_older_checks_still_count_and_a_quote_trace_is_clean(rel):
    wrong = "<think>\nCWE-79 is a child of CWE-89.\n</think>\n\n<answer>CWE-79</answer>"
    assert rel.judge(wrong, "CWE-79")["false"]
    right = "<think>\nT1059.001 is a sub-technique of T1059.\n</think>\n\n<answer>T1059.001</answer>"
    assert rel.judge(right, "T1059.001") == {"false": False, "states": True, "checks": []}
    quote = '<think>\nThe text says: "allows remote attackers to inject". This matches CWE-79, Improper Neutralization of Input During Web Page Generation (\'Cross-site Scripting\').\n</think>\n\n<answer>CWE-79</answer>'
    assert rel.judge(quote, "CWE-79") == {"false": False, "states": False, "checks": []}


def test_an_unclosed_think_block_is_read_too(rel):
    assert rel.judge("<think>\nthe broader CWE-352 applies", None)["false"]


# --- measures ---

def rows(i, answers, valid=True):
    return [{"id": i, "mode": "sampled", "sample": k, "completion": "", "outcome_4096": {"type": a, "answer": None, "format_valid": valid, "invalid_id": False},
             "outcome_1024": {"type": "invalid", "answer": None, "format_valid": False, "invalid_id": False}} for k, a in enumerate(answers)]


def test_per_prompt_measures():
    m = C.per_prompt(rows("p", ["exact", "parent", "exact", "child", "invalid"]) + rows("q", ["exact"] * 5) + rows("r", ["parent"] * 5, valid=False), relations=False)
    assert m["exact"] == {"p": 0.4, "q": 1.0, "r": 0.0} and m["mixed"] == {"p": 1.0, "q": 0.0, "r": 0.0}
    assert m["exact_1024"]["q"] == 0.0 and m["format"] == {"p": 1.0, "q": 1.0, "r": 0.0}
    with pytest.raises(SystemExit, match="does not have 5"):
        C.per_prompt(rows("p", ["exact"] * 4), relations=False)


# --- the rule ---

def world(acc=0.0, rel=0.0, fmt=0.0, mixed=0.0, noise=0.05, seed=0):
    """Two made-up sets; the arguments are quote minus v24."""
    rng = np.random.default_rng(seed)
    base = {"exact": 0.5, "false_relation": 0.10, "format": 0.98, "mixed": 0.40}
    move = {"exact": acc, "false_relation": rel, "format": fmt, "mixed": mixed}
    def table(k, sign):
        return base[k] + sign * move[k] / 2 + (0 if k == "format" else 1) * rng.normal(0, noise, (400, 3))
    return {d: {k: table(k, s) for k in base} for d, s in (("v24", -1), ("quote", 1))}


@pytest.mark.parametrize("kw,winner,by,clear", [
    ({"acc": 0.05, "rel": 0.05}, "quote", "accuracy", True),        # accuracy comes first, whatever the relations say
    ({"acc": -0.05, "rel": -0.05}, "v24", "accuracy", True),
    ({"acc": 0.0, "rel": -0.05}, "quote", "false relations", True),  # tie: fewer false relations
    ({"acc": 0.0, "rel": 0.05}, "v24", "false relations", True),
    ({"acc": -0.05, "fmt": 0.02}, "quote", "accuracy", False),       # v24 is ahead but its format is 2 points lower
    ({"acc": 0.05, "fmt": -0.02}, "v24", "accuracy", False),
    ({"acc": 0.05, "fmt": -0.009}, "quote", "accuracy", True),       # 0.9 points lower is allowed
    ({"acc": 0.05, "mixed": -0.05}, "quote", "accuracy", False),     # the winner has clearly fewer mixed prompts
    ({"acc": 0.05, "mixed": 0.05}, "quote", "accuracy", True),
    ({"acc": -0.05, "mixed": 0.05}, "v24", "accuracy", False),
])
def test_every_branch(kw, winner, by, clear):
    r = C.decide(world(**kw))
    assert (r["winner"], r["decided_by"], r["clear"]) == (winner, by, clear), r["why_not_clear"]


def test_a_tie_break_inside_the_noise_is_not_clear():
    t = world(noise=0.05, seed=5)
    r = C.decide(t)
    assert r["decided_by"] == "false relations" and not r["clear"] and "includes 0" in r["why_not_clear"][0]
    for d in C.SETS:
        t[d]["exact"][:] = 0.5
        t[d]["false_relation"][:] = 0.0
    r = C.decide(t)
    assert r["winner"] is None and not r["clear"]


def test_all_runs_must_cover_the_same_prompts():
    m = {"exact": {"a": 1.0, "b": 0.0}}
    runs = {(d, s): m for d in C.SETS for s in C.SEEDS}
    assert C.tables(runs)["v24"]["exact"].shape == (2, 3)
    with pytest.raises(SystemExit, match="other prompts"):
        C.tables(runs | {("quote", 42): {"exact": {"a": 1.0, "c": 0.0}}})
