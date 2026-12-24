"""D79: the code that checks extracted claims, on made-up traces; the approval lock; the runner against a fake sender. Nothing is sent."""
# ruff: noqa: E501

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import m5_extract as X

    X.R.ontology()
except (FileNotFoundError, ModuleNotFoundError) as e:
    pytest.skip(f"pinned data or modules not present: {e}", allow_module_level=True)


def claim(quote, word, lower, upper, ls="stated", us="stated", neg=False):
    return {"quote": quote, "relation_word": word, "lower": lower, "lower_source": ls, "upper": upper, "upper_source": us, "negated": neg}


def res(think, answer, claims=(), cands=(), final=None):
    return X.check(f"<think>\n{think}\n</think>\n\n<answer>{answer}</answer>", {"claims": list(claims), "candidates": [dict(zip(("id", "detail_in_text", "quote"), c, strict=True)) for c in cands], "final_answer": final or answer})


def n_false(*a, **k):
    r = res(*a, **k)
    assert r["usable"]
    return len(r["false"]), len(r["contradiction"])


def test_stated_pairs():
    s = "CWE-125 and CWE-416 are children of CWE-119."
    assert n_false(s, "CWE-119", [claim(s, "children", "CWE-125", "CWE-119"), claim(s, "children", "CWE-416", "CWE-476")]) == (0, 0)  # second: upper is not in the quote
    s = "CWE-191 is a child of CWE-190."
    assert n_false(s, "CWE-190", [claim(s, "child", "CWE-191", "CWE-190")]) == (1, 0)
    assert n_false(s, "CWE-190", [claim(s, "child", "CWE-191", "CWE-190", neg=True)]) == (0, 0)


def test_implied_partner_and_names():
    t = "Candidates are CWE-617 (Reachable Assertion) and the broader CWE-20."
    assert n_false(t, "CWE-617", [claim(t, "broader", "CWE-617", "CWE-20")]) == (1, 0)
    t = "CWE-23 is considered. The broader CWE-22 fits."
    assert n_false(t, "CWE-22", [claim("The broader CWE-22 fits.", "broader", "CWE-23", "CWE-22", ls="implied")]) == (0, 0)
    t = "Integer Underflow (Wrap or Wraparound) is a child of CWE-190."
    assert n_false(t, "CWE-190", [claim(t, "child", "Integer Underflow (Wrap or Wraparound)", "CWE-190")]) == (1, 0)


def test_one_side_unknown():
    t = "A more specific child such as CWE-79 needs more. CWE-22 fits."
    q = "A more specific child such as CWE-79 needs more."
    assert n_false(t, "CWE-22", [claim(q, "child", "CWE-79", "unknown", us="unknown")]) == (1, 0)
    assert n_false("So the broader CWE-22 fits, not CWE-79.", "CWE-22", [claim("the broader CWE-22 fits", "broader", "unknown", "CWE-22", ls="unknown")]) == (0, 0)
    t = "T1119 is the sub-technique. T1005 is not."
    assert n_false(t, "T1119", [claim("T1119 is the sub-technique.", "sub-technique", "T1119", "unknown", us="unknown")]) == (1, 0)


def test_whole_ids_and_childless_parent():
    t = "CWE-200 is broader. CWE-617 is a parent. CWE-22 fits."
    assert n_false(t, "CWE-22", [claim("CWE-200 is broader.", "broader", "CWE-22", "CWE-20", ls="implied")]) == (0, 0)
    assert n_false(t, "CWE-22", [claim("CWE-617 is a parent.", "parent", "unknown", "CWE-617", ls="unknown")]) == (1, 0)
    assert n_false("The broader CWE-617 fits.", "CWE-617", [claim("The broader CWE-617 fits.", "broader", "unknown", "CWE-617", ls="unknown")]) == (0, 0)


def test_invented_quote_is_ignored():
    assert n_false("CWE-22 fits.", "CWE-22", [claim("CWE-79 is a child of CWE-22.", "child", "CWE-79", "CWE-22")]) == (0, 0)


def test_contradiction():
    q = "The text states the dot dot, which defines CWE-23"
    t = q + ". CWE-22 is safer."
    assert n_false(t, "CWE-22", cands=[("CWE-23", "stated_then_qualified", q)]) == (0, 1)
    assert n_false(t, "CWE-22", cands=[("CWE-23", "not_stated", q)]) == (0, 0)
    assert n_false(t, "CWE-23", cands=[("CWE-23", "stated", q)]) == (0, 0)
    assert n_false(q.replace("23", "79") + ".", "CWE-22", cands=[("CWE-79", "stated", q.replace("23", "79"))]) == (0, 0)  # not a child of the answer


def test_wrong_final_answer_is_unusable():
    assert not res("CWE-22 fits.", "CWE-22", final="CWE-79")["usable"]


def test_validation_labels():
    items = {tuple(i["key"]) for i in X.validation_items()} if (X.OUT / "independent_read_30_v5.txt").exists() else None
    if items is not None:
        assert {(k, n) for d in (X.FAILS, X.OTHER) for k, v in d.items() for n in v} <= items
    assert sum(map(len, X.FAILS.values())) == 20


def test_no_approval_nothing_sent(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(X, "APPROVAL", tmp_path / "none.json")
    monkeypatch.setattr(X.P, "call", lambda *a: pytest.fail("a call was sent"))
    assert X.validate() == 1 and X.screen(False) == 1
    assert "Nothing sent" in capsys.readouterr().out


def test_runner_checkpoint_and_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake")
    good = json.dumps({"claims": [], "candidates": [], "final_answer": "CWE-22"})
    sent = []

    def fake(body, key):
        sent.append(body)
        return {"choices": [{"message": {"content": good}}], "usage": {"cost": 0.1}}

    items = [{"key": ["v", i], "trace": "<think>x</think><answer>CWE-22</answer>"} for i in range(30)]
    ap, path = {"model": "m", "tag": "t", "rpm": 60000}, tmp_path / "o.jsonl"
    assert "ask the owner" in X.run(items, path, ap, 1.0, fake)
    assert 10 <= len(sent) <= 18  # up to 8 calls are in flight at the checkpoint
    assert X.run(items, path, ap, 99.0, fake) is None
    assert len(sent) == 30 == len(X.load(path))
    assert X.run(items, path, dict(ap, model=X.P.ARMS["B"]["model"]), 99.0, fake) == "the screen model must not be the teacher"
