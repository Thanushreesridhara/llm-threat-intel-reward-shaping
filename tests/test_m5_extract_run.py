"""D80 runner: retries, checkpoint, one fallback round, seeds, samples drawn. Fake senders and made-up rows; nothing is sent."""
# ruff: noqa: E501

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import m5_extract_run as X

    X.E.R.ontology()
except (FileNotFoundError, ModuleNotFoundError) as e:
    pytest.skip(f"pinned data or modules not present: {e}", allow_module_level=True)


def test_patient(monkeypatch):
    naps = []
    monkeypatch.setattr(X.time, "sleep", naps.append)
    seq = iter(["errors on one call after 5 tries: {'status': 402, 'body': ''}", "x error on A after 6 tries: {'error': {'status': 503}}", "errors on one call after 5 tries: None", None])
    assert X.patient(lambda: next(seq), lambda: 0) is None and naps == [300, 120, 120]
    for why in ("billed $25.001, checkpoint $25.00: ask the owner", "billed $1 reached the pause line $1", "3 of 50 replies do not follow the schema", "errors on one call after 5 tries: {'status': 401}", "format-valid rate 80.0% over the last 200 calls (limit 85%)"):
        assert X.patient(lambda w=why: w, lambda: 0) == why
    assert "503" in X.patient(lambda: "{'code': 503}", lambda: 0)  # gives up when nothing moves


def test_mend(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\n{"a": ')
    X.mend(p)
    assert X.lines(p) == [{"a": 1}]
    p.write_text('{"a"')
    X.mend(p)
    assert X.lines(p) == []


def test_screen_saves_resumes_and_shares_the_checkpoint(tmp_path, monkeypatch):
    think = "A broader entry is considered. The text supports CWE-476."
    trace = f"<think>\n{think}\n</think>\n\n<answer>CWE-476</answer>"
    js = [({"id": f"P{n}", "sample": s}, {"kept": True, "trace": trace + " " * s, "mc_false": [], "unverifiable": 0, "r2": {"boilerplate": None}, "span": True, "hedges": 0, "think_tokens": 9}) for n in range(6) for s in range(4)]
    reply = {"claims": [], "candidates": [], "final_answer": "CWE-476"}
    sent = []

    def fake(body, key):
        sent.append(1)
        return {"choices": [{"message": {"content": json.dumps(reply)}}], "usage": {"cost": 1.0}}

    for name, f in (("RAW", "raw"), ("NEW", "new")):
        monkeypatch.setattr(X, name, tmp_path / f)
    monkeypatch.setattr(X.E, "SCREEN", tmp_path / "screen")
    monkeypatch.setattr(X.P, "call", fake)
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    ap = {"model": "m", "tag": "t", "rpm": 60000}
    assert X.screen(js, ap, 5) is None and len(sent) == 5 and len(X.lines(tmp_path / "raw")) == 5
    assert X.screen(js, ap) is None and len(sent) == 12  # two per prompt, none sent twice
    assert X.todo_of(X.S.ranked(js), X.E.load(X.E.SCREEN)) == []
    (tmp_path / "screen").unlink()
    (tmp_path / "new").write_text('{"cost": 22.0}\n')  # the teacher's bill counts against the same checkpoint
    assert "ask the owner" in X.screen(js, ap) and len(sent) - 12 <= 3 + 8


def test_new_samples_only_change_the_seed():
    row = {"id": "P1", "family": "cwe", "text": "made up"}
    old, new = [X.P.request_body("B", row, s, 200) for s in range(8)], [X.P.request_body("B", row, s, 208) for s in range(8)]
    seeds = [b.pop("seed") for b in old + new]
    assert [s - seeds[0] for s in seeds] == list(range(16)) and all(b == old[0] for b in old + new)


def test_draw():
    rows = {f"{f}{n}": {"id": f"{f}{n}", "family": f, "gold": f"L{n % 40}"} for f in ("attack", "cwe") for n in range(150)}
    pf = {f"L{n}": n % 2 == 0 for n in range(40)}
    traces = [{"id": i, "sample": s} for i in rows for s in (0, 9)]
    old = {f"cwe{n}" for n in range(30)}
    pick, audit = X.draw(traces, rows, pf, old, {f"attack{n}" for n in range(100)})
    a, b = {t["id"] for t in pick}, {t["id"] for _, t in audit}
    assert len(pick) == len(a) == 30 and len(audit) == len(b) == 100 and not a & b and not (a | b) & old
    assert sum(rows[i]["family"] == "attack" for i in a) == 17
    assert X.draw(traces, rows, pf, old, {f"attack{n}" for n in range(100)}) == (pick, audit)
