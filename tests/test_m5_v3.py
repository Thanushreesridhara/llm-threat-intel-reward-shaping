"""D82: banned terms, teacher prompt, pilot draw, checkpoint and pilot gate. Made-up sentences and rows; nothing is sent."""
# ruff: noqa: E501

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import m5_v3 as Z

    Z.R.ontology()
except (FileNotFoundError, ModuleNotFoundError) as e:
    pytest.skip(f"pinned data or modules not present: {e}", allow_module_level=True)


@pytest.mark.parametrize("s", [
    "CWE-20 is the parent here.", "Its Parents differ.", "a child of it", "The children do not fit.", "It is childless.", "the BROADER entry", "a narrower one", "a more specific ID", "more  specific", "more-specific",
    "More specifically, it logs keys.", "the more general ID", "a sub-technique", "sub technique", "subtechniques", "sub\u2011technique", "sub\u2013techniques", "a descendant", "descendants", "its sibling", "siblings.",
    "the **parent** entry", "a more **specific** ID", "spawned by the parent process", "Parent PID Spoofing", "child_process is called", "the parent's name", "a grandchild"])
def test_banned_terms_are_found(s):
    assert Z.banned(f"<think>\n{s}\n</think>\n<answer>CWE-20</answer>")


@pytest.mark.parametrize("s", [
    'The text says "reads the password file", which matches CWE-22.', "CWE-79 is an alternative, but the text names no script.", "It is transparent to the user.", "The apparent cause is a missing check.",
    "The specific detail is the port.", "It is a general flaw.", "The broad scope is not stated.", "a narrow case", "This technique fits T1059.001.", "Rothschild and Fairchild are vendors.", "more than one specific file", "the technique is stated"])
def test_other_words_pass(s):
    assert not Z.banned(f"<think>\n{s}\n</think>\n<answer>CWE-20</answer>")


def test_only_quoted():
    d = "The tool stops the parent process of the shell."
    assert Z.only_quoted('It says "stops the parent process".', d) and Z.only_quoted("T1134.004 (Parent PID Spoofing) fits.", "x")
    assert not Z.only_quoted("The parent CWE-20 fits.", d) and not Z.only_quoted('"stops the parent process", so the parent ID fits.', d)


def test_prompt_only_the_system_message_changes():
    row = {"id": "X-1", "family": "cwe", "text": "A made-up flaw."}
    before = Z.P.request_body("B", row, 0, 300)
    grams = Z.P.instruction_ngrams("nonthink")
    with Z.new_prompt():
        during = Z.P.request_body("B", row, 0, 300)
        assert Z.P.copies_instruction("we name the chosen ID and at most one alternative here", "nonthink")
    after = Z.P.request_body("B", row, 0, 300)
    assert before == after and Z.P.instruction_ngrams("nonthink") is grams
    assert during["messages"][0]["content"] == Z.SYSTEM and during["messages"][1] == before["messages"][1]
    assert {k: v for k, v in during.items() if k != "messages"} == {k: v for k, v in before.items() if k != "messages"}
    head, tail = Z.SYSTEM.split("These terms are banned")
    assert not Z.banned(head) and len(set(Z.banned(tail))) == 9
    assert Z.THINK in (Z.ROOT / "docs/m5_v3_rule.md").read_text().replace("\n", " ") and "v17.1" in head and "gold" not in Z.SYSTEM


def test_draw_quota_and_exclusion():
    rows = [{"id": f"N{i}", "family": "cwe", "gold": f"CWE-{i % 90}", "roots": [list(Z.P.NVD_QUOTA)[i % 8]], "tactics": []} for i in range(400)]
    rows += [{"id": f"A{i}", "family": "attack", "gold": f"T{i % 90}", "roots": [], "tactics": [Z.P.TACTICS[i % 14]]} for i in range(400)]
    used = {f"N{i}" for i in range(0, 100)}
    got = Z.draw_prompts(rows, used)
    ids = [i for _, i in got]
    assert len(set(ids)) == 200 and not set(ids) & used and sum(i[0] == "N" for i in ids) == 100 and got == Z.draw_prompts(rows, used)


def fake(text, usd=0.001):
    return {"model": "m", "provider": "p", "choices": [{"finish_reason": "stop", "message": {"content": text}}], "usage": {"cost": usd, "prompt_tokens": 1, "completion_tokens": 1}}


@pytest.fixture
def local(tmp_path, monkeypatch):
    for n in ("PILOT", "FULL", "RATE", "READ", "GRADES", "RESULT"):
        monkeypatch.setattr(Z, n, tmp_path / Path(getattr(Z, n)).name)
    monkeypatch.setattr(Z, "OUT", tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake")
    monkeypatch.setattr(Z.M.Pacer, "wait", lambda self: None)
    return tmp_path


def test_teach_resumes_shares_the_checkpoint_and_restores(local, monkeypatch):
    rows = [{"id": f"X-{i}", "family": "cwe", "text": "t"} for i in range(30)]
    sent = []
    monkeypatch.setattr(Z.P, "call", lambda body, key: (sent.append(body), fake("<think>\na\n</think>\n<answer>CWE-79</answer>"))[1])
    keep = Z.M.OUT, Z.M.SAMPLES, Z.M.SEED_OFF
    assert Z.teach(rows[:10], Z.PILOT, 2, 300, "p") is None and len(sent) == 20
    assert Z.teach(rows, Z.PILOT, 2, 300, "p") is None and len(sent) == 60  # only what is missing
    assert all(b["messages"][0]["content"] == Z.SYSTEM for b in sent) and len({(b["seed"], b["messages"][1]["content"]) for b in sent}) > 2
    assert (Z.M.OUT, Z.M.SAMPLES, Z.M.SEED_OFF) == keep
    monkeypatch.setattr(Z, "LIMIT_USD", 0.10)  # 0.06 is spent on the pilot, so 0.04 is left
    why = Z.teach(rows, Z.FULL, 8, 400, "f")
    assert "pause line $0.04" in why and 40 <= len(Z.X.lines(Z.FULL)) <= 40 + Z.M.WORKERS


def test_full_needs_a_passed_pilot(local, monkeypatch):
    monkeypatch.setattr(Z, "committed", lambda: True)
    monkeypatch.setattr(Z, "teach", lambda *a: pytest.fail("sent"))
    assert Z.full() == 1
    Z.READ.write_text("".join(f"=== [{i}] x\n" for i in range(40)))
    Z.RATE.write_text('{"pass": true}')
    for f, g, r, n, want in (([1, 2], [3], [3, 4], 40, True), ([1, 2, 3], [], [], 40, False), ([], [1, 2], [3], 40, False), ([], [], [], 39, False)):
        Z.GRADES.write_text(json.dumps({"follows": f, "grounded": g, "relations": r, "read": n}))
        Z.grade()
        assert json.loads(Z.RESULT.read_text())["pass"] is want
    assert Z.full() == 1


def test_names_under():
    t = "<think>\nThe text lacks the detail for {}.\n</think>\n<answer>CWE-119</answer>"
    assert Z.names_under(t.format("CWE-787"), "CWE-119") and Z.names_under(t.format("Out-of-bounds Write"), "CWE-119")
    assert not Z.names_under(t.format("CWE-79"), "CWE-119") and not Z.names_under(t.format("CWE-119"), "CWE-119")
