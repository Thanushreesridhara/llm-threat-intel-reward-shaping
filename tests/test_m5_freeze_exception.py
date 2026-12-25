"""D84: the freeze exception needs a committed decision, writes the failures into the manifest, and leaves the default check alone. Made-up traces."""
# ruff: noqa: E501

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import m5_v2 as V
except (FileNotFoundError, ModuleNotFoundError) as e:
    pytest.skip(f"modules not present: {e}", allow_module_level=True)

BODY = "".join(json.dumps({"id": f"X-{i}", "sample": s, "trace": "t"}) + "\n" for i, s in ((1, 0), (1, 2), (2, 9)))
SHA = hashlib.sha256(BODY.encode()).hexdigest()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    (tmp_path / "data/manifests").mkdir(parents=True)
    (tmp_path / "DECISIONS.md").write_text(f"| D1 | A freeze of v2.4, hash {SHA}. | x |\n| D2 | Documented exception for v2.4. | x |\n| D3 | An exception for v9. | x |\n")
    git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a], cwd=tmp_path, check=True, capture_output=True)  # noqa: E731
    git("init", "-q")
    git("add", "DECISIONS.md")
    git("commit", "-qm", "x")
    for n, t in (("gates_v24.txt", "pass\n"), ("audit_result_v24.txt", "fail\n"), ("owner_read_result_v24.txt", "3 of 30\n"), ("traces_candidate_v24.jsonl", BODY),
                 ("audit_result_v24.json", json.dumps({"grounded": {"1": "a"}, "relations_named": {str(i): "b" for i in range(6)}, "relations_implied": {"5": "c", "9": "d"}}))):
        (out / n).write_text(t)
    monkeypatch.setattr(V, "ROOT", tmp_path)
    monkeypatch.setattr(V, "OUT", out)
    return tmp_path


def nothing(repo):
    return not (repo / "out/sft_traces_v24.jsonl").exists() and not list((repo / "data/manifests").iterdir())


@pytest.mark.parametrize("d", ["", "D1", "D3", "D9", "yes", "D2 |", ".*"])
def test_needs_a_committed_decision_that_names_the_exception(repo, d):
    assert V.freeze_exception(d) == 1 and nothing(repo)


def test_an_uncommitted_decision_does_not_count(repo):
    with open(repo / "DECISIONS.md", "a") as f:
        f.write("| D4 | Exception for v2.4. | x |\n")
    assert V.freeze_exception("D4") == 1 and nothing(repo)


@pytest.mark.parametrize("name,text", [("gates_v24.txt", "fail\n"), ("audit_result_v24.txt", "pass\n"), ("audit_result_v24.json", "{}"), ("traces_candidate_v24.jsonl", BODY + "{}\n")])
def test_refuses_on_a_failed_gate_a_missing_failure_or_another_file(repo, name, text):
    (repo / "out" / name).write_text(text)
    assert V.freeze_exception("D2") == 1 and nothing(repo)


def test_freezes_once_and_writes_the_failures(repo):
    assert V.freeze_exception("D2") == 0
    f, m = repo / "out/sft_traces_v24.jsonl", repo / "data/manifests/m5_sft_traces_v24.json"
    rec = json.loads(m.read_text())
    assert f.read_text() == BODY and not f.stat().st_mode & 0o222 and not m.stat().st_mode & 0o222
    assert rec["exception_decision"] == "D2" and "FAILED" in rec["status"] and rec["audit_failed_criteria"] == {"relations correct in the pinned graph": "93 of 100, limit 95"}
    assert rec["audit_scores"]["grounded"] == 99 and rec["traces"] == 3 and rec["prompts_with_trace"] == 2 and rec["traces_from_fallback_samples"] == 1
    before = m.read_text()
    assert V.freeze_exception("D2") == 0 and m.read_text() == before
    f.chmod(0o644)
    f.write_text("changed")
    assert V.freeze_exception("D2") == 1 and f.read_text() == "changed"


def test_the_default_check_still_refuses(repo, monkeypatch):
    monkeypatch.setattr(V, "FROZEN", repo / "out/x.jsonl")
    for n in ("gates.txt", "owner_read_result.txt"):
        (repo / "out" / n).write_text("pass\n")
    (repo / "out/audit_result.txt").write_text("fail\n")
    assert V.freeze() == 1 and not V.FROZEN.exists()
    seen = []
    monkeypatch.setattr(V, "freeze", lambda: seen.append("default") or 1)
    monkeypatch.setattr(V, "freeze_exception", lambda d: seen.append(d) or 0)
    for args in (["--freeze"], ["--freeze", "--exception", "D2"], ["--freeze", "--exception", ""]):
        monkeypatch.setattr(sys, "argv", ["m5_v2.py", *args])
        V.main()
    assert seen == ["default", "D2", ""]
