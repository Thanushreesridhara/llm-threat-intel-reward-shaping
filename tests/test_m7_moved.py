"""M7: the check "moved / not moved" of docs/m7_moved_rule.md. Made-up answers; no GPU."""
# ruff: noqa: E501

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import tiny_plan as plan

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import m7_moved as V  # noqa: E402, N812

X, N = plan.X, 250


def policies(seed: int = 0) -> np.ndarray:
    """Model A's answer shares per item: one usual answer (75% on average) and four others."""
    rng = np.random.default_rng(seed)
    top = rng.beta(6, 2, size=N)
    return np.concatenate([top[:, None], rng.dirichlet(np.ones(4), size=N) * (1 - top)[:, None]], axis=1)


def sample(p: np.ndarray, n: int, rng) -> dict:
    names = ["T1", "T2", "T3", "T4", None]  # None: no answer
    return {f"i{k}": [names[x] for x in rng.choice(5, size=n, p=row)] for k, row in enumerate(p)}


def called_moved(p: np.ndarray, q: np.ndarray, repeats: int) -> float:
    rng, hits = np.random.default_rng(1), 0
    for _ in range(repeats):
        ten = sample(p, 10, rng)
        hits += V.moved(sample(q, 5, rng), {k: v[5:] for k, v in ten.items()}, {k: v[:5] for k, v in ten.items()})
    return hits / repeats


def test_the_distance_by_hand():
    assert V.distance(["a"] * 5, ["a"] * 5) == 0 and V.distance(["a"] * 5, ["b"] * 5) == 2
    assert V.distance([None] * 5, ["a"] * 5) == 2 and V.distance([None] * 5, [None] * 5) == 0
    assert V.distance(["a", "b"], ["a", "a"]) == pytest.approx(0 + 1 - 2 * 0.5)
    rng, p = np.random.default_rng(0), policies()[:1]
    mean = np.mean([V.distance(sample(p, 5, rng)["i0"], sample(p, 5, rng)["i0"]) for _ in range(4000)])
    assert abs(mean) < 0.02  # no bias: the same model is at distance 0


def test_the_same_model_has_not_moved_and_a_surer_or_changed_one_has():
    p = policies()
    surer = p**3 / (p**3).sum(axis=1, keepdims=True)
    changed = p.copy()
    changed[:38] = np.roll(p[:38], 1, axis=1)  # another usual answer on 15% of the items
    assert called_moved(p, p, 60) <= 0.1
    assert called_moved(p, surer, 15) == 1  # the share of unequal answers would never see this one
    assert called_moved(p, changed, 15) == 1


def folder(path: Path, answers: dict, adapter: str, samples: int) -> None:
    from run_eval import SAMPLING

    path.mkdir(parents=True)
    config = {"system": "adapter", "samples": samples, "sampling": SAMPLING, "cap": 4096, "limit": None}
    (path / "config.json").write_text(json.dumps(config | {"adapter": {"adapter_sha256": adapter}}))
    # no gold ID, type or score in the rows: the check has to work without them
    rows = [{"id": k, "sample": n, "outcome_4096": {"answer": a}} for k, v in answers.items() for n, a in enumerate(v)]
    (path / "dev-select.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """The plan up to the check. Of the three finished runs of seed 42, C is much surer than Model A; B' and R are Model A again."""
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com"]
    files = {V.RULE: "rule", "scripts/m7_moved.py": "code", "src/ctirl/eval/stats.py": "code", "scripts/run_eval.py": "code",
             V.P.MANIFEST: json.dumps(plan.manifest()), X.SEEDS: json.dumps({"seeds": X.ALL_SEEDS[:5]}), "DECISIONS.md": "none\n"}
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    for command in (["git", "init", "-q"], [*git, "add", "."], [*git, "commit", "-qm", "x"]):
        subprocess.run(command, cwd=tmp_path, check=True, capture_output=True)
    for module, name, value in ((V, "ROOT", tmp_path), (X, "ROOT", tmp_path), (X, "OUT", tmp_path / "outputs/m7")):
        monkeypatch.setattr(module, name, value)
    plan.pass_gpu_checks(tmp_path)
    rng, p = np.random.default_rng(3), policies()
    folder(tmp_path / "outputs/m7/devselect/model_a", sample(p, 10, rng), "a", 10)
    for arm, q in {"Bp": p, "C": p**3 / (p**3).sum(axis=1, keepdims=True), "R": p}.items():
        run = plan.finish(tmp_path, f"{arm}_42", {"adapter_sha256": arm, "of": 500})
        folder(run / "devselect/step-0500", sample(q, 5, rng), arm, 5)
    return tmp_path


def test_it_prints_moved_or_not_moved_and_nothing_else(repo, capsys):
    assert V.main() == 0
    assert capsys.readouterr().out == "B': not moved\nC: moved\nR: not moved\n"
    saved = json.loads((repo / "outputs/m7/moved.json").read_text())
    assert saved["moved"] == {"Bp": False, "C": True, "R": False} and set(saved) == {"moved", "rule_sha256", "allowed_by_the_owner"}
    assert saved["allowed_by_the_owner"] == {"changed_conditions": [], "stops": [], "not_finite": []}  # nothing so far
    assert V.main() == 1 and "already" in capsys.readouterr().out  # one check


def test_it_stops_only_if_no_arm_has_moved(repo, capsys):
    source = repo / "outputs/m7/runs/Bp_42/devselect/step-0500/dev-select.jsonl"
    (repo / "outputs/m7/runs/C_42/devselect/step-0500/dev-select.jsonl").write_text(source.read_text())
    assert V.main() == 3
    lines = capsys.readouterr().out.splitlines()
    assert lines == ["B': not moved", "C: not moved", "R: not moved", "STOP AND ASK: no arm has moved from Model A"]


def test_it_lists_every_change_and_every_stop_that_the_owner_has_let_pass(repo, capsys):
    config = repo / "outputs/m7/runs/R_42/config.json"
    config.write_text(json.dumps(json.loads(config.read_text()) | {"code": "older"}))
    plan.stop(repo, "runs/C_42", 7)
    rows, shown = [], ""
    for number in ("D7", "D8"):
        assert V.main() == 3 and not (repo / "outputs/m7/moved.json").exists()
        shown = capsys.readouterr().out
        rows.append(plan.approval(number, plan.wanted(shown)[0].replace("<reason>", "the code for the resume was corrected")))
        commit(repo, "DECISIONS.md", "".join(r + "\n" for r in rows))
    assert V.main() == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[:3] == ["B': not moved", "C: moved", "R: not moved"] and len(lines) == 5
    assert any("R_42" in x and "the code for the resume was corrected" in x for x in lines[3:]) and any("C_42, step 7" in x for x in lines[3:])
    found = json.loads((repo / "outputs/m7/moved.json").read_text())["allowed_by_the_owner"]
    assert [(c["reason"], c["runs"], c["what"]) for c in found["changed_conditions"]] == [("the code for the resume was corrected", ["R_42"], ["training code"])]
    assert [(s["run"], s["step"], s["kind"]) for s in found["stops"]] == [("C_42", 7, "log-probability")] and found["not_finite"] == []
    assert {found["stops"][0]["decision"], found["changed_conditions"][0]["decision"]} == {"D7", "D8"}


def commit(repo: Path, name: str, text: str) -> None:
    (repo / name).write_text(text)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qam", "y"], cwd=repo, check=True)


def test_weights_that_are_not_finite_stop_the_check_and_never_count_as_moved(repo, capsys):
    plan.finish(repo, "C_42", {"adapter_sha256": "C", "of": 500, "finite_weights": False})
    assert V.main() == 3 and not (repo / "outputs/m7/moved.json").exists()
    out = capsys.readouterr().out
    assert out.startswith("STOP AND ASK: the weights are not finite numbers in C_42") and "moved\n" not in out
    # the owner lets M7 go on: C has still not moved, and neither have the other two
    commit(repo, "DECISIONS.md", plan.approval("D7", X.GO_ON.format("C_42")) + "\n")
    assert V.main() == 3
    out = capsys.readouterr().out
    assert "C: not moved (its weights are not finite numbers" in out and "STOP AND ASK: no arm has moved" in out
    saved = json.loads((repo / "outputs/m7/moved.json").read_text())
    assert saved["moved"] == {"Bp": False, "C": False, "R": False} and saved["allowed_by_the_owner"]["not_finite"] == [{"run": "C_42", "decision": "D7"}]


def test_started_by_hand_it_has_the_checks_of_the_runner(repo, capsys):
    def refused(code: int, reason: str) -> None:
        assert V.main() == code and reason in capsys.readouterr().out and not (repo / "outputs/m7/moved.json").exists()

    for name in ("scripts/run_eval.py", "scripts/open_pools.py", "scripts/m4_counts.py"):  # changed, or new and not committed
        (repo / name).write_text("changed")
        refused(1, f"not committed: {name}")
        if name == "scripts/run_eval.py":
            (repo / name).write_text("code")
        else:
            (repo / name).unlink()
    answers = repo / "outputs/m7/runs/R_42/devselect.jsonl"
    answers.rename(repo / "aside")
    refused(1, "these steps come first: dev-select R_42")
    (repo / "aside").rename(answers)
    commit(repo, X.SEEDS, json.dumps({"seeds": [42, 1337, 7]}))
    with pytest.raises(SystemExit, match="other seeds than the plan"):
        V.main()
    commit(repo, X.SEEDS, json.dumps({"seeds": X.ALL_SEEDS}))
    commit(repo, "scripts/run_eval.py", "other code")
    refused(3, "STOP AND ASK: these runs were made under other conditions")


def test_it_refuses_other_answers_a_changed_rule_and_unfinished_runs(repo, capsys):
    config = repo / "outputs/m7/runs/C_42/devselect/step-0500/config.json"
    good = config.read_text()
    for change in ({"adapter": {"adapter_sha256": "x"}}, {"samples": 3}, {"limit": 50}):
        config.write_text(json.dumps(json.loads(good) | change))
        with pytest.raises(SystemExit, match="other settings or by another model"):
            V.main()
    config.write_text(good)
    rows = config.with_name("dev-select.jsonl")
    lines = rows.read_text().splitlines(keepends=True)
    rows.write_text("".join(lines[:-1]))
    with pytest.raises(SystemExit, match="5 answers for every item"):
        V.main()
    rows.write_text("".join(lines[:-5]))
    with pytest.raises(SystemExit, match="not for the same items"):
        V.main()
    rows.write_text("".join(lines))
    (repo / "outputs/m7/runs/R_42/runs.jsonl").rename(repo / "aside")
    assert V.main() == 1 and "these steps come first: train R_42" in capsys.readouterr().out
    (repo / "aside").rename(repo / "outputs/m7/runs/R_42/runs.jsonl")
    (repo / V.RULE).write_text("another rule")
    assert V.main() == 1 and "docs/m7_moved_rule.md" in capsys.readouterr().out
    assert not (repo / "outputs/m7/moved.json").exists()


def test_the_code_does_not_touch_gold_types_or_scores():
    body = (ROOT / "scripts/m7_moved.py").read_text().split('"""', 2)[2]
    assert not re.search(r'"gold"|"type"|score|exact|accuracy', body)
