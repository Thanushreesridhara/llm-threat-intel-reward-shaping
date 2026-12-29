"""M7, scripts/m7_all.py: the order, the two planned stops, crashes, refusals, and the whole milestone in small. No GPU."""
# ruff: noqa: E501

import contextlib
import fcntl
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import tiny_world
from tiny_plan import approval, logged, saved, stop, wanted

import m7_accept as A  # isort: skip  # tiny_world has added scripts/ to the path
import m7_all as Y  # isort: skip

G, P, V, X = tiny_world.G, tiny_world.P, tiny_world.V, tiny_world.X
ROOT, git, commit, write, tiny = tiny_world.ROOT, tiny_world.git, tiny_world.commit, tiny_world.write, tiny_world.tiny
RUN = ["--smoke", "D1", "--train", "D2"]


# --- the order, with steps that only leave their files behind ---------------------------------------------------------


class Steps:
    """Stands in for `launch`. `faults` maps a step to what its next starts do: a line and an exit code instead of its work."""

    def __init__(self, root: Path):
        self.root, self.started, self.faults, self.moved, self.go = root, [], {}, True, True

    def __call__(self, command: list[str], log: Path, lock) -> tuple[int, list[str]]:
        words = [w for w in command if w not in (sys.executable, "-u", "bash")]
        name = " ".join(w.removeprefix("scripts/") for w in words)
        self.started.append(name)
        key = next((k for k in self.faults if k in name and self.faults[k]), None)
        if key:
            fault = self.faults[key].pop(0)
            if step := fault.get("checkpoint"):
                run = self.run(words)
                write(run, "config.json", saved(self.root))
                for file in G.CHECKPOINT_FILES:
                    write(run, f"checkpoints/checkpoint-{step}/{file}", "")
            return fault["code"], ["something", fault["line"]]
        return self.work(words)

    def run(self, words: list[str]) -> Path:
        return X.OUT / "runs/{}_{}".format(*(words[words.index(k) + 1] for k in ("--arm", "--seed")))

    def work(self, words: list[str]) -> tuple[int, list[str]]:
        kind = words[1] if words[0] == "scripts/m7_grpo.py" else words[0]
        if kind == "scripts/m7_smoke.sh":
            timing = {"mean_step_seconds": 18.0, "c1_step_seconds": [108.0], "hours_500_steps": 2.5}
            write(X.smoke_folder(P.load_manifest(self.root)), "result.json", json.dumps({"passed": True, "timing": timing}))
        elif kind == "seeds":
            write(self.root, X.SEEDS, json.dumps({"seeds": [42, 1337, 7]}))
        elif kind == "train":
            write(self.run(words), "config.json", saved(self.root))
            write(self.run(words), "runs.jsonl", json.dumps({"adapter_sha256": "x"}) + "\n")
        elif kind == "devselect" and "--model-a" in words:
            write(X.OUT, "devselect/model_a/dev-select.jsonl", "")
        elif kind == "devselect":
            write(self.run(words), "devselect.jsonl", "")
        elif kind == "scripts/m7_moved.py":
            write(X.OUT, "moved.json", json.dumps({"moved": dict.fromkeys(X.MAIN, self.moved)}))
            return (0, ["C: moved"]) if self.moved else (3, ["C: not moved", "STOP AND ASK: no arm has moved from Model A"])
        elif kind == "scripts/m7_accept.py":
            write(X.OUT, "accept.json", json.dumps({"go": self.go}))
            return (0, ["GO to M10"]) if self.go else (3, ["NO-GO: stop and ask"])
        return 0, ["done"]


@pytest.fixture
def plan(tmp_path, monkeypatch):
    """A scratch repository with a frozen pool, and steps that only leave their files behind."""
    git(tmp_path, "init", "-q")
    manifest = {"shallow": {"runs": True, "correlation_with_c": 0.9}, "ids_sha256": "i", "files_sha256": {P.CONTROL: "r"}, "source": {"adapter_sha256": "a", "texts_sha256": "t"}}
    write(tmp_path, P.MANIFEST, json.dumps(manifest))
    commit(tmp_path, P.MANIFEST)
    launch = Steps(tmp_path)
    for module, name, value in ((Y, "ROOT", tmp_path), (X, "ROOT", tmp_path), (X, "OUT", tmp_path / "outputs/m7"), (X, "ALL_SEEDS", (42, 1337, 7)), (Y, "launch", launch), (Y, "in_the_way", lambda: None)):
        monkeypatch.setattr(module, name, value)
    return launch


def names(started: list[str]) -> list[str]:
    """'m7_grpo.py train --arm C --seed 42 --go D2' becomes 'train C 42'."""
    return [re.sub(r"m7_grpo\.py |--arm |--seed |--go D2| D1$|\.py|\.sh", "", s).strip() for s in started]


def seed(number: int, *arms: str) -> list[str]:
    return [f"{kind} {arm} {number}" for arm in arms for kind in ("train", "devselect")]


def test_everything_runs_in_the_order_of_the_plan_with_two_planned_stops(plan, capsys):
    assert Y.main(RUN) == 0
    assert names(plan.started) == ["m7_smoke", "seeds"]
    out = capsys.readouterr().out
    assert f"STOP as planned: commit {X.SEEDS}, then start the same command again. 14 runs and about" in out
    assert Y.main(RUN) == 0 and len(plan.started) == 2  # still not committed
    commit(plan.root, X.SEEDS)
    # 13 runs of 500 steps x 18 s and C1 with 1,000 x 108 s, 5 Dev-Select passes per 500 steps and 14 on the last items, 3 minutes each
    assert Y.hours_left() == f"14 runs and about {13 * 2.5 + 30 + 0.05 * (13 * 5 + 10 + 14):.0f} GPU hours left"

    plan.started.clear()
    assert Y.main(RUN) == 0
    assert names(plan.started) == [*seed(42, "Bp", "C", "R"), "devselect --model-a", "m7_moved"]
    assert "STOP as planned after seed 42" in capsys.readouterr().out

    plan.started.clear()
    assert Y.main(RUN) == 0  # started again: the rest without a stop
    assert names(plan.started) == [*seed(42, "Bpp"), *seed(1337, "Bp", "C", "R", "Bpp"), *seed(7, "Bp", "C", "R", "Bpp"), *seed(42, "C1", "C2"), "m7_accept"]
    out = capsys.readouterr().out
    assert "GO to M10" in out and "M7 is finished" in out
    assert Y.main(RUN) == 0 and names(plan.started)[-1] == "m7_accept" and len(plan.started) == 23  # nothing runs twice


def test_the_order_is_the_one_that_the_training_script_enforces(plan):
    """Every step after the GPU checks is allowed at the moment at which the runner starts it, and not one step earlier."""
    inner, asked, early = plan.work, [], []

    def work(words):
        manifest = P.load_manifest(plan.root)
        if X.passed(manifest) and X.decided_seeds():
            steps = X.order(manifest, X.decided_seeds())
            now = next(n for n, s in enumerate(steps) if not s.done())
            asked.append(X.why_not_yet(steps[now].name, manifest))
            early.extend(X.why_not_yet(s.name, manifest) for s in steps[now + 1 :])
        return inner(words)

    plan.work = work
    Y.main(RUN)
    commit(plan.root, X.SEEDS)
    assert (Y.main(RUN), Y.main(RUN)) == (0, 0)
    assert asked == [None] * (14 * 2 + 3) and early and all("these steps come first: " in reason for reason in early)


def test_b_double_prime_is_left_out_if_it_does_not_run(plan):
    manifest = json.loads((plan.root / P.MANIFEST).read_text()) | {"shallow": {"runs": False, "correlation_with_c": 0.99}}
    write(plan.root, P.MANIFEST, json.dumps(manifest))
    commit(plan.root, P.MANIFEST)
    Y.main(RUN)
    commit(plan.root, X.SEEDS)
    Y.main(RUN)
    Y.main(RUN)
    assert not [s for s in plan.started if "Bpp" in s] and len(plan.started) == 2 + 2 * 11 + 2 + 1


def test_no_arm_has_moved_or_a_no_go_means_stop_and_ask(plan, capsys):
    plan.moved = False
    Y.main(RUN)
    commit(plan.root, X.SEEDS)
    assert Y.main(RUN) == 3 and "STOP AND ASK: no arm has moved" in capsys.readouterr().out
    count = len(plan.started)
    assert Y.main(RUN) == 3 and len(plan.started) == count  # starting it again does not get past it
    assert "STOP AND ASK: no arm has moved" in capsys.readouterr().out
    write(X.OUT, "moved.json", json.dumps({"moved": {"C": True}}))
    plan.go = False
    assert Y.main(RUN) == 3 and "NO-GO: stop and ask" in capsys.readouterr().out
    assert Y.main(RUN) == 3 and plan.started[-1] == "m7_accept.py --go D2" and plan.started.count("m7_accept.py --go D2") == 1


def ready(plan) -> None:
    Y.main(RUN)
    commit(plan.root, X.SEEDS)
    plan.started.clear()


def test_a_crashed_run_is_resumed_as_long_as_it_gets_on(plan, capsys):
    ready(plan)
    crash = {"line": "RuntimeError: made up", "code": 1}
    plan.faults = {"train --arm C": [crash | {"checkpoint": 25}, crash | {"checkpoint": 75}, crash, crash | {"checkpoint": 100}, crash]}
    assert Y.main(RUN) == 0
    runs = [s for s in plan.started if "train --arm C " in s]
    assert len(runs) == 6 and "--resume" not in runs[0] and all(s.endswith("--resume") for s in runs[1:])
    out = capsys.readouterr().out
    assert out.count("CRASHED train C_42, exit code 1: RuntimeError: made up") == 5 and "DONE train C_42" in out


def test_two_crashes_at_the_same_point_stop_the_script(plan, capsys):
    ready(plan)
    crash = {"line": "RuntimeError: made up", "code": 1}
    plan.faults = {"train --arm C": [crash | {"checkpoint": 25}, crash, crash]}
    assert Y.main(RUN) == 1
    assert len([s for s in plan.started if "train --arm C " in s]) == 3 and plan.started[-1].startswith("m7_grpo.py train --arm C")
    assert "FAILED train C_42, exit code 1: RuntimeError: made up (see logs/m7_all_train_C_42.log)" in capsys.readouterr().out
    assert Y.main(RUN) == 0  # started again by hand: it goes on from there


@pytest.mark.parametrize(("line", "code", "word"), [("ABORT: needs --go with a committed owner decision", 1, "REFUSED"), ("STEP 7/500", -signal.SIGTERM, "STOPPED by hand"),
                                                    ("STEP 7/500", -signal.SIGINT, "STOPPED by hand")])
def test_a_refusal_or_a_run_stopped_by_hand_is_final(plan, capsys, line, code, word):
    ready(plan)
    plan.faults = {"train --arm C": [{"line": line, "code": code, "checkpoint": 25}]}
    assert Y.main(RUN) == 1
    assert len([s for s in plan.started if "train --arm C " in s]) == 1 and f"{word} train C_42" in capsys.readouterr().out


def test_failed_gpu_checks_are_not_tried_again(plan, capsys):
    plan.faults = {"m7_smoke": [{"line": "GPU CHECKS FAILED: no run may start", "code": 1}]}
    assert Y.main(RUN) == 1 and names(plan.started) == ["m7_smoke"]
    assert "FAILED GPU checks and timing run" in capsys.readouterr().out


@pytest.mark.parametrize("file", ["uv.lock", "scripts/m7_grpo.py", "scripts/open_pools.py", "scripts/run_eval.py", "scripts/m4_counts.py", "src/ctirl/train/grpo.py"])
def test_changed_training_code_stops_before_the_gpu_checks_run_again(plan, capsys, file):
    ready(plan)
    assert Y.main(RUN) == 0
    plan.started.clear()
    write(plan.root, file, "changed and committed")
    commit(plan.root, file)
    assert Y.main(RUN) == 3 and not plan.started
    out = capsys.readouterr().out
    assert "STOP AND ASK: these runs were made under other conditions than the present ones" in out and "C_42 (training code)" in out


def test_any_other_condition_that_differs_from_earlier_runs_stops_too(plan, capsys, monkeypatch):
    ready(plan)
    assert Y.main(RUN) == 0
    plan.started.clear()
    capsys.readouterr()

    def stops(what: str) -> None:
        assert Y.main(RUN) == 3 and not plan.started and f"C_42 ({what})" in capsys.readouterr().out
        for name in ("train Bpp_42", "dev-select C_42", "go or no-go"):  # and a step that is started by hand
            assert X.why_not_yet(name, P.load_manifest(plan.root)).startswith("STOP AND ASK: these runs were made under other conditions")

    now = G.versions()
    with monkeypatch.context() as m:
        m.setattr(G, "versions", lambda: now | {"vllm": "0.0.0"})
        stops("packages")
    with monkeypatch.context() as m:
        m.setitem(G.SETTINGS["trainer"], "learning_rate", 2e-5)
        stops("settings")
    with monkeypatch.context() as m:
        m.setitem(P.open_pools.GRPO_SAMPLING, "temperature", 0.123)
        stops("sampling")
    good = json.loads((plan.root / P.MANIFEST).read_text())
    for what, change in (("prompt pool", {"ids_sha256": "other"}), ("prompt pool", {"source": good["source"] | {"texts_sha256": "other"}}),
                         ("credit file of R", {"files_sha256": {P.CONTROL: "other"}}), ("Model A", {"source": good["source"] | {"adapter_sha256": "other"}})):
        write(plan.root, P.MANIFEST, json.dumps(good | change))
        commit(plan.root, P.MANIFEST)
        stops(what)
    write(plan.root, P.MANIFEST, json.dumps(good))
    commit(plan.root, P.MANIFEST)
    one = X.OUT / "runs/C_42/config.json"
    body = one.read_text()
    one.write_text(json.dumps(json.loads(body) | {"overrides": {"learning_rate": 1}}))
    stops("settings")
    one.write_text(json.dumps({"code": json.loads(body)["code"]}))  # a run that did not save its conditions cannot be compared
    assert Y.main(RUN) == 3 and not plan.started
    one.write_text(body)
    assert Y.main(RUN) == 0 and plan.started


def test_only_the_two_seed_lists_of_the_plan_are_taken(plan, monkeypatch):
    monkeypatch.setattr(X, "ALL_SEEDS", (42, 1337, 80085, 7, 2024, 11, 101, 555, 3407, 9001))
    for seeds, good in ((X.ALL_SEEDS, True), (X.ALL_SEEDS[:5], True), (X.ALL_SEEDS[:3], False), (X.ALL_SEEDS[:9], False), (X.ALL_SEEDS[:5][::-1], False),
                        ((42, 1337, 80085, 7, 2025), False), ((42,), False), ((), False)):
        write(plan.root, X.SEEDS, json.dumps({"seeds": list(seeds)}))
        assert X.decided_seeds() is None  # not committed
        commit(plan.root, X.SEEDS)
        if good:
            assert X.decided_seeds() == list(seeds)
        else:
            with pytest.raises(SystemExit, match="other seeds than the plan"):
                X.decided_seeds()


def test_weights_that_are_not_finite_stop_everything_until_the_owner_has_decided(plan, capsys):
    ready(plan)
    record = {"adapter_sha256": "x", "finite_weights": False}
    inner = plan.work

    def work(words):
        done = inner(words)
        if "train" in words and "C" in words:
            write(plan.run(words), "runs.jsonl", json.dumps(record) + "\n")
            return 3, ["STOP AND ASK: the weights are not finite numbers in C_42"]
        return done

    plan.work = work
    assert Y.main(RUN) == 3 and names(plan.started) == [*seed(42, "Bp"), "train C 42"]
    assert "STOP AND ASK: the weights are not finite numbers in C_42" in capsys.readouterr().out
    assert Y.main(RUN) == 3 and len(plan.started) == 3  # starting it again does not get past it
    row = "| D99 | APPROVED: go on with M7 after weights that are not finite in C_42 | Owner |"
    assert row.replace("D99", "Dnn") in capsys.readouterr().out  # the number is for the owner to fill in
    for text, code in ((row.replace("C_42", "R_42"), 3), (row.replace("Owner |", "Owner to decide |"), 3), (row, 0)):
        write(plan.root, "DECISIONS.md", text + "\n")
        commit(plan.root, "DECISIONS.md")
        assert Y.main(RUN) == code


def decide(plan, *rows: str) -> None:
    file = plan.root / "DECISIONS.md"
    write(plan.root, "DECISIONS.md", (file.read_text() if file.exists() else "") + "".join(r + "\n" for r in rows))
    commit(plan.root, "DECISIONS.md")


@pytest.mark.parametrize(("run", "kind"), [("runs/C_42", "log-probability"), ("runs/C_42", "KL"), ("smoke/0123456789ab/engine", "log-probability")])
def test_a_saved_stop_keeps_the_runner_from_starting_anything_and_status_shows_it(plan, capsys, run, kind):
    ready(plan)
    stop(plan.root, run, 7, kind)  # also one of GPU checks for code that has changed since
    capsys.readouterr()
    assert Y.main(RUN) == 3 and not plan.started
    name, words = run.split("/")[-1], wanted(capsys.readouterr().out)
    assert len(words) == 1 and kind in words[0] and name in words[0] and "step 7" in words[0]
    assert Y.main(["--status"]) == 0
    shown = capsys.readouterr().out
    assert f"{name}, step 7: made up {kind}" in shown and "OPEN" in shown and wanted(shown) == words and "next: " in shown
    decide(plan, approval("D30", words[0].replace("step 7", "step 8")))
    assert Y.main(RUN) == 3 and not plan.started
    decide(plan, approval("D31", words[0]))
    assert Y.main(RUN) == 0 and plan.started
    capsys.readouterr()
    assert Y.main(["--status"]) == 0
    shown = capsys.readouterr().out
    assert f"{name}, step 7: made up {kind}" in shown and "D31" in shown and "OPEN" not in shown  # it stays visible


def test_a_file_of_stops_that_cannot_be_read_stops_too(plan, capsys):
    ready(plan)
    stop(plan.root, "runs/C_42", 7)
    file = X.OUT / "stops.jsonl"
    for text in (file.read_text()[:-20], "7\n", "{}\n", ""):  # cut short by a crash, or not a stop at all; an empty file is none
        file.write_text(text)
        assert Y.main(RUN) == (3 if text else 0) and bool(plan.started) is (not text) and ("stops.jsonl" in capsys.readouterr().out) is bool(text)
        assert Y.main(["--status"]) == 0 and ("stops.jsonl" in capsys.readouterr().out) is bool(text)


def asks(plan, capsys) -> list[str]:
    capsys.readouterr()
    plan.started.clear()
    assert Y.main(RUN) == 3 and not plan.started
    return wanted(capsys.readouterr().out)


@pytest.mark.parametrize("file", ["metrics.jsonl", "metrics.redone.jsonl"])
@pytest.mark.parametrize("run", ["runs/C_42", "smoke/0123456789ab/engine", "smoke/0123456789ab/engine.broken-1767030000"])
@pytest.mark.parametrize("kind", ["log-probability", "KL"])
def test_a_fault_in_the_log_of_a_run_blocks_also_if_the_file_of_stops_is_gone_or_names_something_else(plan, capsys, file, run, kind):
    ready(plan)
    logged(plan.root, run, 6, "", file)
    logged(plan.root, run, 7, kind, file)
    path = run.split(".broken")[0]
    name = "C_42" if path.startswith("runs") else "GPU check engine"
    words = f"go on with M7 after the {kind} stop in {name} at step 7"
    stops = X.OUT / "stops.jsonl"
    assert asks(plan, capsys) == [words]  # there is no file
    stops.write_text("")
    assert asks(plan, capsys) == [words]
    assert Y.main(["--status"]) == 0 and "stops.jsonl" in (shown := capsys.readouterr().out) and "OPEN" in shown
    other = "KL" if kind != "KL" else "log-probability"
    for wrong in ((path, 8, kind), (path.replace("C_42", "R_42").replace("engine", "timing"), 7, kind), (path, 7, other)):
        stops.unlink()
        stop(plan.root, *wrong)
        found = asks(plan, capsys)
        assert len(found) == 2 and words in found  # the row for what the file says is not enough
    stops.unlink()
    stop(plan.root, path, 7, kind)
    assert asks(plan, capsys) == [words]  # one stop, one row
    decide(plan, approval("D30", words))
    assert Y.main(RUN) == 0 and plan.started
    stops.unlink()  # the owner has named this run and this step, so nothing new is open, but it stays visible
    capsys.readouterr()
    assert Y.main(["--status"]) == 0
    shown = capsys.readouterr().out
    assert "OPEN" not in shown and "D30" in shown and "step 7" in shown and "stops.jsonl" in shown


def test_two_faults_at_the_same_step_need_two_rows_also_from_the_logs_alone(plan, capsys):
    ready(plan)
    for file, clock in (("metrics.redone.jsonl", 1.0), ("metrics.jsonl", 2.0), ("metrics.jsonl", 1.0)):  # the last one: a crash while the row was moved left it in both
        logged(plan.root, "runs/C_42", 7, file=file, clock=clock)
    stop(plan.root, "runs/C_42", 7)
    words = "go on with M7 after the log-probability stop in C_42 at step 7"
    assert asks(plan, capsys) == [words, words + ", time 2"]


def test_the_log_of_a_run_without_a_gap_value_blocks_and_that_of_the_beta_test_does_not(plan, capsys):
    ready(plan)
    write(X.OUT, "smoke/0123456789ab/beta0/metrics.jsonl", json.dumps({"step": 1, "kl": 0.1, "reference_passes": 1, "library": {G.LOGP_GAP: 0.01}}) + "\n")  # part 2 scores a reference on purpose
    assert X.stop_and_ask(P.load_manifest(plan.root)) is None
    for n, library in enumerate(({}, {G.LOGP_GAP: float("nan")})):
        write(X.OUT, "runs/C_42/metrics.jsonl", json.dumps({"step": n, "kl": None, "reference_passes": 0, "library": library}) + "\n")
        assert asks(plan, capsys) == [f"go on with M7 after the log-probability stop in C_42 at step {n}"]


def test_a_log_that_cannot_be_read_blocks(plan, capsys):
    ready(plan)
    write(X.OUT, "runs/C_42/metrics.jsonl", '{"step": 1\n{"step": 2}\n')
    assert asks(plan, capsys) == [] and Y.main(["--status"]) == 0 and "cannot be read" in capsys.readouterr().out


def test_stop_m7_stops_the_runner_before_every_step_and_resume_m7_lets_it_go_on(plan, capsys):
    ready(plan)
    inner = plan.work

    def work(words):
        if "train" in words and "C" in words:
            write(plan.root, "DECISIONS.md", "| D50 | STOP M7 | Owner |\n")  # written while C is training
        return inner(words)

    plan.work = work
    assert Y.main(RUN) == 3 and names(plan.started) == [*seed(42, "Bp"), "train C 42"]
    assert "STOP AND ASK: " in (shown := capsys.readouterr().out) and "| Dnn | RESUME M7 | Owner |" in shown
    assert Y.main(["--status"]) == 0 and "OPEN: " in (shown := capsys.readouterr().out) and "RESUME M7" in shown
    decide(plan, "| D51 | RESUME M7 | Owner |")
    plan.work = inner
    assert Y.main(RUN) == 0


def test_every_open_question_is_named_at_once(plan, capsys):
    ready(plan)
    stop(plan.root, "runs/C_42", 7)
    stop(plan.root, "runs/R_42", 9, "KL")
    write(X.OUT, "runs/Bp_42/runs.jsonl", json.dumps({"adapter_sha256": "x", "finite_weights": False}) + "\n")
    write(X.OUT, "runs/Bp_42/config.json", saved(plan.root))
    capsys.readouterr()
    assert Y.main(RUN) == 3 and len(wanted(capsys.readouterr().out)) == 3


def test_changed_conditions_go_on_only_with_a_row_that_names_both_hashes_and_the_reason(plan, capsys):
    ready(plan)
    assert Y.main(RUN) == 0  # seed 42 of the three arms
    plan.started.clear()
    capsys.readouterr()
    write(plan.root, "uv.lock", "one package is newer")
    commit(plan.root, "uv.lock")

    def asked() -> list[str]:
        assert Y.main(RUN) == 3 and not plan.started
        return wanted(capsys.readouterr().out)

    words = asked()
    assert len(words) == 1
    form = re.fullmatch(r"(go on with M7 with changed conditions )([0-9a-f]{12}) to ([0-9a-f]{12}), because <reason>", words[0])
    old, new = form[2], form[3]
    assert old != new
    reason = "the resume code had an error that this version corrects"
    good = f"{form[1]}{old} to {new}, because {reason}"
    bad = [words[0], good.replace(reason, ""), good.replace(reason, "x"), good.split(", because")[0], good.replace(old, "0" * 12), good.replace(new, "0" * 12),
           f"{form[1]}{new} to {old}, because {reason}", good + ", if the checks pass", good + "?", good + ", but not yet approved"]
    for n, text in enumerate(bad):
        decide(plan, approval(f"D{40 + n}", text))
        assert asked() == words, text
    decide(plan, approval("D60", good))
    assert Y.main(RUN) == 0
    assert names(plan.started)[:2] == ["m7_smoke", "train Bpp 42"]  # the GPU checks run again, the finished runs do not
    shown = capsys.readouterr().out.splitlines()
    line = [x for x in shown if old in x and new in x and "D60" in x and reason in x and "C_42" in x and "training code" in x]
    assert line and shown.index(line[-1]) > max(n for n, x in enumerate(shown) if "GO to M10" in x)  # the last report names it
    assert Y.main(["--status"]) == 0
    assert any(old in x and new in x and "D60" in x and reason in x for x in capsys.readouterr().out.splitlines())

    # a second change needs its own rows: one for the runs from before the first change and one for those after it
    (X.OUT / "accept.json").unlink()
    plan.started.clear()
    write(plan.root, "uv.lock", "another one is newer")
    commit(plan.root, "uv.lock")
    words = asked()
    assert len(words) == 2 and old in words[0] + words[1] and new in words[0] + words[1]
    decide(plan, approval("D61", words[0].replace("<reason>", reason)))
    assert asked() == words[1:]
    decide(plan, approval("D62", words[1].replace("<reason>", reason)), "| D63 | D60 is withdrawn | Owner |")  # no longer needed
    assert Y.main(RUN) == 0
    capsys.readouterr()
    decide(plan, "| D64 | I take D61 back | Owner |")
    plan.started.clear()
    assert asked() == words[:1]


def test_a_withdrawn_choice_of_model_a_or_a_withdrawn_freeze_stops_everything(plan, capsys):
    manifest = json.loads((plan.root / P.MANIFEST).read_text())
    manifest |= {"decision": "D3", "source": manifest["source"] | {"model_a": "outputs/m6/sft/v24_42/adapter", "model_a_decision": "D4"}}
    write(plan.root, P.MANIFEST, json.dumps(manifest))
    commit(plan.root, P.MANIFEST)
    decide(plan, approval("D3", P.GO_FREEZE), approval("D4", "Model A is v24_42"))
    ready(plan)
    for number, row, words in (("D4", "| D5 | D4 is withdrawn | Owner |", "Model A is v24_42"), ("D3", "| D7 | WITHDRAWN: D3 | Owner |", P.GO_FREEZE)):
        decide(plan, row)
        plan.started.clear()
        capsys.readouterr()
        assert Y.main(RUN) == 3 and not plan.started
        shown = capsys.readouterr().out
        assert "STOP AND ASK: " in shown and number in shown and wanted(shown) == [words]
        decide(plan, approval(f"D{int(row[3]) + 1}", words))
        assert X.stop_and_ask(P.load_manifest(plan.root)) is None  # approved again
    rows = [approval("D3", P.GO_FREEZE), approval("D4", "Model A is v24_42")]
    for text, asked in ((rows, []), ([rows[0], "| D4 | taken out | Owner |"], ["Model A is v24_42"]), (rows[1:], [P.GO_FREEZE]),
                        ([*rows, "| D4 | another row with this number | Owner |"], ["Model A is v24_42"])):  # the row itself was changed or taken out
        write(plan.root, "DECISIONS.md", "".join(f"{x}\n" for x in text))
        commit(plan.root, "DECISIONS.md")
        assert wanted(X.stop_and_ask(P.load_manifest(plan.root)) or "") == asked


def test_a_run_that_says_stop_and_ask_is_not_tried_again(plan, capsys):
    ready(plan)
    plan.faults = {"train --arm C": [{"line": "STOP AND ASK: step 7: the log-probabilities are too far apart", "code": 3, "checkpoint": 25}]}
    assert Y.main(RUN) == 3 and len([s for s in plan.started if "train --arm C " in s]) == 1
    assert "STOP AND ASK: step 7" in capsys.readouterr().out


def test_without_a_frozen_pool_nothing_starts(plan):
    git(plan.root, "rm", "-q", "--cached", P.MANIFEST)
    git(plan.root, "commit", "-qm", "x")
    for argv in (RUN, ["--status"]):
        with pytest.raises(SystemExit, match="not frozen"):
            Y.main(argv)
    assert not plan.started and not X.OUT.exists()


def test_status_starts_nothing(plan, capsys):
    assert Y.main(["--status"]) == 0
    assert capsys.readouterr().out.splitlines() == ["done: 1 of 4 steps known so far", "next: GPU checks and timing run", "GPU hours left: known after the timing run"]
    ready(plan)
    capsys.readouterr()
    assert Y.main(["--status"]) == 0 and "next: train Bp_42" in capsys.readouterr().out and not plan.started


def test_it_waits_while_code_is_not_committed_or_the_gpu_is_in_use(tmp_path, monkeypatch, capsys):
    git(tmp_path, "init", "-q")
    write(tmp_path, "scripts/run_eval.py", "x")
    write(tmp_path, "notes.md", "x")  # other files do not matter
    used, slept = iter([9000, 8000, 100]), []

    def sleep(seconds):
        slept.append(seconds)
        if len(slept) == 2:
            commit(tmp_path, "scripts/run_eval.py")

    monkeypatch.setattr(Y, "ROOT", tmp_path)
    monkeypatch.setattr(X, "ROOT", tmp_path)
    monkeypatch.setattr(X, "Vram", lambda: SimpleNamespace(start_mib=next(used)))
    monkeypatch.setattr(Y.time, "sleep", sleep)
    Y.wait()
    lines = [x.split(" ", 2)[2] for x in capsys.readouterr().out.splitlines()]
    assert lines == ["WAIT: not committed (scripts/run_eval.py)", "WAIT: the GPU is in use (9000 MiB)"] and len(slept) == 4


# --- a real process ---------------------------------------------------------------------------------------------------


def test_a_step_gets_the_clean_environment_and_keeps_the_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(Y, "ROOT", tmp_path)
    monkeypatch.setattr(X, "CLEAN", os.environ | {"MARK": "clean"})
    monkeypatch.setenv("MARK", "changed for training")
    with (tmp_path / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        body = f"import os, sys; print(os.environ['MARK']); print('x' * 3, file=sys.stderr); os.fstat({lock.fileno()}); sys.exit(7)"
        for _ in range(2):  # the second start returns only its own lines
            assert Y.launch([sys.executable, "-u", "-c", body], tmp_path / "logs/a.log", lock) == (7, ["clean", "xxx"])
    assert (tmp_path / "logs/a.log").read_text().count("--- ") == 2


def test_a_running_step_outlives_the_runner_and_no_second_runner_starts(tmp_path):
    body = "import time; print('begun', flush=True); time.sleep(3); print('step done', flush=True)"
    runner = f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(ROOT / "scripts")!r})
import fcntl, m7_all as Y
Y.ROOT = Path({str(tmp_path)!r})
with open(Y.ROOT / "lock", "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    Y.launch([sys.executable, "-c", {body!r}], Y.ROOT / "step.log", lock)
"""
    process, log = subprocess.Popen([sys.executable, "-c", runner]), tmp_path / "step.log"
    until = time.time() + 60
    while not (log.exists() and "begun" in log.read_text()):
        assert time.time() < until and process.poll() is None
        time.sleep(0.05)
    process.kill()
    process.wait()
    with (tmp_path / "lock").open("w") as lock:
        with pytest.raises(BlockingIOError):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock, fcntl.LOCK_EX)  # free as soon as the step has ended
    assert log.read_text().splitlines()[-1] == "step done"


def test_only_one_runner_at_a_time(plan, capsys):
    X.OUT.mkdir(parents=True)
    with (X.OUT / "m7_all.lock").open("w") as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        assert Y.main(RUN) == 1 and "still running" in capsys.readouterr().out and not plan.started
        assert Y.main(["--status"]) == 0 and "running: GPU checks" in capsys.readouterr().out
    assert Y.main(["--status"]) == 0 and "next: GPU checks" in capsys.readouterr().out


def test_the_script_of_the_gpu_checks_runs_every_leg_and_stops_at_the_first_failure(tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / ".venv/bin").mkdir(parents=True)
    shutil.copy(ROOT / "scripts/m7_smoke.sh", tmp_path / "scripts")
    python = tmp_path / ".venv/bin/python"
    python.write_text('#!/bin/sh\necho "$@" >> calls\ncase "$*" in *"$FAIL"*) echo "ABORT: made up"; exit 1;; esac\n')
    python.chmod(0o755)

    def run(fail: str) -> tuple[int, list[str], str]:
        (tmp_path / "calls").unlink(missing_ok=True)
        done = subprocess.run(["bash", "scripts/m7_smoke.sh", "D1"], cwd=tmp_path, env=os.environ | {"FAIL": fail}, capture_output=True, text=True)
        return done.returncode, (tmp_path / "calls").read_text().splitlines(), done.stdout.splitlines()[-1]

    python.write_text(python.read_text().replace("exit 1", 'exit "${CODE:-1}"'))
    want = [f"-u scripts/m7_grpo.py smoke {leg} --go D1" for leg in ("beta0", *X.LEGS)]
    assert run("none")[:2] == (0, [*want, "scripts/m7_grpo.py verdict"])
    assert run("repeat") == (1, want[:3], "ABORT: made up")  # the runner sees the refusal of a leg as its last line
    os.environ["CODE"] = "3"
    try:
        assert run("repeat")[0] == 3  # stop and ask gets through to the runner
    finally:
        del os.environ["CODE"]


# --- the whole milestone in small -------------------------------------------------------------------------------------


@pytest.fixture
def small(tmp_path):
    """The real steps on the tiny world, two seeds and 4 steps per run. Each process becomes a call in this one."""
    with tiny_world.world(tmp_path, shallow=0.5) as root, pytest.MonkeyPatch.context() as m:
        write(root, A.RULE, "rule")
        commit(root, A.RULE)

        def in_this_process(command: list[str], log: Path, lock) -> tuple[int, list[str]]:
            assert command[:2] == [sys.executable, "-u"]
            main = {"m7_grpo.py": X.main, "m7_moved.py": lambda argv: V.main(), "m7_accept.py": A.main}[Path(command[2]).name]
            shown = io.StringIO()
            with contextlib.redirect_stdout(shown):
                try:
                    code = main(command[3:])
                except SystemExit as e:
                    print(e)
                    code = 1
                except MemoryError as e:
                    print(f"MemoryError: {e}")
                    code = 1
            return code, shown.getvalue().splitlines()

        def evaluate(command: list[str], log: Path) -> bool:
            if Path(command[2]).name == "m7_accept.py":
                name = command[command.index("--answer") + 1]
                adapter = X.model_a((None, None, P.load_manifest(root))) if name == "model_a" else X.OUT / f"runs/{name}/adapter"
                tiny.evaluate(adapter, X.OUT / f"accept/{name}", "dev-accept", 5)
            else:
                a = dict(zip(command[3::2], command[4::2], strict=True))
                tiny.evaluate(Path(a["--adapter"]), Path(a["--out"]), a["--tasks"], int(a["--samples"]))
            return True

        for module, name, value in ((Y, "ROOT", root), (A, "ROOT", root), (A, "accept_items", lambda: tiny.items(30)), (Y, "launch", in_this_process), (Y, "in_the_way", lambda: None),
                                    (X, "evaluate", evaluate), (X, "ALL_SEEDS", (42, 1337))):
            m.setattr(module, name, value)
        m.setitem(G.COMMON, "steps", 4)
        m.setitem(G.ARMS["C1"], "steps", 6)
        m.setitem(G.SETTINGS, "save_steps", 2)
        timing = {"mean_step_seconds": 18.0, "c1_step_seconds": [108.0], "hours_500_steps": 2.5, "steps": 40}
        write(X.smoke_folder(P.load_manifest(root)), "result.json", json.dumps({"passed": True, "timing": timing}))
        yield root


def test_the_whole_milestone_in_small_with_a_crash_on_the_way(small, capsys, monkeypatch):
    assert Y.main(RUN) == 0 and "2 seeds. Commit" in capsys.readouterr().out
    commit(small, X.SEEDS)
    assert Y.main(["--smoke", "D1", "--train", "D1"]) == 1  # the wrong decision: refused by the step itself
    assert "REFUSED train Bp_42" in capsys.readouterr().out and not (X.OUT / "runs").exists()
    monkeypatch.setattr(P, "changed", lambda root: [])  # this scratch repository leaves some files uncommitted

    one, calls = tiny.Engine.one, []

    def crash(*a):
        calls.append(1)
        if len(calls) == (4 + 2) * 48 + 5:  # in step 3 of the second run, after its first checkpoint
            raise MemoryError("made up")
        return one(*a)

    monkeypatch.setattr(tiny.Engine, "one", staticmethod(crash))
    assert Y.main(RUN) == 0
    out = capsys.readouterr().out
    assert out.count("CRASHED") == 1 and "CRASHED train C_42, exit code 1: MemoryError: made up" in out
    records = G.read_jsonl(X.OUT / "runs/C_42/runs.jsonl")
    assert [(r["from_step"], r["step"], r["loaded_exactly"]) for r in records] == [(2, 4, True)]
    assert "B': moved\nC: moved\nR: moved\n" in out and "STOP as planned after seed 42" in out
    assert not list((X.OUT / "runs").glob("*_1337"))

    assert Y.main(RUN) == 0
    out = capsys.readouterr().out
    want = [f"{a}_{s}" for s in (42, 1337) for a in ("Bp", "C", "R", "Bpp")] + ["C1_42", "C2_42"]
    assert sorted(p.name for p in (X.OUT / "runs").iterdir()) == sorted(want) and all(G.finished(X.OUT / f"runs/{n}") for n in want)
    assert re.findall(r"START train (\w+)", out) == want[3:] and "GO to M10" in out and "M7 is finished" in out
    codes = {json.loads(p.read_text())["settings_hash"] for p in (X.OUT / "runs").glob("*_1337/config.json")}
    assert len(codes) == 1  # B', C, R and B'' of one seed trained with the same settings
    assert json.loads((X.OUT / "accept.json").read_text())["valid_format"] == dict.fromkeys(want, 1.0)
    assert Y.main(["--status"]) == 0 and "nothing, M7 is finished" in capsys.readouterr().out


def test_a_gap_in_one_step_stops_the_runner_and_starting_it_again_does_not_get_past_it(small, capsys, monkeypatch):
    """The case of the recheck: the engine is off by 0.06 in a single step of C with seed 42. The real steps, the real trainer."""
    Y.main(RUN)
    commit(small, X.SEEDS)
    monkeypatch.setattr(P, "changed", lambda root: [])  # this scratch repository leaves some files uncommitted
    scored, calls = tiny.Engine.scored, []

    def one_bad_step(self, output, params):
        calls.append(1)
        tiny.Engine.offset = 0.06 if (4 + 2) * 48 < len(calls) <= (4 + 3) * 48 else 0.0  # step 3 of the second run, after its first checkpoint
        return scored(self, output, params)

    monkeypatch.setattr(tiny.Engine, "offset", 0.0)
    monkeypatch.setattr(tiny.Engine, "scored", one_bad_step)
    capsys.readouterr()
    assert Y.main(RUN) == 3 and "CRASHED" not in (shown := capsys.readouterr().out)
    words, folder = wanted(shown), X.OUT / "runs/C_42"
    assert words == ["go on with M7 after the log-probability stop in C_42 at step 3"]
    files = {f: f.read_bytes() for f in folder.rglob("*") if f.is_file()}
    assert Y.main(RUN) == 3 and X.main(["train", "--arm", "C", "--seed", "42", "--go", "D2", "--resume"]) == 3
    assert files == {f: f.read_bytes() for f in folder.rglob("*") if f.is_file()} and not (X.OUT / "runs/R_42").exists()  # nothing has moved
    capsys.readouterr()
    assert Y.main(["--status"]) == 0 and wanted(capsys.readouterr().out) == words
    stops, body = X.OUT / "stops.jsonl", (X.OUT / "stops.jsonl").read_text()
    for changed in ("", body.replace('"step": 3', '"step": 2', 1), body.replace("runs/C_42", "runs/R_42", 1)):  # the cases of the second recheck
        stops.write_text(changed)
        assert Y.main(RUN) == 3 and words[0] in wanted(capsys.readouterr().out) and not (X.OUT / "runs/R_42").exists()
    stops.write_text(body)
    write(small, "DECISIONS.md", (small / "DECISIONS.md").read_text() + approval("D7", words[0]) + "\n")
    commit(small, "DECISIONS.md")
    assert Y.main(RUN) == 0
    shown = capsys.readouterr().out
    assert "C: moved\n" in shown and "STOP in C_42, step 3: the log-probabilities" in shown and "approved in D7" in shown
    assert [(r["from_step"], r["step"]) for r in G.read_jsonl(folder / "runs.jsonl")] == [(2, 4)]
