"""M7, scripts/m7_grpo.py: refusals, GPU checks, seeds, order of the runs. In small, on the CPU (tests/tiny_world.py)."""
# ruff: noqa: E501

import json
import time
from types import SimpleNamespace

import pytest
import tiny_grpo as tiny
import tiny_plan as plan
import tiny_world

G, P, V, X = tiny_world.G, tiny_world.P, tiny_world.V, tiny_world.X
LEGS, commit, FREE_GPU = tiny_world.LEGS, tiny_world.commit, X.free_gpu


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    with tiny_world.world(tmp_path_factory.mktemp("world")) as root:
        yield root


def call(*argv) -> int:
    return X.main([str(a) for a in argv])


RESUME = ("straight", "repeat", "resumed")
SAVED = "trained on the saved answers in every step"
LIVE = "the engine's own answers after the resume: log-probabilities at most 0.05 from the trainer's in every step"


def test_the_resume_test_replays_the_saved_answers_if_the_engine_does_not_repeat_itself(tmp_path, monkeypatch):
    """D106: with equal weights, prompts and seeds the engine gives other answers, so two equal runs drift apart."""
    monkeypatch.setattr(tiny.Engine, "restless", True)
    with tiny_world.world(tmp_path) as root:
        assert call("smoke", "repeat", "--go", "D1") == call("smoke", "resumed", "--go", "D1") == 1  # 'straight' comes first
        for leg in RESUME:
            assert call("smoke", leg, "--go", "D1") == 0
        folder = X.smoke_folder(P.load_manifest(root))
        found = G.resume_report(X.model_a(X.load()), *(folder / n for n in RESUME), 2, 4)
        assert found["passed"] and found["weights_gap"] == found["weights_gap_of_equal_runs"] == 0
        rows = {n: G.read_jsonl(folder / n / "metrics.jsonl") for n in RESUME}
        assert [["replayed" in r for r in rows[n]] for n in RESUME] == [[False] * 4, [True] * 2, [False, False, True, True]]
        for r in (*rows["repeat"], *rows["resumed"][2:]):
            assert 0 <= r["replayed"]["engine_gap"] < 1e-4 and r["replayed"]["own_answers_equal"] < 1  # its own answers are others, and it still has the trainer's weights
        after = json.loads((folder / "resumed/engine.json").read_text())
        assert after["tokens"] > 48 and after["followed"] > 0.9  # against Model A, on the engine's own answers


def test_an_engine_that_is_off_after_the_resume_is_seen_although_the_answers_are_replayed(tmp_path, capsys, monkeypatch):
    with tiny_world.world(tmp_path) as root:
        for leg in RESUME[:2]:
            assert call("smoke", leg, "--go", "D1") == 0
        folder = X.smoke_folder(P.load_manifest(root))
        monkeypatch.setattr(tiny.Engine, "offset", 0.04)
        assert call("smoke", "resumed", "--go", "D1") == 0
        assert json.loads((folder / "resumed/engine.json").read_text())["gap_now"] == pytest.approx(0.04, abs=0.001)  # of its own answers, not of the saved ones
        (folder / "resumed/done").unlink()
        monkeypatch.setattr(tiny.Engine, "offset", 0.06)
        capsys.readouterr()
        assert call("smoke", "resumed", "--go", "D1") == 3
        assert plan.wanted(capsys.readouterr().out) == ["go on with M7 after the log-probability stop in GPU check resumed at step 3"]
        assert G.read_jsonl(folder / "resumed/metrics.jsonl")[-1]["library"][G.LOGP_GAP] < 0.05  # against the saved answers alone nothing would show
        (X.OUT / "stops.jsonl").unlink()
        assert X.stop_and_ask(P.load_manifest(root))  # the log says it too


def test_only_the_resume_test_can_replay_answers(tmp_path, monkeypatch):
    with tiny_world.world(tmp_path) as root:
        assert call("smoke", "straight", "--go", "D1") == 0
        folder, data = X.smoke_folder(P.load_manifest(root)), X.load()
        saved = folder / "straight/replay.jsonl"
        assert saved.exists()
        copied = X.OUT / "runs/straight/replay.jsonl"
        copied.parent.mkdir(parents=True)
        copied.write_bytes(saved.read_bytes())
        monkeypatch.setattr(G, "load_model", lambda *a: pytest.fail("the model was loaded"))
        for seed, out, file in ((42, X.OUT / "runs/C_42", saved), (X.SMOKE_SEED, X.OUT / "runs/C_42", saved), (X.SMOKE_SEED, X.OUT / "runs/repeat", copied), (42, folder / "repeat", saved),
                                (X.SMOKE_SEED, folder / "timing", saved), (X.SMOKE_SEED, folder / "engine", saved), (X.SMOKE_SEED, folder / "repeat", copied),
                                (X.SMOKE_SEED, folder / "../../runs/repeat", copied)):
            with pytest.raises(SystemExit, match="only the resume test"):
                X.run("C", seed, 4, out, data, replay=file)
            cfg, order = X.config("C", seed, 4, data)
            with pytest.raises(SystemExit, match="only the resume test"):  # the trainer refuses it too
                X.build(cfg, order, data, None, tiny.tokenizer(), out, replay=file)
        with pytest.raises(SystemExit):  # there is no option for it
            X.main(["train", "--arm", "C", "--seed", "42", "--go", "D2", "--replay", str(saved)])
        (folder / "link").mkdir()
        (X.OUT / "smoke/h").mkdir()
        (X.OUT / "smoke/h/repeat").symlink_to(X.OUT / "runs")
        with pytest.raises(SystemExit, match="only the resume test"):
            X.run("C", X.SMOKE_SEED, 4, X.OUT / "smoke/h/repeat", data, replay=saved)


def test_a_run_with_replayed_answers_in_its_log_stops_m7(tmp_path):
    with tiny_world.world(tmp_path) as root:
        manifest = P.load_manifest(root)
        row = {"step": 7, "kl": None, "reference_passes": 0, "library": {G.LOGP_GAP: 0.01}, "replayed": {"engine_gap": 0.01}}
        tiny_world.write(X.OUT, "smoke/0123456789ab/repeat/metrics.jsonl", json.dumps(row) + "\n")
        assert X.stop_and_ask(manifest) is None
        for path in ("runs/C_42", "smoke/0123456789ab/timing"):
            tiny_world.write(X.OUT, f"{path}/metrics.jsonl", json.dumps(row) + "\n")
            assert "replayed answers" in X.stop_and_ask(manifest) and path.rsplit("/", 1)[-1] in X.stop_and_ask(manifest)
            (X.OUT / path / "metrics.jsonl").unlink()


def test_a_replay_needs_the_same_prompts_and_every_answer(tmp_path, monkeypatch):
    # legs that break off within one second are all kept, each under its own name
    monkeypatch.setattr(X, "time", SimpleNamespace(**vars(time) | {"time": lambda: 1767030000.5}))
    with tiny_world.world(tmp_path) as root:
        assert call("smoke", "straight", "--go", "D1") == 0
        file = X.smoke_folder(P.load_manifest(root)) / "straight/replay.jsonl"
        rows, body = G.read_jsonl(file), file.read_text()
        for changed in (rows[:5] + rows[6:], [r | {"prompt": [*r["prompt"], 9]} if n == 5 else r for n, r in enumerate(rows)]):
            file.write_text("".join(json.dumps(r) + "\n" for r in changed))
            with pytest.raises(RuntimeError, match="saved answers"):
                call("smoke", "repeat", "--go", "D1")
        file.write_text(body)
        assert call("smoke", "repeat", "--go", "D1") == 0
        assert sorted(p.name for p in file.parent.parent.glob("repeat.broken-*")) == [f"repeat.broken-{1767030000 + n}" for n in (0, 1)]


def test_0_a_busy_gpu_is_refused(monkeypatch):
    used = iter([9000, 9000, 1200])
    monkeypatch.setattr(X, "Vram", lambda: SimpleNamespace(start_mib=next(used)))
    monkeypatch.setattr(X.time, "sleep", lambda seconds: None)
    with pytest.raises(SystemExit, match="9000 MiB of GPU memory is in use already"):
        FREE_GPU(wait=0)
    assert FREE_GPU(wait=1).start_mib == 1200  # a process that has just ended gives its memory back


def drift(noise: float, gap: float):
    """Distances between adapters as if two equal runs were `noise` apart and the resumed run `gap`, both as shares of the distance trained."""
    def distance(a, b) -> float:
        names = {next((n for n in ("repeat", "resumed") if n in p.parts), "") for p in (a, b)}
        return noise if "repeat" in names else gap if "resumed" in names else 1.0

    return distance


WEIGHTS, APART = "weights at the end", "two equal runs do not drift too far apart"
CLOSER = "clearly closer to the uninterrupted run than the weights of the checkpoint"


def test_the_limits_of_the_resume_test(tmp_path, monkeypatch):
    with tiny_world.world(tmp_path) as root:
        for leg in ("straight", "repeat", "resumed"):
            assert call("smoke", leg, "--go", "D1") == 0
        folder = X.smoke_folder(P.load_manifest(root))
        for noise, gap, wrong in ((0.0, 0.1, set()), (0.0, 0.101, {WEIGHTS}), (0.01, 0.04, set()), (0.02, 0.09, set()), (0.02, 0.11, {WEIGHTS}), (0.034, 0.101, set()),
                                  (0.06, 0.07, set()), (0.06, 0.17, set()), (0.06, 0.19, {WEIGHTS}), (0.3, 0.49, set()), (0.3, 0.55, {WEIGHTS, CLOSER}),
                                  (0.34, 1.0, {WEIGHTS, CLOSER}), (0.5, 0.5, set()), (0.51, 0.1, {APART}), (0.9, 1.0, {WEIGHTS, CLOSER, APART})):
            monkeypatch.setattr(G, "adapter_distance", drift(noise, gap))
            found = G.resume_report(tmp_path / "start", *(folder / n for n in ("straight", "repeat", "resumed")), 2, 4)
            assert found["passed"] is (not wrong), (noise, gap)
            assert {k for k, v in found["checks"].items() if not v} == wrong and bool(found.get("ask")) is (noise > 0.5)


def test_an_engine_that_keeps_the_old_weights_or_is_far_off_does_not_pass(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(X, "MIN_FORMAT", 0.5)
    with tiny_world.world(tmp_path) as root:
        monkeypatch.setattr(tiny.Engine, "stale", True)
        for leg in ("beta0", *LEGS):
            assert call("smoke", leg, "--go", "D1") == 0
        assert call("verdict") == 1
        failed = [x for x in capsys.readouterr().out.splitlines() if x.startswith("FAIL")]
        # the resume test cannot see it: it trains on saved answers, and a few steps change the log-probabilities by less than the limit
        assert [x.split(":")[0] for x in failed] == ["FAIL  the engine follows the training"]
        monkeypatch.setattr(tiny.Engine, "stale", False)
        monkeypatch.setattr(tiny.Engine, "offset", 0.06)
        base = X.smoke_folder(P.load_manifest(root)) / "base"
        (base / "done").unlink()
        assert call("smoke", "base", "--go", "D1") == 3 and not (base / "done").exists()
        shown = capsys.readouterr().out
        assert "STOP AND ASK: " in shown and "step 1: the log-probabilities of the engine and of the trainer are 0.06" in shown


def decide(root, *rows: str) -> None:
    with (root / "DECISIONS.md").open("a") as f:
        f.writelines(r + "\n" for r in rows)
    commit(root, "DECISIONS.md")


def test_a_stop_blocks_the_gpu_checks_and_the_runs_until_a_row_names_the_run_and_the_step(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(X, "MIN_FORMAT", 0.5)
    with tiny_world.world(tmp_path) as root:
        def blocked(*commands) -> list[str]:
            """Every one of these commands stops and asks, although nothing is wrong with the engine any more."""
            for argv in commands:
                code, shown = call(*argv), capsys.readouterr().out
                assert code == 3 and shown.startswith("STOP AND ASK: "), (argv, code, shown)
            return plan.wanted(shown)

        def fails(*argv) -> list[str]:
            monkeypatch.setattr(tiny.Engine, "offset", 0.06)
            assert call(*argv) == 3
            monkeypatch.setattr(tiny.Engine, "offset", 0.0)
            return plan.wanted(capsys.readouterr().out)

        # a leg of the GPU checks
        first, others = ("smoke", "straight", "--go", "D1"), [("smoke", "base", "--go", "D1"), ("verdict",), ("seeds",)]
        fails(*first)
        words = blocked(first, *others)
        assert len(words) == 1 and "log-probability" in words[0] and "straight" in words[0] and "step 1" in words[0]
        decide(root, plan.approval("D11", words[0].replace("step 1", "step 2")), plan.approval("D12", words[0].replace("straight", "repeat")),
               f"| D13 | not APPROVED: {words[0]} | Owner |")
        assert blocked(first, *others) == words  # still for the same reason
        decide(root, plan.approval("D14", words[0]))
        for leg in ("beta0", *LEGS):
            assert call("smoke", leg, "--go", "D1") == 0
        assert call("verdict") == 0
        shown, result = capsys.readouterr().out, json.loads((X.smoke_folder(P.load_manifest(root)) / "result.json").read_text())
        assert "GPU CHECKS PASSED" in shown and "straight" in shown.split("GPU CHECKS")[1] and "D14" in shown  # the result names the stop
        assert [(s["step"], s["decision"]) for s in result["allowed_by_the_owner"]["stops"]] == [(1, "D14")]

        # a run
        assert call("seeds") == 0
        commit(root, X.SEEDS)
        train = ("train", "--arm", "Bp", "--seed", 42, "--go", "D2")
        fails(*train)
        everything = [(*train, "--resume"), train, first, ("verdict",), ("seeds",), ("devselect", "--model-a", "--go", "D2")]
        words = blocked(*everything)
        assert len(words) == 1 and "Bp_42" in words[0] and "step 1" in words[0]
        assert V.main() == 3 and "STOP AND ASK: " in capsys.readouterr().out
        decide(root, plan.approval("D15", words[0]))
        again = fails(*train, "--resume")  # the same stop at the same step: the old row is used up
        assert len(again) == 1 and again != words and again == blocked(*everything)
        decide(root, plan.approval("D16", again[0]))
        assert call(*train, "--resume") == 0
        assert [r["step"] for r in G.read_jsonl(X.OUT / "runs/Bp_42/metrics.jsonl")] == [1, 2]
        kept = G.read_jsonl(X.OUT / "stops.jsonl")
        assert [s["step"] for s in kept] == [1, 1, 1] and all(s["metrics"]["library"][G.LOGP_GAP] > 0.05 for s in kept)  # the rows with the gap
        capsys.readouterr()
        decide(root, "| D17 | D15 is withdrawn | Owner |")
        assert blocked(("devselect", "--arm", "Bp", "--seed", 42, "--go", "D2")) == words


def test_stop_m7_blocks_every_command_and_a_kept_folder_of_a_stopped_check_is_read(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(X, "MIN_FORMAT", 0.5)
    with tiny_world.world(tmp_path) as root:
        base = ("smoke", "base", "--go", "D1")
        monkeypatch.setattr(tiny.Engine, "offset", 0.06)
        assert call(*base) == 3
        monkeypatch.setattr(tiny.Engine, "offset", 0.0)
        words = plan.wanted(capsys.readouterr().out)
        decide(root, plan.approval("D11", words[0]))
        assert call(*base) == 0 and len(list(X.OUT.glob("smoke/*/base.broken-*"))) == 1
        decide(root, "| D12 | D11 was a mistake | Owner |")
        (X.OUT / "stops.jsonl").unlink()
        capsys.readouterr()
        assert call("verdict") == 3 and plan.wanted(capsys.readouterr().out) == words  # from the kept folder alone
        decide(root, plan.approval("D13", words[0]), "| D14 | STOP M7 | Owner |")
        for argv in (base, ("smoke", "beta0", "--go", "D1"), ("verdict",), ("seeds",), ("train", "--arm", "Bp", "--seed", 42, "--go", "D2"), ("devselect", "--model-a", "--go", "D2")):
            assert call(*argv) == 3 and "RESUME M7" in capsys.readouterr().out, argv
        assert V.main() == 3 and "RESUME M7" in capsys.readouterr().out
        decide(root, "| D15 | RESUME M7 | Owner |")
        assert call(*base) == 0


def test_a_kl_error_is_a_stop_and_not_a_crash(tmp_path, capsys, monkeypatch):
    with tiny_world.world(tmp_path) as root:
        def stops(*argv) -> str:
            assert call(*argv) == 3
            shown = capsys.readouterr().out
            assert "STOP AND ASK: " in shown and "KL" in plan.wanted(shown)[0]
            return plan.wanted(shown)[0]

        base, beta0 = ("smoke", "base", "--go", "D1"), ("smoke", "beta0", "--go", "D1")
        with monkeypatch.context() as m:
            m.setattr(G, "scores_reference", lambda trainer, model: True)
            words = stops(*base)
        assert "base" in words and "step 1" in words and stops(*base) == words == stops(*beta0)  # it blocks the rest as well
        decide(root, plan.approval("D11", words))
        with monkeypatch.context() as m:
            m.setattr(G, "beta_problems", lambda trainer: ["there is a reference model"])
            words = stops(*beta0)
        assert "beta0" in words and stops(*base) == words
        decide(root, plan.approval("D12", words))
        assert call(*base) == 0


def test_a_run_goes_on_under_changed_conditions_only_with_the_owners_row(tmp_path, capsys, monkeypatch):
    with tiny_world.world(tmp_path) as root, pytest.MonkeyPatch.context() as m:  # undone before the world undoes its own changes
        m.setitem(G.COMMON, "steps", 4)
        m.setitem(G.SETTINGS, "save_steps", 2)
        tiny_world.write(root, X.SEEDS, json.dumps({"seeds": list(X.ALL_SEEDS[:5])}))
        commit(root, X.SEEDS)
        plan.pass_gpu_checks(root)
        train, one, calls = ("train", "--arm", "Bp", "--seed", 42, "--go", "D2"), tiny.Engine.one, []

        def crash(*a):
            calls.append(1)
            if len(calls) == 2 * 48 + 5:  # in step 3, after the checkpoint of step 2
                raise MemoryError("made up")
            return one(*a)

        monkeypatch.setattr(tiny.Engine, "one", staticmethod(crash))
        with pytest.raises(MemoryError):
            call(*train)
        before, versions = json.loads((X.OUT / "runs/Bp_42/config.json").read_text()), G.versions()
        monkeypatch.setattr(G, "versions", lambda: versions | {"vllm": "0.0.0"})
        capsys.readouterr()
        assert call(*train, "--resume") == 3
        words = plan.wanted(capsys.readouterr().out)
        assert len(words) == 1 and "because <reason>" in words[0]
        decide(root, plan.approval("D11", words[0].replace("<reason>", "the old engine fails with an error of the driver")))
        assert call(*train, "--resume") == 1 and "GPU checks" in capsys.readouterr().out  # they are needed again
        plan.pass_gpu_checks(root)
        assert call(*train, "--resume") == 0
        now = json.loads((X.OUT / "runs/Bp_42/config.json").read_text())
        assert now["versions"]["vllm"] == "0.0.0" and [(e["versions"], e["until_step"]) for e in now["earlier"]] == [(before["versions"], 2)]
        assert [(r["from_step"], r["step"]) for r in G.read_jsonl(X.OUT / "runs/Bp_42/runs.jsonl")] == [(2, 4)]
        assert [r["step"] for r in G.read_jsonl(X.OUT / "runs/Bp_42/metrics.jsonl")] == [1, 2, 3, 4]
        capsys.readouterr()
        decide(root, "| D12 | D11 is withdrawn | Owner |")  # the finished run is still partly from the old conditions
        assert call("devselect", "--arm", "Bp", "--seed", 42, "--go", "D2") == 3 and plan.wanted(capsys.readouterr().out) == words


def test_a_half_finished_run_is_never_continued_with_other_prompts(tmp_path, monkeypatch):
    cfg = G.run_config("C", 42, 6, ["a", "b"], {"prompts": "x"}) | {"code": "old", "overrides": {}}
    G.open_run(tmp_path / "C_42", cfg, False)
    with pytest.raises(SystemExit, match="no run with this configuration"):
        G.open_run(tmp_path / "C_42", cfg | {"code": "new"}, True)  # without the owner's row not even with other code
    for other in (G.run_config("C", 42, 6, ["b", "a"], {"prompts": "x"}), G.run_config("C", 42, 6, ["a", "b"], {"prompts": "y"})):
        with pytest.raises(G.StopAndAsk, match="cannot be continued"):
            G.open_run(tmp_path / "C_42", other | {"code": "new", "overrides": {}}, True, changed=True)
    assert json.loads((tmp_path / "C_42/config.json").read_text())["code"] == "old"
    G.open_run(tmp_path / "C_42", cfg | {"code": "new"}, True, changed=True)
    assert json.loads((tmp_path / "C_42/config.json").read_text())["earlier"] == []  # no checkpoint: it starts again from step 0
    for step, code in ((25, "newer"), (50, "newest")):
        for name in G.CHECKPOINT_FILES:
            tiny_world.write(tmp_path, f"C_42/checkpoints/checkpoint-{step}/{name}", "")
        G.open_run(tmp_path / "C_42", cfg | {"code": code}, True, changed=True)
    now = json.loads((tmp_path / "C_42/config.json").read_text())
    assert now["code"] == "newest" and [(e["code"], e["until_step"]) for e in now["earlier"]] == [("new", 25), ("newer", 50)]


# The tests below run in this order and share one world: each step needs what the one before it left behind.


def test_1_nothing_starts_without_a_decision_committed_code_or_with_foreign_switches(world, capsys, monkeypatch):
    leg, one = ["smoke", "straight", "--go"], ["train", "--arm", "C", "--seed", 42, "--go"]
    for argv in (leg[:-1], [*leg, "D2"], one[:-1], [*one, "D1"]):  # D1 is for the GPU checks, D2 for the runs
        assert call(*argv) == 1 and "committed owner decision" in capsys.readouterr().out
    log = (world / "DECISIONS.md").read_text()
    (world / "DECISIONS.md").write_text(log + "| D9 | D1 and D2 are withdrawn | Owner |\n")
    commit(world, "DECISIONS.md")
    for argv in ([*leg, "D1"], [*one, "D2"], ["devselect", "--model-a", "--go", "D2"]):
        assert call(*argv) == 3 and "STOP AND ASK: " in (shown := capsys.readouterr().out) and "D9" in shown and plan.wanted(shown)
    (world / "DECISIONS.md").write_text(log)
    commit(world, "DECISIONS.md")
    committed = (world / "scripts/run_eval.py").read_text()
    for name in ("m7_pool.py", "open_pools.py", "m4_counts.py", "run_eval.py"):
        (world / "scripts" / name).write_text("not committed")
        for argv in ([*leg, "D1"], [*one, "D2"], ["devselect", "--model-a", "--go", "D2"], ["verdict"], ["seeds"]):
            assert call(*argv) == 1 and f"the code is not committed: scripts/{name}" in capsys.readouterr().out
        (world / "scripts" / name).unlink()
    (world / "scripts/run_eval.py").write_text(committed)
    with monkeypatch.context() as m:
        m.setattr(X, "FOREIGN", ["UNSLOTH_FAST"])
        assert call("smoke", "straight", "--go", "D1") == 1 and "UNSLOTH_FAST" in capsys.readouterr().out
    assert G.foreign_switches({"VLLM_X": "1", "HOME": "/", **G.SETTINGS["env"]}) == ["VLLM_X"]
    assert call("train", "--arm", "C", "--seed", 42, "--go", "D2") == 1 and "GPU checks" in capsys.readouterr().out
    assert call("verdict") == 1 and "not done" in capsys.readouterr().out
    assert call("smoke", "resumed", "--go", "D1") == 1 and "'straight' comes first" in capsys.readouterr().out
    assert not (world / "outputs/m7/runs").exists()


def legs_row(folder, leg: str, step: int) -> dict:
    return next(r for r in G.read_jsonl(folder / leg / "metrics.jsonl") if r["step"] == step)


def test_2_the_gpu_checks_pass_and_can_fail(world, capsys, monkeypatch):
    folder = X.smoke_folder(P.load_manifest(world))
    (folder / "straight").mkdir(parents=True)
    (folder / "straight/config.json").write_text("a leg that broke off")
    for leg in ("beta0", *LEGS):
        assert call("smoke", leg, "--go", "D1") == 0
    assert call("smoke", "beta0", "--go", "D1") == 0 and "SKIP" in capsys.readouterr().out
    assert len(list(folder.glob("straight.broken-*"))) == 1
    # the engine of this test breaks the format in 10% of its answers, more than the check allows
    monkeypatch.setattr(X, "MIN_FORMAT", 0.99)
    assert call("verdict") == 1
    out = capsys.readouterr().out
    assert [x for x in out.splitlines() if x.startswith("FAIL")] == ["FAIL  the engine uses Model A: valid format in step 1 at least 99%"]
    assert "no run may start" in out and "loss, logged and by hand, steps 1 to 4: " in out and "engine after 3 training steps" in out
    assert call("train", "--arm", "C", "--seed", 42, "--go", "D2") == 1 and call("seeds") == 1
    monkeypatch.setattr(X, "MIN_FORMAT", 0.5)
    good = X.judge(folder, X.model_a(X.load()))
    assert good["passed"] and good["resume"]["weights_gap"] == 0 and good["timing"]["steps"] == 2
    assert good["resume"]["equal_answers"]["resumed"] == {3: 1, 4: 1}

    def failed(path: str, change) -> set[str]:
        """What fails if this file of the legs were different."""
        body = (folder / path).read_bytes()
        (folder / path).write_bytes(change(body))
        assert (folder / path).read_bytes() != body
        result = X.judge(folder, X.model_a(X.load()))
        (folder / path).write_bytes(body)
        return {k.split(":")[0] for d in (result["checks"], result["resume"]["checks"]) for k, v in d.items() if not v}

    def text(old: str, new: str, count: int = 1):
        return lambda body: body.replace(old.encode(), new.encode(), count)

    def rows(step: int, change: dict, first: int = 48):
        def edit(body: bytes) -> bytes:
            found = [json.loads(x) for x in body.splitlines()]
            found = [r | change if r["step"] == step and r.get("index", 0) < first else r for r in found]
            return "".join(json.dumps(r) + "\n" for r in found).encode()
        return edit

    beta, resume = "beta0/beta0.json", "exact resume"
    follows, hand = "the engine follows the training", f"the loss is the one worked out by hand, within {X.MAX_LOSS_GAP:.0%} of its size in every step"
    swapped = {"now": good["engine"]["start"], "start": good["engine"]["now"]}  # an engine that kept the old weights
    assert failed("engine/engine.json", lambda b: json.dumps(json.loads(b) | swapped).encode()) == {follows}
    assert failed("engine/engine.json", lambda b: json.dumps(json.loads(b) | {"start": good["engine"]["now"]}).encode()) == {follows}  # no better is not enough
    assert failed("engine/engine.json", lambda b: json.dumps(json.loads(b) | {"gap_now": 0.051}).encode()) == {follows}
    assert failed("engine/engine.json", lambda b: json.dumps(json.loads(b) | {k: good["engine"][k][1:] for k in swapped}).encode()) == {follows}
    assert failed("timing/metrics.jsonl", rows(6, {"library": {G.LOGP_GAP: 0.051}})) == {
        "the engine's log-probabilities are at most 0.05 from the trainer's, on average in every step"}
    one = legs_row(folder, "timing", 5)
    for share, wrong in ((0.01, set()), (0.03, {hand}), (-0.03, {hand})):
        assert failed("timing/metrics.jsonl", rows(5, {"loss": one["loss_by_hand"] + share * one["loss_size"]})) == wrong
    assert failed(beta, text('"C": []', '"C": ["there is a reference model"]')) == {"beta 0, part 1"}
    assert failed(beta, text('"same_with_beta_0": true', '"same_with_beta_0": false')) == {"beta 0, part 2"}
    assert failed(beta, text('"reference_passes": 1', '"reference_passes": 0')) == {"beta 0, part 2"}
    assert failed("straight/metrics.jsonl", rows(4, {"reference_passes": 1})) == {"beta 0, part 3"}
    assert failed("timing/metrics.jsonl", rows(7, {"kl": 1e-4})) == {"beta 0, part 3"}
    assert failed("timing/runs.jsonl", text('"finite_weights": true', '"finite_weights": false')) == {
        "every leg reached its last step with finite weights"}
    assert failed("resumed/runs.jsonl", text('"loaded_exactly": true', '"loaded_exactly": null')) == {
        resume, "loaded state equals the checkpoint"}
    assert failed("resumed/metrics.jsonl", rows(4, {"prompts": ["p000"] * 8})) == {resume, "same prompts"}
    assert failed("resumed/metrics.jsonl", rows(3, {"lr": 0.1})) == {resume, "same learning rate"}
    assert failed("resumed/metrics.jsonl", rows(3, {"loss": 0.1})) == {resume, "same loss in that step", hand}
    assert failed("resumed/answers.jsonl", rows(3, {"completion": "other"}, first=3)) == {
        resume, "same answers in the first step after the resume", SAVED}
    assert failed("resumed/answers.jsonl", rows(4, {"completion": "other"}, first=1)) == {resume, SAVED}
    assert failed("repeat/answers.jsonl", rows(2, {"completion": "other"}, first=1)) == {resume, SAVED}
    gap = "the engine's log-probabilities are at most 0.05 from the trainer's, on average in every step"
    assert failed("resumed/metrics.jsonl", rows(4, {"replayed": {"engine_gap": 0.051}})) == {resume, LIVE.split(":")[0], gap}
    assert failed("repeat/metrics.jsonl", rows(2, {"replayed": {"engine_gap": 0.051}})) == {gap}
    assert failed("resumed/metrics.jsonl", rows(4, {"replayed": None})) == {resume, LIVE.split(":")[0], SAVED}
    assert failed("timing/metrics.jsonl", rows(4, {"replayed": {"engine_gap": 0.01}})) == {"no other part used saved answers"}
    ends = "resumed/checkpoints/checkpoint-{}"
    half, full = (folder / ends.format(n) / "adapter_model.safetensors" for n in (2, 4))
    assert failed(ends.format(4) + "/adapter_model.safetensors", lambda _: half.read_bytes()) == {
        resume, "weights at the end", "clearly closer to the uninterrupted run than the weights of the checkpoint"}  # as if the steps after the resume had not trained
    assert full.read_bytes() != half.read_bytes()
    state = (folder / ends.format(2) / "rng_state.pth").read_bytes()
    assert failed(ends.format(4) + "/rng_state.pth", lambda _: state) == {resume, "same random state at the end"}

    file = folder / beta
    body = file.read_text()
    for change in (('"same_with_beta_0": true', '"same_with_beta_0": false'), ('"C": []', '"C": ["there is a reference model"]')):
        file.write_text(body.replace(*change, 1))
        assert call("verdict") == 3 and "STOP AND ASK: " in (shown := capsys.readouterr().out) and "KL" in shown  # not a failure like any other
        file.write_text(body)
    with monkeypatch.context() as m:
        m.setattr(G, "adapter_distance", drift(0.51, 0.1))
        assert call("verdict") == 3 and "STOP AND ASK: two equal runs drift 51%" in capsys.readouterr().out
        assert call("train", "--arm", "C", "--seed", 42, "--go", "D2") == 1  # and no run may start
    assert call("verdict") == 0 and "GPU CHECKS PASSED" in capsys.readouterr().out


def test_3_the_number_of_seeds_is_decided_once(world, capsys, monkeypatch):
    result = X.smoke_folder(P.load_manifest(world)) / "result.json"
    body, one = json.loads(result.read_text()), ("train", "--arm", "C", "--seed", 42, "--go", "D2")
    for hours, count in ((5.0, 10), (5.01, 5)):
        body["timing"]["hours_500_steps"] = hours
        result.write_text(json.dumps(body))
        assert call("seeds") == 0
        assert json.loads((world / X.SEEDS).read_text())["seeds"] == list(X.ALL_SEEDS[:count])
        assert call("seeds") == 1 and "decided once" in capsys.readouterr().out
        assert call(*one) == 1 and "decided and committed" in capsys.readouterr().out
        if count == 10:
            (world / X.SEEDS).unlink()
    commit(world, X.SEEDS)
    from m7_control_r import SEEDS

    assert X.ALL_SEEDS == SEEDS == (42, 1337, 80085, 7, 2024, 11, 101, 555, 3407, 9001)


def test_4_the_runs_follow_the_order_of_the_plan(world, capsys, monkeypatch):
    def refused(arm: str, seed: int, command: str = "train") -> str:
        assert call(command, "--arm", arm, "--seed", seed, "--go", "D2") == 1
        return capsys.readouterr().out

    assert "correlate with those of C at 0.99" in refused("Bpp", 42)
    assert "not planned" in refused("C", 11) and "not planned" in refused("C1", 1337)  # five seeds; C1 has one
    assert "come first: train Bp_42, dev-select Bp_42\n" in refused("C", 42) and "come first: train Bp_42, " in refused("C1", 42)
    assert "come first: train Bp_42\n" in refused("Bp", 42, "devselect")
    with monkeypatch.context() as m:
        m.setattr(X, "run", lambda *a, **k: {"finite_weights": False, "step": 3})
        assert call("train", "--arm", "Bp", "--seed", 42, "--go", "D2") == 3 and "STOP AND ASK: the weights are not finite" in capsys.readouterr().out
    for arm in X.MAIN:
        assert call("train", "--arm", arm, "--seed", 42, "--go", "D2") == 0
        with pytest.raises(SystemExit, match="never repeated"):
            call("train", "--arm", arm, "--seed", 42, "--go", "D2")
        capsys.readouterr()
        if arm == "Bp":
            assert "come first: dev-select Bp_42\n" in refused("C", 42)
        assert call("devselect", "--arm", arm, "--seed", 42, "--go", "D2") == 0
    shown = capsys.readouterr().out + "".join(p.read_text() for p in (world / "logs").glob("*.log"))
    assert "CHUNK" in shown and "0.123" not in shown and "TASK" not in shown and "TYPES" not in shown  # no accuracy
    assert "come first: dev-select Model A, has an arm moved?\n" in refused("Bp", 1337)

    runs = {a: world / f"outputs/m7/runs/{a}_42" for a in X.MAIN}
    logs = {a: G.read_jsonl(r / "metrics.jsonl") for a, r in runs.items()}
    cfgs = {a: json.loads((r / "config.json").read_text()) for a, r in runs.items()}
    assert all([r["prompts"] for r in logs[a]] == [r["prompts"] for r in logs["C"]] for a in X.MAIN)
    assert len({c["settings_hash"] for c in cfgs.values()}) == 1 and len({c["config_hash"] for c in cfgs.values()}) == 3
    shared = ("id", "completion", "tokens")
    first = {a: [[x[k] for k in shared] + [x["terms"]["format_term"], x["terms"]["brevity_term"]]
                 for x in G.read_jsonl(r / "answers.jsonl") if x["step"] == 1] for a, r in runs.items()}
    assert first["Bp"] == first["C"] == first["R"]  # the same prompts, seeds and answers in step 1, paid differently
    terms = {a: set(logs[a][0]["terms"]) - {"format_term", "brevity_term"} for a in X.MAIN}
    assert terms == {"Bp": {"id_binary"}, "C": {"id_ontology"}, "R": {"id_control"}}
    for r in runs.values():
        last, weights = G.read_jsonl(r / "runs.jsonl")[-1], "adapter_model.safetensors"
        assert last["step"] == last["of"] == 2 and last["finite_weights"]
        final = (r / "checkpoints/checkpoint-2" / weights).read_bytes()  # the last step is the final model
        assert (r / "adapter" / weights).read_bytes() == (r / "adapters/step-0002" / weights).read_bytes() == final


def test_5_dev_select_and_the_check_after_seed_42(world, capsys, monkeypatch):
    monkeypatch.setattr(V, "ARMS", X.MAIN)
    (world / "scripts/m7_moved.py").write_text("committed")
    commit(world, "scripts/m7_moved.py")
    assert V.main() == 1 and "these steps come first: dev-select Model A" in capsys.readouterr().out
    for go in ([], ["--go", "D1"]):
        assert call("devselect", "--model-a", *go) == 1 and "committed owner decision" in capsys.readouterr().out
    assert call("devselect", "--model-a", "--go", "D2") == 0
    assert call("devselect", "--arm", "C", "--seed", 1337, "--go", "D2") == 1
    rows = G.read_jsonl(world / "outputs/m7/runs/C_42/devselect.jsonl")
    assert [r["checkpoint"] for r in rows] == ["step-0002"] and set(G.TYPES) < set(rows[0]["all"]["4096"])
    assert set(rows[0]) >= {"all", "attack", "cwe"}
    assert call("train", "--arm", "Bp", "--seed", 1337, "--go", "D2") == 1
    records = world / "outputs/m7/runs/C_42/runs.jsonl"
    kept = records.read_text()
    records.write_text(kept.replace('"finite_weights": true', '"finite_weights": false'))
    capsys.readouterr()
    assert V.main() == 3 and "STOP AND ASK: the weights are not finite numbers in C_42" in capsys.readouterr().out
    assert call("train", "--arm", "Bp", "--seed", 1337, "--go", "D2") == 3
    records.write_text(kept)
    assert V.main() == 0
    capsys.readouterr()
    moved = world / "outputs/m7/moved.json"
    body = moved.read_text()
    moved.write_text(json.dumps({"moved": dict.fromkeys(X.MAIN, False)}))
    second = ("train", "--arm", "Bp", "--go", "D2", "--seed")
    assert call(*second, 1337) == 3 and "STOP AND ASK: no arm has moved" in capsys.readouterr().out
    moved.write_text(body)
    assert call(*second, 1337) == 0 and call(*second, 80085) == 1
    assert "come first: dev-select Bp_1337, train C_1337, " in capsys.readouterr().out


def test_6_changed_code_or_prompts_need_the_gpu_checks_again(world, capsys, monkeypatch):
    before = X.smoke_folder(P.load_manifest(world))
    with monkeypatch.context() as m:
        m.setitem(G.SETTINGS["trainer"], "learning_rate", 2e-5)
        assert X.smoke_folder(P.load_manifest(world)) != before
    with monkeypatch.context() as m:
        m.setitem(P.open_pools.GRPO_SAMPLING, "temperature", 1.2)
        assert X.smoke_folder(P.load_manifest(world)) != before
    (world / "uv.lock").write_text("another package")
    commit(world, "uv.lock")
    assert X.smoke_folder(P.load_manifest(world)) != before
    one = ("train", "--arm", "C", "--seed", 1337, "--go", "D2")
    for argv in (one, ("devselect", *one[1:]), ("smoke", "beta0", "--go", "D1"), ("seeds",)):
        if argv == ("seeds",):
            (world / X.SEEDS).unlink()
        assert call(*argv) == 3
        assert "conditions than the present ones, so the arms could not be compared: Bp_1337 (training code); Bp_42 (training code); C_42" in capsys.readouterr().out
    tiny_world.git(world, "checkout", X.SEEDS)
    monkeypatch.setattr(X, "other_conditions", lambda manifest: {})
    assert call(*one) == 1 and "GPU checks" in capsys.readouterr().out


def test_7_another_model_a_is_refused(world):
    path = world / "outputs/m6/sft/quote_42/adapter/adapter_model.safetensors"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(SystemExit, match="Model A is not the adapter"):
        X.load()
