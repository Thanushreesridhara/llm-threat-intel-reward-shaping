"""M7, scripts/m7_grpo.py: refusals, GPU checks, seeds, order of the runs. In small, on the CPU (tests/tiny_world.py)."""
# ruff: noqa: E501

import json
from types import SimpleNamespace

import pytest
import tiny_grpo as tiny
import tiny_world

G, P, V, X = tiny_world.G, tiny_world.P, tiny_world.V, tiny_world.X
LEGS, commit, FREE_GPU = tiny_world.LEGS, tiny_world.commit, X.free_gpu


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    with tiny_world.world(tmp_path_factory.mktemp("world")) as root:
        yield root


def call(*argv) -> int:
    return X.main([str(a) for a in argv])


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
        for noise, gap, wrong in ((0.06, 0.07, set()), (0.06, 0.17, set()), (0.06, 0.19, {WEIGHTS}), (0.02, 0.09, {WEIGHTS}), (0.3, 0.49, set()), (0.3, 0.55, {WEIGHTS, CLOSER}),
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
        # the resume test sees it here too, but only because this engine changes its answers with any change of the weights
        assert [x.split(":")[0] for x in failed] == ["FAIL  exact resume", "FAIL  the engine follows the training"]
        monkeypatch.setattr(tiny.Engine, "stale", False)
        monkeypatch.setattr(tiny.Engine, "offset", 0.06)
        base = X.smoke_folder(P.load_manifest(root)) / "base"
        (base / "done").unlink()
        assert call("smoke", "base", "--go", "D1") == 3 and not (base / "done").exists()
        assert "STOP AND ASK: step 1: the log-probabilities of the engine and of the trainer are 0.06" in capsys.readouterr().out


# The tests below run in this order and share one world: each step needs what the one before it left behind.


def test_1_nothing_starts_without_a_decision_committed_code_or_with_foreign_switches(world, capsys, monkeypatch):
    leg, one = ["smoke", "straight", "--go"], ["train", "--arm", "C", "--seed", 42, "--go"]
    for argv in (leg[:-1], [*leg, "D2"], one[:-1], [*one, "D1"]):  # D1 is for the GPU checks, D2 for the runs
        assert call(*argv) == 1 and "committed owner decision" in capsys.readouterr().out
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
        resume, "same answers in the first step after the resume"}
    ends = "resumed/checkpoints/checkpoint-{}"
    half, full = (folder / ends.format(n) / "adapter_model.safetensors" for n in (2, 4))
    assert failed(ends.format(4) + "/adapter_model.safetensors", lambda _: half.read_bytes()) == {
        resume, "weights at the end", "clearly closer to the uninterrupted run than the weights of the checkpoint"}  # as if the steps after the resume had not trained
    assert full.read_bytes() != half.read_bytes()
    state = (folder / ends.format(2) / "rng_state.pth").read_bytes()
    assert failed(ends.format(4) + "/rng_state.pth", lambda _: state) == {resume, "same random state at the end"}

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
