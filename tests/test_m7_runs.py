"""M7, scripts/m7_grpo.py: refusals, GPU checks, seeds, order of the runs. In small, on the CPU (tests/tiny_world.py)."""
# ruff: noqa: E501

import json
from types import SimpleNamespace

import pytest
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


# The tests below run in this order and share one world: each step needs what the one before it left behind.


def test_1_nothing_starts_without_a_decision_committed_code_or_with_foreign_switches(world, capsys, monkeypatch):
    leg, one = ["smoke", "straight", "--go"], ["train", "--arm", "C", "--seed", 42, "--go"]
    for argv in (leg[:-1], [*leg, "D2"], one[:-1], [*one, "D1"]):  # D1 is for the GPU checks, D2 for the runs
        assert call(*argv) == 1 and "committed owner decision" in capsys.readouterr().out
    (world / "scripts/m7_pool.py").write_text("not committed")
    assert call("smoke", "straight", "--go", "D1") == 1 and "code is not committed" in capsys.readouterr().out
    (world / "scripts/m7_pool.py").unlink()
    with monkeypatch.context() as m:
        m.setattr(X, "FOREIGN", ["UNSLOTH_FAST"])
        assert call("smoke", "straight", "--go", "D1") == 1 and "UNSLOTH_FAST" in capsys.readouterr().out
    assert G.foreign_switches({"VLLM_X": "1", "HOME": "/", **G.SETTINGS["env"]}) == ["VLLM_X"]
    assert call("train", "--arm", "C", "--seed", 42, "--go", "D2") == 1 and "GPU checks" in capsys.readouterr().out
    assert call("verdict") == 1 and "not done" in capsys.readouterr().out
    assert call("smoke", "resumed", "--go", "D1") == 1 and "'straight' comes first" in capsys.readouterr().out
    assert not (world / "outputs/m7/runs").exists()


def test_2_the_gpu_checks_pass_and_can_fail(world, capsys, monkeypatch):
    folder = X.smoke_folder(P.load_manifest(world))
    (folder / "straight").mkdir(parents=True)
    (folder / "straight/config.json").write_text("a leg that broke off")
    for leg in ("beta0", *LEGS):
        assert call("smoke", leg, "--go", "D1") == 0
    assert call("smoke", "beta0", "--go", "D1") == 0 and "SKIP" in capsys.readouterr().out
    assert len(list(folder.glob("straight.broken-*"))) == 1
    # the engine of this test reports made-up log-probabilities and breaks the format in 10% of its answers
    assert call("verdict") == 1
    out = capsys.readouterr().out
    assert not [x for x in out.splitlines() if x.startswith("FAIL") and "engine" not in x]
    assert "FAIL  the engine has the trainer's weights" in out and "no run may start" in out
    assert call("train", "--arm", "C", "--seed", 42, "--go", "D2") == 1 and call("seeds") == 1
    monkeypatch.setattr(X, "MAX_LOGP_GAP", 9)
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
    assert failed("resumed/metrics.jsonl", rows(3, {"loss": 0.1})) == {resume, "same loss in that step"}
    assert failed("resumed/answers.jsonl", rows(3, {"completion": "other"}, first=3)) == {
        resume, "same answers in the first step after the resume"}
    ends = "resumed/checkpoints/checkpoint-{}"
    half, full = (folder / ends.format(n) / "adapter_model.safetensors" for n in (2, 4))
    assert failed(ends.format(4) + "/adapter_model.safetensors", lambda _: half.read_bytes()) == {
        resume, "weights at the end"}  # as if the steps after the resume had not trained
    assert full.read_bytes() != half.read_bytes()
    state = (folder / ends.format(2) / "rng_state.pth").read_bytes()
    assert failed(ends.format(4) + "/rng_state.pth", lambda _: state) == {resume, "same random state at the end"}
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


def test_4_the_runs_follow_the_order_of_the_plan(world, capsys):
    def refused(arm: str, seed: int) -> str:
        assert call("train", "--arm", arm, "--seed", seed, "--go", "D2") == 1
        return capsys.readouterr().out

    assert "correlate with those of C at 0.99" in refused("Bpp", 42)
    assert "not planned" in refused("C", 11) and "not planned" in refused("C1", 1337)  # five seeds; C1 has one
    assert "come first: Bp_42, C_42, R_42" in refused("C", 1337) and "come first: Bp_42" in refused("C1", 42)
    for arm in X.MAIN:
        assert call("train", "--arm", arm, "--seed", 42, "--go", "D2") == 0
        with pytest.raises(SystemExit, match="never repeated"):
            call("train", "--arm", arm, "--seed", 42, "--go", "D2")
    capsys.readouterr()
    assert "the check after seed 42 is missing" in refused("C", 1337)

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
    with pytest.raises(SystemExit, match="no Dev-Select answers"):
        V.main()
    for go in ([], ["--go", "D1"]):
        assert call("devselect", "--model-a", *go) == 1 and "committed owner decision" in capsys.readouterr().out
    assert call("devselect", "--model-a", "--go", "D2") == 0
    assert call("devselect", "--arm", "C", "--seed", 1337, "--go", "D2") == 1
    for arm in X.MAIN:
        assert call("devselect", "--arm", arm, "--seed", 42, "--go", "D2") == 0
    shown = capsys.readouterr().out + "".join(p.read_text() for p in (world / "logs").glob("*.log"))
    assert "CHUNK" in shown and "0.123" not in shown and "TASK" not in shown and "TYPES" not in shown  # no accuracy
    rows = G.read_jsonl(world / "outputs/m7/runs/C_42/devselect.jsonl")
    assert [r["checkpoint"] for r in rows] == ["step-0002"] and set(G.TYPES) < set(rows[0]["all"]["4096"])
    assert set(rows[0]) >= {"all", "attack", "cwe"}
    assert call("train", "--arm", "C", "--seed", 1337, "--go", "D2") == 1
    assert V.main() == 0
    capsys.readouterr()
    moved = world / "outputs/m7/moved.json"
    body = moved.read_text()
    moved.write_text(json.dumps({"moved": dict.fromkeys(X.MAIN, False)}))
    second = ("train", "--arm", "C", "--go", "D2", "--seed")
    assert call(*second, 1337) == 1 and "stop and ask" in capsys.readouterr().out
    moved.write_text(body)
    assert call(*second, 1337) == 0 and call(*second, 80085) == 1
    assert "come first: Bp_1337, R_1337" in capsys.readouterr().out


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
    one = ("train", "--arm", "Bp", "--seed", 1337, "--go", "D2")
    assert call(*one) == 1 and "started with other code, so the arms could not be compared: Bp_42, C_1337, C_42, R_42" in capsys.readouterr().out
    monkeypatch.setattr(X, "other_code", list)
    assert call(*one) == 1 and "GPU checks" in capsys.readouterr().out


def test_7_another_model_a_is_refused(world):
    path = world / "outputs/m6/sft/quote_42/adapter/adapter_model.safetensors"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(SystemExit, match="Model A is not the adapter"):
        X.load()
