"""M7 GRPO, src/ctirl/train/grpo.py: equal arms, order, seeds, log, beta 0, crash and exact resume. No GPU.

A tiny random model runs through TRL's own trainer and its own code for vLLM; only the engine is a stand-in.
"""

import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # before torch: another job may be using the GPU

import pytest
import tiny_grpo as tiny
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import open_pools  # noqa: E402

from ctirl.rewards import ontology  # noqa: E402
from ctirl.rewards.composite import reward_functions  # noqa: E402
from ctirl.train import grpo as G  # noqa: E402, N812

torch.set_num_threads(2)
INPUTS = {"prompts": "x", "sampling": open_pools.GRPO_SAMPLING}
MAIN = ("Bp", "C", "R", "Bpp")
CPU = {"use_cpu": True, "bf16": False, "gradient_checkpointing": False, "optim": "adamw_torch", "save_steps": 2}
POOL = {i["id"]: i for i in tiny.items(20)}  # 8 prompts per step, so a run of 6 steps starts the pool twice again
LOG = {"step", "clock", "raw", "seconds", "loss", "loss_by_hand", "loss_size", "grad_norm", "lr", "kl",
       "reference_passes", "missing_gold", "prompts", "types", "unrelated_but_near", "terms", "reward",
       "flat_groups", "mean_abs_advantage", "wrong_valid", "wrong_valid_paid", "wrong_valid_credit", "tokens",
       "longest", "cut", "format_valid", "repetition", "entropy", "library"}


@pytest.fixture(autouse=True)
def engine(monkeypatch):
    import trl.generation.vllm_generation as generation

    monkeypatch.setattr(generation, "LLM", tiny.Engine)
    tiny.ignore_the_clock(monkeypatch)


def set_up(out: Path, resume=False, steps=6, arm="C", trained=True, **k):
    ontology.reset_missing_gold()  # it counts for the whole process, so also what other test files left behind
    order = G.prompt_order(POOL, 42, steps)
    cfg = G.run_config(arm, 42, steps, order, INPUTS)
    checkpoint = G.open_run(out, cfg, resume)
    rows = [{"prompt": POOL[i]["prompt"], "prompt_id": i, "gold_id": POOL[i]["gold"], "family": POOL[i]["family"]}
            for i in order]
    rewards = reward_functions(cfg["id_term"], tiny.GRAPHS, cfg["brevity"])
    return G.make_trainer(tiny.model(trained), tiny.tokenizer(), rows, rewards, tiny.GRAPHS, out, cfg, checkpoint,
                          **{**CPU, **k}), checkpoint


def run(out: Path, **k):
    trainer, checkpoint = set_up(out, **k)
    trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    return trainer


def log(out: Path) -> list[dict]:
    """The metrics without what may differ between equal runs: times, and the library's own copy with its times."""
    return [{k: v for k, v in r.items() if k not in ("clock", "raw", "seconds", "library")}
            for r in G.read_jsonl(out / "metrics.jsonl")]


@pytest.fixture(scope="module")
def straight(tmp_path_factory):
    import trl.generation.vllm_generation as generation

    with pytest.MonkeyPatch.context() as m:
        m.setattr(generation, "LLM", tiny.Engine)
        tiny.ignore_the_clock(m)
        out = tmp_path_factory.mktemp("straight") / "run"
        run(out)
        return out


# --- arms, settings, order, seeds -------------------------------------------------------------------------------------


def test_the_id_term_is_the_only_difference_between_the_four_arms():
    order = G.prompt_order(POOL, 42, 500)
    cfgs = {a: G.run_config(a, 42, 500, order, INPUTS) for a in G.ARMS}
    shared = [{k: v for k, v in cfgs[a].items() if k not in ("arm", "id_term", "config_hash")} for a in MAIN]
    assert all(x == shared[0] for x in shared) and all(set(G.ARMS[a]) == {"id_term"} for a in MAIN)
    assert len({cfgs[a]["settings_hash"] for a in MAIN}) == 1 and len({cfgs[a]["config_hash"] for a in G.ARMS}) == 6
    assert [G.ARMS[a]["id_term"] for a in MAIN] == ["binary", "ontology", "control", "shallow"]
    assert G.ARMS["C1"] == {"id_term": "ontology", "start": "base", "steps": 1000}
    assert G.ARMS["C2"] == {"id_term": "ontology", "brevity": False}
    warmer = INPUTS | {"sampling": INPUTS["sampling"] | {"temperature": 1.2}}
    for other in (G.run_config("C", 7, 500, order, INPUTS), G.run_config("C", 42, 500, order, warmer)):
        assert other["settings_hash"] != cfgs["C"]["settings_hash"]


def test_no_arm_reaches_the_arguments_of_the_trainer():
    import inspect

    assert list(inspect.signature(G.grpo_arguments).parameters) == ["out", "cfg", "overrides"]
    same = [G.grpo_arguments(Path("x"), G.run_config(a, 42, 500, [], INPUTS)) for a in (*MAIN, "C2")]
    assert all(x == same[0] for x in same)
    assert "arm" not in "".join(inspect.getsource(G.make_trainer).split()).replace("warm", "")


def test_the_settings_are_those_of_the_plan():
    a = G.grpo_arguments(Path("x"), G.run_config("C", 42, 500, [], INPUTS))
    assert (a["max_steps"], a["learning_rate"], a["max_completion_length"]) == (500, 1e-5, 1024)
    assert a["num_generations"] == 6 and a["per_device_train_batch_size"] * a["gradient_accumulation_steps"] == 8 * 6
    assert (a["loss_type"], a["scale_rewards"], a["beta"]) == ("dr_grpo", "none", 0.0)
    shared = open_pools.GRPO_SAMPLING  # one place for pruning and training, and no second one here
    assert {k: a[k] for k in shared} == shared and not shared.keys() & G.SETTINGS["trainer"].keys()
    assert G.COMMON == {"start": "model_a", "steps": 500, "brevity": True} and G.SETTINGS["max_prompt"] == 1536
    assert "eval_strategy" not in a and "load_best_model_at_end" not in a  # no early stopping, no choice of checkpoint


def test_the_order_is_fixed_by_the_seed_and_covers_the_pool():
    ids = list(POOL)
    order = G.prompt_order(ids, 42, 5)
    assert order == G.prompt_order(reversed(ids), 42, 5) and len(order) == 40
    assert order != G.prompt_order(ids, 7, 5)
    assert set(order[:20]) == set(order[20:]) == set(ids) and order[:20] != order[20:]
    assert G.prompt_order(ids, 42, 10)[:40] == order  # C1 with 1,000 steps begins like the others


def test_every_request_has_its_own_seed():
    from vllm import SamplingParams

    seeds = [G.request_seed(42, s, i) for s in range(1, 501) for i in range(48)]
    assert len(set(seeds)) > 0.9999 * len(seeds) and 0 <= min(seeds) and max(seeds) < 2**31
    assert not set(seeds) & {G.request_seed(7, s, i) for s in range(1, 501) for i in range(48)}

    got, kept, step = [], [], [1]
    llm = SimpleNamespace(generate=lambda prompts, sampling_params, **k: got.append((sampling_params, k)) or ["out"])
    G.seed_requests(llm, 42, lambda: step[0], kept.append)
    G.seed_requests(llm, 42, lambda: step[0], kept.append)  # a second trainer on the same engine does not wrap twice
    params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=9, logprobs=0)
    llm.generate(["a", "b"], sampling_params=params, use_tqdm=False)
    step[0] = 2
    llm.generate(["a", "b"], params)
    assert [[p.seed for p in ps] for ps, _ in got] == [[G.request_seed(42, s, i) for i in (0, 1)] for s in (1, 2)]
    assert got[0][1] == {"use_tqdm": False} and kept == [["out"], ["out"]]
    assert params.seed is None and {(p.temperature, p.top_k, p.logprobs) for ps, _ in got for p in ps} == {(0.6, 20, 0)}


# --- log --------------------------------------------------------------------------------------------------------------


def test_answer_types_advantages_and_shares_by_hand():
    ids = [*tiny.ANSWERS["cwe"][:5], "CWE-9"]
    texts = [tiny.answer(i) for i in ids]
    texts[5] = "<think> never closed"
    terms = reward_functions("ontology", tiny.GRAPHS)
    args = {"gold_id": ["CWE-89"] * 6, "family": ["cwe"] * 6}
    paid = [list(x) for x in zip(*(t(texts, **args) for t in terms), strict=True)]
    item = {"prompt_id": "p", "gold_id": "CWE-89", "family": "cwe"}
    rows = G.answer_rows(3, [item] * 6, texts, [10] * 5 + [40], paid, [t.__name__ for t in terms], tiny.GRAPHS, 6)
    assert [r["type"] for r in rows] == ["exact", "parent", "child", "sibling", "unrelated", "invalid"]
    assert [r["terms"]["id_ontology"] for r in rows] == [1.0, 0.5, 0.4, 0.15, 0.05, -0.5]
    assert [r["reward"] for r in rows] == pytest.approx([1.5, 1.0, 0.9, 0.65, 0.55, -1.0])
    assert [r["advantage"] for r in rows] == pytest.approx([r["reward"] - 0.6 for r in rows])
    s = G.step_summary(rows, 6)
    assert s["types"] == dict.fromkeys(G.TYPES, 1 / 6) and s["unrelated_but_near"] == 1 / 6
    assert (s["flat_groups"], s["wrong_valid"], s["wrong_valid_paid"], s["format_valid"]) == (0, 4 / 6, 1, 5 / 6)
    assert s["wrong_valid_credit"] == pytest.approx(1.1 / 4) and s["mean_abs_advantage"] == pytest.approx(3.3 / 6)
    assert (s["tokens"], s["longest"], s["entropy"]) == (15, 40, None)
    assert [r["type"] for r in G.extremes(rows, 2)["highest"]] == ["exact", "parent"]
    assert [r["type"] for r in G.extremes(rows, 2)["lowest"]] == ["invalid", "unrelated"]
    with pytest.raises(RuntimeError, match="not together"):
        G.answer_rows(3, [item] * 5 + [item | {"prompt_id": "q"}], texts, [1] * 6, paid, ["a"] * 3, tiny.GRAPHS, 6)


def test_repetition_sees_a_loop_that_never_closes():
    assert G.repetition("<think> " + "a b c d " * 40) > 0.9
    assert G.repetition(" ".join(map(str, range(100)))) == 0 and G.repetition("a b c d a b c d") == 0


def test_a_run_logs_everything_and_trains_on_what_it_logs(straight):
    rows, answers = G.read_jsonl(straight / "metrics.jsonl"), G.read_jsonl(straight / "answers.jsonl")
    assert [r["step"] for r in rows] == [1, 2, 3, 4, 5, 6] and len(answers) == 6 * 48
    assert all(set(r) == LOG and all(r[k] is not None for k in LOG - {"kl"}) for r in rows)
    assert all(not r["kl"] and r["reference_passes"] == 0 and r["missing_gold"] == 0 for r in rows)
    assert [r["prompts"] for r in rows] == [G.prompt_order(POOL, 42, 6)[i : i + 8] for i in range(0, 48, 8)]
    assert all(sum(r["types"].values()) == pytest.approx(1) for r in rows)
    assert all(0 < r["entropy"] < math.log(len(tiny.WORDS)) + 1 for r in rows)
    assert all(abs(r["loss_by_hand"]) <= r["loss_size"] and r["library"][G.LOGP_GAP] < 1e-4 for r in rows)
    assert {k for r in rows for k in r["terms"]} == {"format_term", "id_ontology", "brevity_term"}
    assert (straight / "adapters/step-0006/adapter_model.safetensors").exists()
    paid = json.loads((straight / "paid/step-0006.json").read_text())
    assert len(paid["highest"]) == len(paid["lowest"]) == 10
    assert min(r["reward"] for r in paid["highest"]) >= max(r["reward"] for r in paid["lowest"])


@pytest.mark.parametrize("temperature", [0.6, 1.0])
def test_the_loss_and_the_advantages_are_those_of_the_log(tmp_path, monkeypatch, temperature):
    monkeypatch.setitem(open_pools.GRPO_SAMPLING, "temperature", temperature)
    trainer, _ = set_up(tmp_path / "x", steps=1, vllm_importance_sampling_correction=False)
    seen, inner = [], trainer.compute_loss

    def spy(model, inputs, *a, **k):  # the trainer shuffles the answers of a step, so they are matched by their text
        ids = inputs["completion_ids"][0][inputs["completion_mask"][0].bool()]
        seen.append((" ".join(tiny.WORDS[i] for i in ids[:-1]), round(float(inputs["advantages"][0]), 5)))
        return inner(model, inputs, *a, **k)

    trainer.compute_loss = spy
    trainer.train()
    assert tiny.Engine.made[-1].sampling == {(temperature, 0.95, 20, 0.0)} and trainer.temperature == temperature
    row, answers = log(tmp_path / "x")[0], G.read_jsonl(tmp_path / "x/answers.jsonl")
    assert sorted(seen) == sorted((r["completion"], round(r["advantage"], 5)) for r in answers)
    assert row["loss"] == pytest.approx(row["loss_by_hand"], rel=1e-3) and row["loss"] != 0


# --- crash and resume -------------------------------------------------------------------------------------------------


def same(a: Path, b: Path, step: int = 6) -> bool:
    return (log(a) == log(b) and (a / "answers.jsonl").read_text() == (b / "answers.jsonl").read_text()
            and G.adapter_distance(a / f"checkpoints/checkpoint-{step}", b / f"checkpoints/checkpoint-{step}") == 0)


def test_a_crashed_run_continues_exactly_like_a_run_that_never_stopped(tmp_path, straight, monkeypatch):
    out, one, calls = tmp_path / "run", tiny.Engine.one, []

    def crash(*a):
        calls.append(1)
        if len(calls) > 4 * 48 + 10:  # in step 5, after the checkpoint of step 4
            raise MemoryError("made up")
        return one(*a)

    monkeypatch.setattr(tiny.Engine, "one", staticmethod(crash))
    with pytest.raises(MemoryError):
        run(out)
    monkeypatch.setattr(tiny.Engine, "one", staticmethod(one))
    with (out / "answers.jsonl").open("a") as f:  # what a crash in the middle of a step can leave behind
        f.write(json.dumps({"step": 5, "index": 0}) + "\n" + '{"step": 5, "ind')
    assert G.last_checkpoint(out).name == "checkpoint-4"
    trainer = run(out, resume=True)
    assert trainer.loaded_exactly is True and same(straight, out)
    assert [r["step"] for r in G.read_jsonl(out / "answers.redone.jsonl")] == [5]
    assert G.adapter_distance(out / "checkpoints/checkpoint-4", out / "checkpoints/checkpoint-6") > 0


def test_a_checkpoint_that_does_not_load_exactly_stops_the_run(tmp_path, monkeypatch):
    from transformers import Trainer

    run(tmp_path / "run", stop_at=2)
    for method in ("_load_rng_state", "_load_optimizer_and_scheduler"):
        with monkeypatch.context() as m:
            m.setattr(Trainer, method, lambda self, checkpoint: None)
            with pytest.raises(RuntimeError, match="differs from the checkpoint"):
                run(tmp_path / "run", resume=True)
    assert run(tmp_path / "run", resume=True).loaded_exactly is True


def test_another_configuration_or_a_finished_run_is_not_continued(tmp_path):
    cfg = G.run_config("C", 42, 6, [], INPUTS)
    out = tmp_path / "C_42"
    with pytest.raises(SystemExit, match="no run with this configuration"):
        G.open_run(out, cfg, True)
    assert G.open_run(out, cfg, False) is None and G.open_run(out, cfg, True) is None
    with pytest.raises(SystemExit, match="not empty"):
        G.open_run(out, cfg, False)
    with pytest.raises(SystemExit, match="no run with this configuration"):
        G.open_run(out, G.run_config("C", 42, 7, [], INPUTS), True)
    (out / "runs.jsonl").write_text(json.dumps({"adapter_sha256": "x"}) + "\n")
    for resume in (True, False):
        with pytest.raises(SystemExit, match="never repeated"):
            G.open_run(out, cfg, resume)


def test_a_crash_after_the_last_step_but_before_the_record_is_finished_without_training(tmp_path, straight):
    from safetensors.torch import load_file, save_file

    out = tmp_path / "run"
    run(out)
    trainer = run(out, resume=True)  # the last checkpoint is there; the record that ends a run was never written
    assert trainer.state.global_step == 6 and not trainer.diverged and same(straight, out)
    assert not G.read_jsonl(out / "answers.redone.jsonl")
    weights = str(out / "checkpoints/checkpoint-6/adapter_model.safetensors")
    save_file({k: v * math.nan for k, v in load_file(weights).items()}, weights)
    assert run(out, resume=True).diverged


def test_a_partial_checkpoint_is_not_used(tmp_path):
    for step, files in ((25, G.CHECKPOINT_FILES), (100, G.CHECKPOINT_FILES), (125, G.CHECKPOINT_FILES[:-1])):
        folder = tmp_path / f"checkpoints/checkpoint-{step}"
        folder.mkdir(parents=True)
        for name in files:
            (folder / name).write_text("")
    assert G.last_checkpoint(tmp_path).name == "checkpoint-100"


def test_weights_that_are_not_finite_end_the_run(tmp_path):
    trainer, _ = set_up(tmp_path / "x")
    inner = trainer.compute_loss
    trainer.compute_loss = lambda *a, **k: inner(*a, **k) * (math.nan if trainer.state.global_step == 2 else 1)
    trainer.train()
    assert trainer.diverged and trainer.state.global_step == 3 and len(log(tmp_path / "x")) == 3


@pytest.mark.parametrize(("stale", "follows"), [(False, True), (True, False)])
def test_an_engine_with_the_old_weights_is_seen_only_by_the_direct_check(tmp_path, monkeypatch, stale, follows):
    monkeypatch.setattr(tiny.Engine, "stale", stale)
    trainer = run(tmp_path / "x", steps=3, compare_at=3, learning_rate=2e-4)
    gaps = [r["library"][G.LOGP_GAP] for r in G.read_jsonl(tmp_path / "x/metrics.jsonl")]
    assert max(gaps) < G.SETTINGS["max_logp_gap"]  # after so few steps the old weights pass this limit as well
    weights = G.adapter_now(trainer.model)
    found = G.engine_report(trainer)
    assert all(torch.equal(v, weights[k]) for k, v in G.adapter_now(trainer.model).items())  # it puts them back
    assert len(found["now"]) == len(found["start"]) == 48 and found["tokens"] > 48 and found["not_scored"] == 0
    assert found["followed"] == pytest.approx(1 if follows else 0, abs=0.05)
    near, far = ("now", "start") if follows else ("start", "now")
    assert found[f"gap_{near}"] < found[f"gap_{far}"] / 5


@pytest.mark.parametrize("offset", [0.04, 0.06])
def test_a_run_stops_before_it_saves_if_engine_and_trainer_are_too_far_apart(tmp_path, monkeypatch, offset):
    trainer, _ = set_up(tmp_path / "x", steps=4)

    def from_step_3(self, output, params, scored=tiny.Engine.scored):
        tiny.Engine.offset = offset if trainer.state.global_step >= 2 else 0.0
        return scored(self, output, params)

    monkeypatch.setattr(tiny.Engine, "offset", 0.0)
    monkeypatch.setattr(tiny.Engine, "scored", from_step_3)
    if offset < G.SETTINGS["max_logp_gap"]:
        trainer.train()
    else:
        with pytest.raises(G.StopAndAsk, match="step 3: the log-probabilities of the engine and .* are 0.06"):
            trainer.train()
        assert G.last_checkpoint(tmp_path / "x").name == "checkpoint-2" and len(log(tmp_path / "x")) == 3


def test_a_stop_is_saved_with_the_whole_row_of_the_log_and_outlives_the_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(tiny.Engine, "offset", 0.06)
    out = tmp_path / "x"
    with pytest.raises(G.StopAndAsk):
        run(out, steps=2)
    row = G.read_jsonl(out / "metrics.jsonl")[-1]
    saved = G.read_jsonl(out / "stops.jsonl")
    assert [(s["run"], s["kind"], s["step"]) for s in saved] == [("x", "log-probability", 1)]
    assert saved[0]["metrics"] == row and row["library"][G.LOGP_GAP] == pytest.approx(0.06, abs=0.001)
    with pytest.raises(G.StopAndAsk):  # the same again: both stops are kept
        run(out, steps=2, resume=True)
    monkeypatch.setattr(tiny.Engine, "offset", 0.0)
    run(out, steps=2, resume=True)
    assert [s["step"] for s in G.read_jsonl(out / "stops.jsonl")] == [1, 1] and len(log(out)) == 2
    assert G.read_jsonl(out / "stops.jsonl")[0]["metrics"] == row  # in the log itself the step counts once


def test_step_times_do_not_follow_the_normal_clock(tmp_path, monkeypatch):
    began, calls = time.time(), []
    monkeypatch.setattr(G.time, "time", lambda: calls.append(1) or began - 100 * len(calls))  # it jumps back
    run(tmp_path / "x", steps=2)
    rows = G.read_jsonl(tmp_path / "x/metrics.jsonl")
    assert calls and all(0 < r["seconds"] < 60 for r in rows) and 0 < rows[1]["raw"] - rows[0]["raw"] < 60
    assert 0 < G.mean_step_seconds(rows, 1) < 60
    rows = [{"step": n, "clock": 1e9 + 18.0 * n - (30 if n > 7 else 0), "raw": 5.0 + 18.0 * n} for n in range(1, 11)]
    assert G.mean_step_seconds(rows, 5) == pytest.approx(18.0)
    before = time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
    assert before <= G.raw_clock() <= time.clock_gettime(time.CLOCK_MONOTONIC_RAW)


def test_a_stop_is_saved_before_the_row_of_the_log_and_goes_to_the_file_that_the_caller_names(tmp_path, monkeypatch):
    monkeypatch.setattr(tiny.Engine, "offset", 0.06)
    trainer, _ = set_up(tmp_path / "runs/C_42", steps=1, stops=tmp_path / "stops.jsonl")
    (tmp_path / "runs/C_42/metrics.jsonl").mkdir()  # the log cannot be written
    with pytest.raises((G.StopAndAsk, IsADirectoryError)):
        trainer.train()
    assert [(s["run"], s["step"]) for s in G.read_jsonl(tmp_path / "stops.jsonl")] == [("runs/C_42", 1)]


def test_an_answer_for_another_prompt_or_a_16_bit_adapter_is_refused(tmp_path, monkeypatch):
    one = tiny.Engine.one
    monkeypatch.setattr(tiny.Engine, "one", staticmethod(lambda p, s, w: one([*p[:-1], 9], s, w)))
    with pytest.raises(RuntimeError, match="other prompt tokens"):
        run(tmp_path / "x")
    whole = tiny.model
    monkeypatch.setattr(tiny, "model", lambda trained: whole(trained).to(torch.bfloat16))
    with pytest.raises(RuntimeError, match="not in 32-bit"):
        set_up(tmp_path / "y")


# --- beta 0 -----------------------------------------------------------------------------------------------------------


def test_beta_0_part_1_every_arm(tmp_path):
    for arm in ("Bp", "C", "Bpp", "C1", "C2"):  # R needs its file: tests/test_m7_pool.py
        trainer, _ = set_up(tmp_path / arm, arm=arm, trained=arm != "C1")
        assert G.beta_problems(trainer) == [] and trainer.beta == trainer.args.beta == 0
    with pytest.raises(G.StopAndAsk, match="beta is 0.02"):
        set_up(tmp_path / "on", beta=0.02)
    assert [(s["kind"], s["step"]) for s in G.read_jsonl(tmp_path / "on/stops.jsonl")] == [("KL", 0)]
    trainer.model.add_adapter("ref", trainer.model.peft_config["default"])
    assert G.beta_problems(trainer) == ["there is a reference copy of the adapter"]


def test_beta_0_part_2_wrong_reference_values_change_nothing(tmp_path, monkeypatch):
    trainer, _ = set_up(tmp_path / "x", probe=True)
    with pytest.raises(G.ProbeDone):
        trainer.train()
    found = trainer.found
    assert found["same_with_beta_0"] and found["changes_with_test_beta"] and found["reference_passes"] == 1
    assert found["beta0_loss"] == found["beta0_gradient"] == 0 and found["test_beta_loss"] > 0.01
    assert trainer.beta == 0 and trainer.state.global_step == 0  # nothing was updated

    from trl import GRPOTrainer

    inner = GRPOTrainer.compute_loss

    def leaks(self, model, inputs, *a, **k):  # a library that applies the KL term although beta is 0
        reference = inputs["ref_per_token_logps"]
        return inner(self, model, inputs, *a, **k) + (0 if reference is None else 1e-3 * reference.exp().mean())

    monkeypatch.setattr(GRPOTrainer, "compute_loss", leaks)
    trainer, _ = set_up(tmp_path / "y", probe=True)
    with pytest.raises(G.ProbeDone):
        trainer.train()
    assert not trainer.found["same_with_beta_0"]


def test_beta_0_part_2_on_the_loss_of_unsloth(monkeypatch):
    monkeypatch.setenv("UNSLOTH_IS_PRESENT", "1")
    try:
        from unsloth_zoo.rl_replacements import grpo_compute_loss
    except Exception as e:
        pytest.skip(f"Unsloth's loss cannot be loaded without a GPU here: {e}")
    torch.manual_seed(0)
    new = torch.randn(2, 5, requires_grad=True)
    old, right = new.detach() + 0.01, torch.randn(2, 5)
    settings = {"loss_type": "dr_grpo", "max_completion_length": 8, "num_items_in_batch": 10,
                "current_gradient_accumulation_steps": 1}

    def measure(beta, reference):
        loss = grpo_compute_loss(reference, new, old, None, torch.zeros(2, 5, dtype=torch.long), torch.ones(2, 5), beta,
                                 torch.tensor([0.5, -0.5]), **settings)[0]
        return float(loss.detach()), torch.autograd.grad(loss, new)[0].flatten()

    found = G.probe_result(measure, right, 1.5 * right - 1.0)
    assert found["same_with_beta_0"] and found["beta0_loss"] == 0 and found["changes_with_test_beta"]


def test_beta_0_part_3_a_reference_pass_or_a_kl_value_stops_a_run(tmp_path):
    trainer, _ = set_up(tmp_path / "x")
    trainer.beta = 0.02  # switched on behind the check of part 1
    with pytest.raises(G.StopAndAsk, match="step 1: .* although beta is 0"):  # not a crash
        trainer.train()
    assert log(tmp_path / "x")[0]["kl"] > 0 and log(tmp_path / "x")[0]["reference_passes"] == 1
    saved = G.read_jsonl(tmp_path / "x/stops.jsonl")
    assert [(s["kind"], s["step"]) for s in saved] == [("KL", 1)] and saved[0]["metrics"]["kl"] > 0
    assert G.last_checkpoint(tmp_path / "x") is None
