"""The GRPO trainer of M7 on Unsloth's version of the TRL trainer, which is the one that trains on the GPU.

Unsloth changes the libraries for the whole process, so the checks run in a process of their own.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CPU = {"use_cpu": True, "gradient_checkpointing": False, "optim": "adamw_torch", "save_steps": 2}


def test_the_trainer_works_on_unsloths_version(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("UNSLOTH_", "ACCELERATE_"))}
    env |= {"CUDA_VISIBLE_DEVICES": "", "UNSLOTH_ALLOW_CPU": "1", "UNSLOTH_COMPILE_DISABLE": "1", "HF_HUB_OFFLINE": "1",
            "UNSLOTH_LORA_BASE_INT8_FROM_4BIT": "0", "UNSLOTH_GC_KEEP_LAYERS": "0", "OMP_NUM_THREADS": "2",
            "PYTHONPATH": f"{ROOT}/src:{ROOT}/tests:{ROOT}/scripts"}
    done = subprocess.run([sys.executable, __file__], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert done.returncode == 0, (done.stdout + done.stderr)[-4000:]
    found = json.loads(done.stdout.splitlines()[-1])
    assert "Unsloth" in found["trainer"] and found["sampling"] == [[0.6, 0.95, 20, 0.0]]
    assert found["precision"] == "torch.bfloat16"
    assert max(found["loss_gaps"]) < 1e-3  # against the formula of Dr. GRPO, worked out by hand
    assert len(found["gradient_gaps"]) == 5 and max(found["gradient_gaps"]) < 0.03  # 0.8% is the rounding of bf16
    assert found["resumed_equals_straight"] and found["loaded_exactly"] is True
    assert len(found["part_1"]) == 6 and not any(found["part_1"].values())
    assert found["probe"]["same_with_beta_0"] and found["probe"]["changes_with_test_beta"]
    assert found["probe"]["reference_passes"] > 0
    good, stale = found["engine"]["good"], found["engine"]["stale"]
    assert len(good["now"]) == len(stale["now"]) == 48 and good["not_scored"] == stale["not_scored"] == 0
    assert good["followed"] > 0.8 and good["gap_now"] < good["gap_start"]
    assert stale["followed"] < 0.2 and stale["gap_now"] > stale["gap_start"]
    replay = found["replay"]
    assert replay["distance"] == 0 and max(replay["own"]) < 1
    assert len(replay["gaps"]) == 4 and max(replay["gaps"]) < 0.05
    assert "although beta is 0" in found["beta_on"] and found["saved_stops"] == [["beta", "KL", 1]]
    assert "float16, not in bf16" in found["float16"]


def main():
    import unsloth  # noqa: F401  # before trl, transformers and peft
    from unsloth.models import rl

    rl.patch_trl_disable_gradient_checkpointing()  # what FastLanguageModel does on a GPU
    rl._patch_trl_rl_trainers_impl("grpo_trainer")
    rl.patch_trl_vllm_generation()
    import open_pools
    import tiny_grpo as tiny
    import torch

    from ctirl.rewards.composite import reward_functions
    from ctirl.train import grpo as G

    torch.set_num_threads(2)
    pool = {i["id"]: i for i in tiny.items(20)}
    sampling = open_pools.GRPO_SAMPLING | {"temperature": 0.6}  # at 1.0 a loss that ignores it would look right

    def new_model():
        model, engine = tiny.model(), tiny.Engine()
        model.vllm_engine = engine
        model.load_lora = lambda *a, **k: engine.load(tiny.merged(model)) or "lora"  # Unsloth calls it for each request
        return model

    def set_up(name, resume=False, stop_at=None, probe=False, arm="C", model=None, compare_at=None, seed=42, **changes):
        order = G.prompt_order(pool, seed, 4)
        cfg = G.run_config(arm, seed, 4, order, {"sampling": sampling})
        checkpoint = G.open_run(Path(name), cfg, resume)
        rows = [{"prompt": pool[i]["prompt"], "prompt_id": i, "gold_id": pool[i]["gold"], "family": pool[i]["family"]}
                for i in order]
        return G.make_trainer(model or new_model(), tiny.tokenizer(), rows, reward_functions("ontology", tiny.GRAPHS),
                              tiny.GRAPHS, Path(name), cfg, checkpoint, stop_at, probe, compare_at,
                              **(CPU | changes)), checkpoint

    def failure(trainer):
        try:
            trainer.train()
        except (RuntimeError, G.StopAndAsk) as e:
            return str(e)

    def gradient(model, loss):
        model.zero_grad(set_to_none=True)
        loss.backward()
        out = torch.cat([p.grad.float().flatten() for p in model.parameters() if p.grad is not None])
        model.zero_grad(set_to_none=True)
        return out

    def by_hand(model, x):
        """Dr. GRPO: the loss of each token is minus the advantage times new over old probability, then divided by the
        fixed length limit and the number of answers in a step."""
        ids, mask = (torch.cat([x[f"prompt_{k}"], x[f"completion_{k}"]], 1) for k in ("ids", "mask"))
        said = x["completion_ids"]
        logits = model(input_ids=ids, attention_mask=mask).logits[:, -said.shape[1] - 1 : -1].float()
        logp = (logits / sampling["temperature"]).log_softmax(-1).gather(-1, said[..., None])[..., 0]
        return -(x["advantages"][:, None] * (logp - logp.detach()).exp() * x["completion_mask"]).sum() / 1024 / 48

    straight, _ = set_up("straight")
    straight.train()
    asked = sorted(tiny.Engine.made[-1].sampling)
    set_up("resumed", stop_at=2)[0].train()
    resumed, checkpoint = set_up("resumed", resume=True)
    resumed.train(resume_from_checkpoint=str(checkpoint))
    logs = [[{k: v for k, v in r.items() if k not in ("clock", "raw", "seconds", "library")}
             for r in G.read_jsonl(Path(n) / "metrics.jsonl")] for n in ("straight", "resumed")]
    last = "checkpoints/checkpoint-4"

    tiny.Engine.restless = True  # the resume test of the GPU checks, with an engine that does not repeat itself
    smoke, again = "smoke/h/", {"seed": G.SMOKE_SEED, "replay": Path("smoke/h/straight/replay.jsonl")}
    set_up(smoke + "straight", seed=G.SMOKE_SEED, save_answers=True)[0].train()
    set_up(smoke + "repeat", **again)[0].train()
    replayed = [r["replayed"] for r in G.read_jsonl(Path(smoke + "repeat/metrics.jsonl"))]
    tiny.Engine.restless = False
    replay = {"distance": G.adapter_distance(*(Path(smoke) / n / last for n in ("straight", "repeat"))),
              "gaps": [r["engine_gap"] for r in replayed], "own": [r["own_answers_equal"] for r in replayed]}

    model = new_model()  # as on the GPU: the trainers of all arms, then the probe, on one model and one engine
    part_1 = {arm: G.beta_problems(set_up(f"arm_{arm}", arm=arm, model=model)[0]) for arm in G.ARMS}
    probe, _ = set_up("probe", probe=True, model=model)
    try:
        probe.train()
    except G.ProbeDone:
        pass

    gaps, plain = [], set_up("formula", vllm_importance_sampling_correction=False)[0]
    inner = plain.compute_loss

    def spy(model, x, *a, **k):
        if len(gaps) < 5 and bool(x["advantages"].any()):
            theirs, mine = gradient(model, inner(model, x, *a, **k)), gradient(model, by_hand(model, x))
            gaps.append(float((theirs - mine).norm() / mine.norm()))
        return inner(model, x, *a, **k)

    plain.compute_loss = spy
    plain.train()
    rows = G.read_jsonl(Path("formula/metrics.jsonl"))
    engine = {}
    for stale in (False, True):
        tiny.Engine.stale = stale
        trainer = set_up(f"engine_{stale}", compare_at=4, learning_rate=2e-3)[0]  # bf16 hides smaller changes here
        trainer.train()
        engine["stale" if stale else "good"] = G.engine_report(trainer)
    tiny.Engine.stale = False
    beta_on, float16 = set_up("beta")[0], set_up("float16")[0]
    beta_on.beta = 0.02
    float16._autocast_enabled, float16._autocast_dtype = True, torch.float16  # what Unsloth falls back to
    print(json.dumps({
        "trainer": " ".join(c.__name__ for c in type(straight).__mro__), "precision": str(straight._autocast_dtype),
        "sampling": asked,
        "loss_gaps": [abs(r["loss"] / r["loss_by_hand"] - 1) for r in rows], "gradient_gaps": gaps,
        "resumed_equals_straight": logs[0] == logs[1] and G.adapter_distance(Path("straight") / last,
                                                                             Path("resumed") / last) == 0,
        "loaded_exactly": resumed.loaded_exactly, "part_1": part_1, "probe": probe.found, "beta_on": failure(beta_on),
        "engine": engine, "replay": replay,
        "saved_stops": [[s["run"], s["kind"], s["step"]] for s in G.read_jsonl(Path("beta/stops.jsonl"))],
        "float16": failure(float16)}))


if __name__ == "__main__":
    main()
