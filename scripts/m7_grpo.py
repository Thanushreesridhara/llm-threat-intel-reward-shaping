# ruff: noqa: E501
"""The GRPO runs of M7 (reports/M7_plan.md): the GPU checks before training, the runs, and their answers on Dev-Select.

  bash scripts/m7_smoke.sh D98                  the GPU checks and the timing run: every leg below, then the verdict
  m7_grpo.py smoke LEG --go D98                 one leg: beta0, straight, repeat, resumed, base or timing
  m7_grpo.py verdict                            reads the legs and writes the result; no GPU
  m7_grpo.py seeds                              fixes the number of seeds from the timing run, once; no GPU
  m7_grpo.py train --arm C --seed 42 --go D99   one run in outputs/m7/runs/C_42; --resume continues it after a crash
  m7_grpo.py devselect --arm C --seed 42 --go D99    Dev-Select answers of the kept checkpoints of a finished run
  m7_grpo.py devselect --model-a --go D99            Dev-Select answers of Model A, for scripts/m7_moved.py

scripts/m7_all.py calls all of this in the planned order. Arms: Bp (B'), C, R, Bpp (B''), C1, C2. Nothing starts on the GPU without a
committed owner decision with the words in GO_SMOKE or GO_TRAIN, with changed code, without the frozen prompts (scripts/m7_pool.py), or
while something else uses the GPU. A run also needs the GPU checks passed for the same code, settings and prompts, the committed number
of seeds, and the runs that the plan puts first.
Outputs hold answers and prompt IDs, so they stay under outputs/ (not committed). No command prints an accuracy.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
CLEAN = dict(os.environ)  # for the evaluation, which runs in its own process with its own settings

from ctirl.train import grpo as G  # noqa: E402, N812

FOREIGN = G.foreign_switches(CLEAN)
os.environ.update(G.SETTINGS["env"])  # before unsloth is imported
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
if shutil.which("cc") is None:
    os.environ.setdefault("CC", str(HERE / "zig-cc"))

import m7_pool as P  # noqa: E402, N812

ROOT = HERE.parent
OUT = ROOT / "outputs/m7"
SEEDS = "data/manifests/m7_seeds.json"
GO_SMOKE = "go for the M7 smoke test and timing run"
GO_TRAIN = "go for the M7 GRPO runs"
ALL_SEEDS = (42, 1337, 80085, 7, 2024, 11, 101, 555, 3407, 9001)
MAIN = ("Bp", "C", "R")
HOURS_FOR_TEN, MAX_USED_MIB = 5.0, 2500
SMOKE_SEED = 990001  # not a training seed
LEGS = {  # leg: arm, steps of the schedule, last step, checkpoint every
    "straight": ("C", 20, 20, 10), "repeat": ("C", 20, 10, 10), "resumed": ("C", 20, 20, 10),
    "base": ("C1", 3, 3, 3), "timing": ("C", 500, 45, 25),
}
WARM_UP = 5  # steps at the start of the timing run that do not count
MIN_FORMAT, MAX_LOGP_GAP = 0.90, 0.05  # does the engine use Model A? The gap was 0.013 to 0.021 in the 56 steps of M1


class Vram(threading.Thread):
    """Device-wide use through NVML, desktop included."""

    def __init__(self):
        super().__init__(daemon=True)
        import pynvml

        pynvml.nvmlInit()
        self.read = lambda h=pynvml.nvmlDeviceGetHandleByIndex(0): pynvml.nvmlDeviceGetMemoryInfo(h).used // 1024**2
        self.start_mib = self.peak = self.read()

    def run(self):
        while True:
            self.peak = max(self.peak, self.read())
            time.sleep(0.2)


def free_gpu(wait: int = 20) -> Vram:
    """One job at a time. A process that has just ended can take a moment to give its memory back."""
    while (vram := Vram()).start_mib > MAX_USED_MIB:
        if wait <= 0:
            raise SystemExit(f"ABORT: {vram.start_mib} MiB of GPU memory is in use already; one job at a time")
        wait -= 1
        time.sleep(1)
    return vram


# --- what must hold before a start ------------------------------------------------------------------------------------


def changed(*paths: str) -> list[str]:
    """Files that differ from the last commit. Without a lock, so that it never gets in the way of a commit from another window."""
    command = ["git", "--no-optional-locks", "status", "--porcelain", "--", *paths]
    return [x[3:] for x in subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()]


def why_not_start(go: str | None, words: str) -> str | None:
    if not P.approved(go, words, ROOT):
        return f"needs --go with a committed owner decision that says '{words}'"
    if changed("src", "uv.lock", "scripts/m7_grpo.py", *P.RULES):
        return "the code is not committed"
    if FOREIGN:
        return f"these environment variables change how the libraries train: {', '.join(FOREIGN)}"
    return None


def load() -> tuple:
    """Kept prompts, the file of R, the manifest and the graphs. Model A has to be the model that made the rollouts."""
    from run_eval import adapter_info, pinned_graphs

    graphs = pinned_graphs()
    items, control, manifest = P.load(graphs, ROOT)
    if adapter_info(ROOT / manifest["source"]["model_a"])["adapter_sha256"] != manifest["source"]["adapter_sha256"]:
        raise SystemExit("ABORT: Model A is not the adapter that made the rollouts")
    return items, control, manifest, graphs


def inputs(manifest: dict) -> dict:
    """The same for every arm; the file of R is named for all, so that all arms of a seed have one settings hash. The sampling is the one
    setting that Model A's rollouts, this training and every arm share."""
    return {"prompts": manifest["ids_sha256"], "control_r": manifest["files_sha256"][P.CONTROL], "model_a": manifest["source"]["adapter_sha256"],
            "sampling": P.open_pools.GRPO_SAMPLING}


def smoke_folder(manifest: dict) -> Path:
    """One folder per state of code, settings, packages and prompts: after any change the GPU checks start again."""
    return OUT / "smoke" / G.sha([G.code_hash(ROOT), G.SETTINGS, G.versions(), inputs(manifest)])[:12]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def passed(manifest: dict) -> bool:
    """Have the GPU checks passed for this code, these settings, packages and prompts?"""
    return bool(read_json(smoke_folder(manifest) / "result.json").get("passed"))


def decided_seeds() -> list[int] | None:
    """The seeds of the committed file, or None if there is none or it was changed."""
    text = P.committed(SEEDS, ROOT)
    return json.loads(text)["seeds"] if text is not None and (ROOT / SEEDS).exists() and (ROOT / SEEDS).read_text() == text else None


def all_runs(manifest: dict, seeds: list[int]) -> list[tuple[str, int]]:
    """Every planned run (arm, seed) in the order of section 4 of the plan: one seed after the other, then C1 and C2."""
    arms = (*MAIN, "Bpp") if manifest["shallow"]["runs"] else MAIN
    return [(arm, seed) for seed in seeds for arm in arms] + [("C1", seeds[0]), ("C2", seeds[0])]


def other_code() -> list[str]:
    """Runs that were started with other code than the present one. The arms can be compared only if all of them train with the same."""
    now = G.code_hash(ROOT)
    return sorted(p.parent.name for p in OUT.glob("runs/*/config.json") if read_json(p).get("code") != now)


def why_not_train(arm: str, seed: int, manifest: dict) -> str | None:
    """The order and the stop rules of section 4 of the plan."""
    if other := other_code():
        return f"these runs were started with other code, so the arms could not be compared: {', '.join(other)}. Stop and ask"
    if not passed(manifest):
        return "the GPU checks have not passed for this code, these settings and these prompts (scripts/m7_smoke.sh)"
    if (seeds := decided_seeds()) is None:
        return f"the number of seeds is not decided and committed ({SEEDS})"
    if arm == "Bpp" and not manifest["shallow"]["runs"]:
        return f"B'' does not run: its advantages correlate with those of C at {manifest['shallow']['correlation_with_c']}"
    runs, last = all_runs(manifest, seeds), ("C1", "C2")
    if (arm, seed) not in runs:
        return f"seed {seed} is not planned for arm {arm}"
    before = [(a, s) for a, s in runs if a not in last and (arm in last or seeds.index(s) < seeds.index(seed))]
    if missing := [f"{a}_{s}" for a, s in before if not G.finished(OUT / f"runs/{a}_{s}")]:
        return f"these runs come first: {', '.join(missing)}"
    if before and not any(read_json(OUT / "moved.json").get("moved", {}).values()):
        return "the check after seed 42 is missing, or no arm has moved: stop and ask (scripts/m7_moved.py)"
    return None


# --- one run ----------------------------------------------------------------------------------------------------------


def config(arm: str, seed: int, steps: int, data: tuple) -> tuple[dict, list[str]]:
    items, _, manifest, _ = data
    order = G.prompt_order([i["id"] for i in items], seed, steps)
    return G.run_config(arm, seed, steps, order, inputs(manifest)) | {"code": G.code_hash(ROOT)}, order


def rows_of(order: list[str], items: list[dict], tokenizer) -> list[dict]:
    """The prompts as the evaluation and SFT write them. The trainer's tokenizer has to read them as the pinned one does."""
    known, pinned = {i["id"]: i for i in items}, P.tokenizer()
    texts = {k: P.templated(pinned, known[k]["prompt"]) for k in dict.fromkeys(order)}
    pinned_ids, ids = (t(list(texts.values()), add_special_tokens=False)["input_ids"] for t in (pinned, tokenizer))
    if pinned_ids != ids:
        raise RuntimeError("the trainer's tokenizer reads the prompts differently from the pinned one")
    return [{"prompt": texts[k], "prompt_id": k, "gold_id": known[k]["gold"], "family": known[k]["family"]} for k in order]


def build(cfg: dict, order: list[str], data: tuple, model, tokenizer, out: Path, **k):
    items, control, _, graphs = data
    return G.make_trainer(model, tokenizer, rows_of(order, items, tokenizer), P.rewards_of(cfg["arm"], graphs, control, cfg["seed"]), graphs, out, cfg, **k)


def model_a(data: tuple) -> Path:
    return ROOT / data[2]["source"]["model_a"]


def run(arm: str, seed: int, steps: int, out: Path, data: tuple, resume: bool = False, stop_at: int | None = None, **overrides) -> dict:
    vram = free_gpu()
    cfg, order = config(arm, seed, steps, data)
    checkpoint = G.open_run(out, cfg | {"overrides": overrides}, resume)
    vram.start()
    model, tokenizer = G.load_model(model_a(data) if cfg["start"] == "model_a" else None, seed)
    import torch

    trainer = build(cfg, order, data, model, tokenizer, out, checkpoint=checkpoint, stop_at=stop_at, **overrides)
    torch.cuda.reset_peak_memory_stats()
    began = time.time()
    trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    record = G.close_run(out, cfg, trainer, checkpoint, {
        "train_seconds": round(time.time() - began, 1), "gpu_start_mib": vram.start_mib, "gpu_peak_device_mib": vram.peak,
        "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() // 1024**2, "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() // 1024**2})
    print("RUN " + json.dumps(record), flush=True)
    return record


def train(a) -> int:
    if reason := why_not_start(a.go, GO_TRAIN):
        print(f"ABORT: {reason}")
        return 1
    data = load()
    if reason := why_not_train(a.arm, a.seed, data[2]):
        print(f"ABORT: {reason}")
        return 1
    record = run(a.arm, a.seed, (G.COMMON | G.ARMS[a.arm])["steps"], OUT / f"runs/{a.arm}_{a.seed}", data, a.resume)
    if not record["finite_weights"]:
        print(f"DIVERGED at step {record['step']}: the weights are no longer finite numbers. The run is finished and counts, with all answers wrong (section 4 of the plan)")
    return 0


# --- GPU checks -------------------------------------------------------------------------------------------------------


def beta0(out: Path, data: tuple) -> None:
    """Parts 1 and 2 of the beta-0 test on the real model. Part 3 is read from the logs of the other legs."""
    free_gpu()
    model, tokenizer = G.load_model(model_a(data), SMOKE_SEED)
    part_1 = {}
    for arm, own in G.ARMS.items():
        cfg, order = config(arm, SMOKE_SEED, (G.COMMON | own)["steps"], data)
        part_1[arm] = G.beta_problems(build(cfg, order, data, model, tokenizer, out / arm))
    cfg, order = config("C", SMOKE_SEED, 1, data)
    probe = build(cfg, order, data, model, tokenizer, out, probe=True)
    try:
        probe.train()
    except G.ProbeDone:
        (out / "beta0.json").write_text(json.dumps({"part_1": part_1, "part_2": probe.found}, indent=1) + "\n")
        return
    raise SystemExit("ABORT: no answer of the first step carries a signal, so part 2 could not be tested")


def smoke(a) -> int:
    if reason := why_not_start(a.go, GO_SMOKE):
        print(f"ABORT: {reason}")
        return 1
    data = load()
    folder = smoke_folder(data[2])
    out = folder / a.leg
    if (out / "done").exists():
        print(f"SKIP {a.leg}: done already")
        return 0
    if a.leg == "resumed" and not (folder / "straight/done").exists():
        print("ABORT: the leg 'straight' comes first")
        return 1
    if out.exists():  # a leg that broke off starts again; its files are kept
        out.rename(folder / f"{a.leg}.broken-{int(time.time())}")
    out.mkdir(parents=True)
    if a.leg == "beta0":
        beta0(out, data)
    else:
        arm, steps, last, save = LEGS[a.leg]
        if a.leg == "resumed":
            for name in ("config.json", "metrics.jsonl", "answers.jsonl"):
                shutil.copy2(folder / "straight" / name, out / name)
            half = f"checkpoints/checkpoint-{LEGS['repeat'][2]}"
            shutil.copytree(folder / "straight" / half, out / half)
        run(arm, SMOKE_SEED, steps, out, data, resume=a.leg == "resumed", stop_at=last, save_steps=save)
    (out / "done").touch()
    print(f"DONE {a.leg}")
    return 0


def judge(folder: Path, start: Path) -> dict:
    """Every check of the GPU test, from the files of the legs."""
    legs = {n: G.read_jsonl(folder / n / "metrics.jsonl") for n in LEGS}
    ends = {n: G.read_jsonl(folder / n / "runs.jsonl")[-1] for n in LEGS}
    beta, last = read_json(folder / "beta0/beta0.json"), LEGS["straight"][2]
    resume = G.resume_report(start, folder / "straight", folder / "repeat", folder / "resumed", LEGS["repeat"][2], last)
    logged = [r for rows in legs.values() for r in rows]
    trained = [r for n in ("straight", "timing") for r in legs[n]]
    gaps = [r["library"]["sampling/sampling_logp_difference/mean"] for r in logged]
    part_2 = beta["part_2"]
    checks = {
        "beta 0, part 1: no arm has beta, a reference model or a reference copy": beta["part_1"].keys() == G.ARMS.keys() and not any(beta["part_1"].values()),
        "beta 0, part 2: wrong reference values change nothing": part_2["same_with_beta_0"],
        "beta 0, part 2: they do with beta 0.02": part_2["changes_with_test_beta"] and part_2["reference_passes"] > 0,
        "beta 0, part 3: no KL value and no reference pass in any logged step": len(legs["straight"]) == last and not any(r["kl"] or r["reference_passes"] for r in logged),
        "exact resume": resume["passed"],
        f"the engine uses Model A: valid format in step 1 at least {MIN_FORMAT:.0%}": min(legs[n][0]["format_valid"] for n in ("straight", "timing")) >= MIN_FORMAT,
        f"the engine has the trainer's weights: log-probabilities at most {MAX_LOGP_GAP} apart on average": max(gaps) <= MAX_LOGP_GAP,
        "every leg reached its last step with finite weights": all(e["step"] == LEGS[n][2] and e["finite_weights"] for n, e in ends.items()),
        "no gold ID was missing": not any(r["missing_gold"] for r in logged),
    }
    seconds = G.mean_step_seconds(legs["timing"], WARM_UP)
    return {"passed": all(checks.values()), "checks": checks, "beta_0": beta, "resume": resume, "logp_gap": max(gaps),
            "timing": {"arm": LEGS["timing"][0], "steps": len(legs["timing"]) - WARM_UP, "mean_step_seconds": seconds, "hours_500_steps": 500 * seconds / 3600,
                       "c1_step_seconds": [r["seconds"] for r in legs["base"]], "tokens_per_answer": sum(r["tokens"] for r in trained) / len(trained)},
            "peak_device_mib": {n: e["gpu_peak_device_mib"] for n, e in ends.items()},
            "loss_against_hand": [[r["loss"], r["loss_by_hand"]] for r in legs["straight"]]}


def verdict(a) -> int:
    data = load()
    folder = smoke_folder(data[2])
    if missing := [n for n in ("beta0", *LEGS) if not (folder / n / "done").exists()]:
        print(f"ABORT: these legs are not done for this code, these settings and these prompts: {', '.join(missing)}")
        return 1
    result = judge(folder, model_a(data)) | {"code": G.code_hash(ROOT), "inputs": inputs(data[2])}
    (folder / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    for name, ok in result["checks"].items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    for name, ok in result["resume"]["checks"].items():
        print(f"      {'ok  ' if ok else 'FAIL'}  resume: {name}")
    t = result["timing"]
    print(f"resume: weights {100 * result['resume']['weights_gap']:.1f}% of the distance trained apart, two equal runs {100 * result['resume']['weights_gap_of_equal_runs']:.1f}%")
    print(f"timing: {t['mean_step_seconds']:.1f} s per step over {t['steps']} steps, {t['tokens_per_answer']:.0f} tokens per answer, so 500 steps take {t['hours_500_steps']:.2f} h; "
          f"steps from the base model: {', '.join(f'{s:.0f}' for s in t['c1_step_seconds'])} s")
    print(f"peak GPU memory: {max(result['peak_device_mib'].values())} MiB")
    print("GPU CHECKS " + ("PASSED" if result["passed"] else "FAILED: no run may start") + f" ({folder.relative_to(ROOT)}/result.json)")
    return 0 if result["passed"] else 1


def seeds(a) -> int:
    """Section 2 of the plan: ten seeds if a 500-step run takes 5 hours or less, else the first five. Decided once."""
    if (ROOT / SEEDS).exists():
        print(f"ABORT: {SEEDS} exists; the number of seeds is decided once")
        return 1
    result = read_json(smoke_folder(load()[2]) / "result.json")
    if not result.get("passed"):
        print("ABORT: the GPU checks have not passed for this code, these settings and these prompts")
        return 1
    hours = result["timing"]["hours_500_steps"]
    chosen = list(ALL_SEEDS if hours <= HOURS_FOR_TEN else ALL_SEEDS[:5])
    record = {"rule": f"{len(ALL_SEEDS)} seeds if 500 steps take {HOURS_FOR_TEN:g} hours or less, else the first 5 (D91)", "mean_step_seconds": result["timing"]["mean_step_seconds"],
              "timed_steps": result["timing"]["steps"], "hours_500_steps": hours, "seeds": chosen}
    (ROOT / SEEDS).write_text(json.dumps(record, indent=1) + "\n")
    print(f"500 steps take {hours:.2f} h: {len(chosen)} seeds. Commit {SEEDS} before seed 42")
    return 0


# --- Dev-Select -------------------------------------------------------------------------------------------------------


def finite(folder: Path) -> bool:
    from safetensors.torch import load_file

    return all(bool(t.isfinite().all()) for t in load_file(str(folder / "adapter_model.safetensors")).values())


def evaluate(command: list[str], log: Path) -> bool:
    """scripts/run_eval.py as it is, in its own process. Its lines with scores are not shown and not logged."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as f, subprocess.Popen(command, cwd=ROOT, env=CLEAN, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
        for line in process.stdout:
            if not line.startswith(("TASK ", "TYPES ")):
                f.write(line)
                f.flush()
    return process.returncode == 0


def devselect(a) -> int:
    from run_eval import pool_summary

    if reason := why_not_start(a.go, GO_TRAIN):
        print(f"ABORT: {reason}")
        return 1
    if a.model_a:  # ten answers: five of them play the part of a second sample
        jobs, name = [(model_a((None, None, P.load_manifest(ROOT))), OUT / "devselect/model_a", 10)], "model_a"
    else:
        name = f"{a.arm}_{a.seed}"
        run_folder = OUT / f"runs/{name}"
        if not G.finished(run_folder):
            print(f"ABORT: {name} is not finished")
            return 1
        jobs = [(p, run_folder / f"devselect/{p.name}", 5) for p in sorted((run_folder / "adapters").glob("step-*")) if not p.name.endswith(".partial")]
    rows = []
    for adapter, out, samples in jobs:
        if not finite(adapter):
            rows.append({"checkpoint": adapter.name, "finite_weights": False})
            continue
        if not (out / "dev-select.jsonl").exists():
            free_gpu()
            log = ROOT / f"logs/m7_devselect_{name}_{adapter.name}.log"
            command = [sys.executable, "-u", str(HERE / "run_eval.py"), "--system", "adapter", "--adapter", str(adapter), "--tasks", "dev-select", "--samples", str(samples), "--chunk", "250", "--out", str(out)]
            if not evaluate(command, log):
                print(f"FAIL {name} {adapter.name} (see {log.relative_to(ROOT)})")
                return 1
        rows.append({"checkpoint": adapter.name, "finite_weights": True, "adapter_sha256": read_json(out / "config.json")["adapter"]["adapter_sha256"], **pool_summary(G.read_jsonl(out / "dev-select.jsonl"))})
        print(f"DONE {name} {adapter.name}", flush=True)
    if not a.model_a:
        (run_folder / "devselect.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    one = {name: sub.add_parser(name) for name in ("smoke", "verdict", "seeds", "train", "devselect")}
    one["smoke"].add_argument("leg", choices=["beta0", *LEGS])
    for name in ("smoke", "train", "devselect"):
        one[name].add_argument("--go", metavar="DECISION")
    for name in ("train", "devselect"):
        one[name].add_argument("--arm", choices=list(G.ARMS), required=name == "train")
        one[name].add_argument("--seed", type=int, required=name == "train")
    one["train"].add_argument("--resume", action="store_true")
    one["devselect"].add_argument("--model-a", action="store_true")
    a = p.parse_args(argv)
    if a.command == "devselect" and a.model_a == (a.arm is not None and a.seed is not None):
        p.error("devselect needs --arm and --seed, or --model-a")
    return {"smoke": smoke, "verdict": verdict, "seeds": seeds, "train": train, "devselect": devselect}[a.command](a)


if __name__ == "__main__":
    sys.exit(main())
