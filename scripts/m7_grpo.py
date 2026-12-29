# ruff: noqa: E501
"""The GRPO runs of M7 (reports/M7_plan.md): the GPU checks before training, the runs, and their answers on Dev-Select.

  bash scripts/m7_smoke.sh DNN                  the GPU checks and the timing run: every leg below, then the verdict
  m7_grpo.py smoke LEG --go DNN                 one leg: beta0, straight, repeat, resumed, engine, base or timing
  m7_grpo.py verdict                            reads the legs and writes the result; no GPU
  m7_grpo.py seeds                              fixes the number of seeds from the timing run, once; no GPU
  m7_grpo.py train --arm C --seed 42 --go DNN   one run in outputs/m7/runs/C_42; --resume continues it after a crash
  m7_grpo.py devselect --arm C --seed 42 --go DNN    Dev-Select answers of the kept checkpoints of a finished run
  m7_grpo.py devselect --model-a --go DNN            Dev-Select answers of Model A, for scripts/m7_moved.py

scripts/m7_all.py calls all of this in the planned order. Arms: Bp (B'), C, R, Bpp (B''), C1, C2. Nothing starts on the GPU without the
owner's approval for GO_SMOKE or GO_TRAIN (standing() in scripts/m7_pool.py has the form), with changed code, without the frozen prompts
(scripts/m7_pool.py), or while something else uses the GPU. A run also needs the GPU checks passed for the same code, settings and prompts,
the committed number of seeds, and every step that order() puts first. All this holds in the same way for a step that is started by hand.
Exit code 0: done. 3: stop and ask the owner. 1: refused or failed.
A stop for the log-probability gap or for a KL error is kept in outputs/m7/stops.jsonl. Nothing here starts again, the GPU checks included,
before a row of the owner names its run and its step. The logs of the runs are compared with that file. The same holds for weights that
are not finite and for runs under other conditions (code, packages, settings, inputs). A row STOP M7 blocks everything until RESUME M7.
open_questions() has them all, and every report lists what the owner has let pass (let_pass()).
Outputs hold answers and prompt IDs, so they stay under outputs/ (not committed). No command prints an accuracy.
"""

import argparse
import contextlib
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
CLEAN = dict(os.environ)  # for the evaluation, which runs in its own process with its own settings

from ctirl.eval.stats import paired_bootstrap  # noqa: E402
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
SEEDS, STOPS = "data/manifests/m7_seeds.json", "stops.jsonl"
GO_SMOKE = "go for the M7 smoke test and timing run"
GO_TRAIN = "go for the M7 GRPO runs"
GO_ON = "go on with M7 after weights that are not finite in {}"  # the name of a run, for example C_42
GO_ON_STOP = "go on with M7 after the {} stop in {} at step {}"  # kind, run or GPU check, step; from the second time on also ", time 2"
GO_ON_CHANGED = "go on with M7 with changed conditions {} to {}, because "  # old and new hash; then the reason, in plain words
NO_REASON = re.compile(r"[<>?]|\b(?:if|unless|until|provided|pending|tbd|todo|not (?:yet|approved))\b", re.IGNORECASE)  # sets a condition, asks or is a placeholder
STOP_AND_ASK, ASK = "STOP AND ASK: ", 3
ALL_SEEDS = (42, 1337, 80085, 7, 2024, 11, 101, 555, 3407, 9001)
MAIN = ("Bp", "C", "R")
HOURS_FOR_TEN, MAX_USED_MIB = 5.0, 2500
SMOKE_SEED = G.SMOKE_SEED
LEGS = {  # leg: arm, steps of the schedule, last step, checkpoint every
    "straight": ("C", 20, 20, 10), "repeat": ("C", 20, 10, 10), "resumed": ("C", 20, 20, 10),
    "engine": ("C", 10, 10, 10), "base": ("C1", 3, 3, 3), "timing": ("C", 500, 45, 25),
}
ENGINE_RATE = 2e-4  # learning rate of the leg 'engine', that of SFT. After a few steps at 1e-5 the new weights and the old ones give log-probabilities that differ less than rounding does
MAX_LOSS_GAP = 0.02  # loss against the one worked out by hand, as a share of its size without the signs of the advantages
WARM_UP = 5  # steps at the start of the timing run that do not count
MIN_FORMAT = 0.90  # does the engine use Model A?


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


def refuse(reason: str) -> int:
    ask = reason.startswith(STOP_AND_ASK)
    print(reason if ask else f"ABORT: {reason}")
    return ASK if ask else 1


def not_committed() -> str | None:
    files = P.changed(root=ROOT)
    return f"the code is not committed: {', '.join(files)}" if files else None


def why_not_start(go: str | None, words: str) -> str | None:
    if reason := P.stopped(ROOT) or P.taken_back(go, words, ROOT):
        return STOP_AND_ASK + reason
    if not P.approved(go, words, ROOT):
        return f"needs --go with a committed owner decision in exactly this form: {P.row_of_approval(words)}"
    if reason := not_committed():
        return reason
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
    return {"prompts": manifest["ids_sha256"], "prompt_texts": manifest["source"]["texts_sha256"], "control_r": manifest["files_sha256"][P.CONTROL], "model_a": manifest["source"]["adapter_sha256"],
            "sampling": P.open_pools.GRPO_SAMPLING}


def flat(cfg: dict) -> dict:
    """The conditions in config.json of a run, or in one entry of its `earlier`, one name for each thing that can differ."""
    parts = {k: cfg.get(k) for k in ("code", "versions", "settings")} | (cfg.get("inputs") or {}) | {"overrides": cfg.get("overrides") or {}}
    return json.loads(json.dumps(parts))


def present(manifest: dict) -> dict:
    return flat({"code": G.code_hash(ROOT), "versions": G.versions(), "settings": G.SETTINGS, "inputs": inputs(manifest)})


def digest(conditions: dict) -> str:
    """The short hash by which an owner's row names them."""
    return G.sha(conditions)[:12]


def smoke_folder(manifest: dict) -> Path:
    """One folder per state of code, settings, packages and prompts: after any change the GPU checks start again."""
    return OUT / "smoke" / digest(present(manifest))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def passed(manifest: dict) -> bool:
    """Have the GPU checks passed for this code, these settings, packages and prompts?"""
    return bool(read_json(smoke_folder(manifest) / "result.json").get("passed"))


def decided_seeds() -> list[int] | None:
    """The seeds of the committed file, or None if there is none or it was changed. Only the plan's two lists are taken."""
    text = P.committed(SEEDS, ROOT)
    if text is None or not (ROOT / SEEDS).exists() or (ROOT / SEEDS).read_text() != text:
        return None
    if (found := json.loads(text)["seeds"]) not in (list(ALL_SEEDS), list(ALL_SEEDS[:5])):
        raise SystemExit(f"ABORT: {SEEDS} has other seeds than the plan: it allows the ten seeds or the first five, in their order")
    return found


def all_runs(manifest: dict, seeds: list[int]) -> list[tuple[str, int]]:
    """Every planned run (arm, seed) in the order of section 4 of the plan: one seed after the other, then C1 and C2."""
    arms = (*MAIN, "Bpp") if manifest["shallow"]["runs"] else MAIN
    return [(arm, seed) for seed in seeds for arm in arms] + [("C1", seeds[0]), ("C2", seeds[0])]


CONDITIONS = {"code": "training code", "versions": "packages", "settings": "settings", "prompts": "prompt pool", "prompt_texts": "prompt pool",
              "control_r": "credit file of R", "model_a": "Model A", "sampling": "sampling", "overrides": "settings"}


def needs(words: str) -> str:
    return f"M7 goes on only after a committed row in exactly this form: {P.row_of_approval(words)}"


def approved_change(old: str, new: str) -> tuple[str, str] | None:
    """The number and the reason of the row that lets M7 go on from the conditions `old` to `new`. A reason needs a few plain words. One
    that sets a condition, asks something or still has a placeholder is no approval."""
    start = GO_ON_CHANGED.format(old, new)
    for a in P.decisions(ROOT):
        reason = a.words.removeprefix(start)
        if a.words.startswith(start) and not a.taken_back and len(re.findall(r"[^\W\d_]{2,}", reason)) >= 3 and not NO_REASON.search(reason):
            return a.number, reason
    return None


def other_conditions(manifest: dict) -> list[dict]:
    """The runs that were made under other conditions than the present ones, from what each run saved: one entry for each old hash, with
    what differs and the owner's decision on it, if there is one. A run that went on after an approved change counts with all its parts."""
    now, found = present(manifest), {}
    new = digest(now)
    for path in sorted(OUT.glob("runs/*/config.json")):
        cfg = read_json(path)
        for part in (*cfg.get("earlier", []), cfg):
            then = flat(part)
            if wrong := [CONDITIONS.get(k, k) for k in dict.fromkeys([*now, *then]) if k not in now or k not in then or now[k] != then[k]]:
                one = found.setdefault(digest(then), {"old": digest(then), "new": new, "what": list(dict.fromkeys(wrong)), "runs": []})
                one["runs"].append(path.parent.name + (f" until step {part['until_step']}" if part is not cfg else ""))
    for old, one in found.items():
        one["decision"], one["reason"] = approved_change(old, new) or (None, None)
    return list(found.values())


def broken_weights() -> list[dict]:
    """Runs whose weights are not finite numbers, with the owner's decision to go on, if there is one."""
    return [{"run": p.parent.name, "decision": min(P.standing(GO_ON.format(p.parent.name), ROOT), default=None)}
            for p in sorted(OUT.glob("runs/*/runs.jsonl")) if any(r.get("finite_weights") is False for r in G.read_jsonl(p))]


def logged_faults() -> dict[tuple, list[str]]:
    """What the logs of the runs and of the GPU checks themselves say: {(run, kind, step): one reason for each time}. Also the rows that a
    resume has moved to metrics.redone.jsonl, and the kept folders of GPU checks that stopped."""
    found: dict = {}
    for path in sorted([*OUT.glob("runs/*/metrics*.jsonl"), *OUT.glob("smoke/*/*/metrics*.jsonl")]):
        run = re.sub(r"\.broken-\d+$", "", str(path.parent.relative_to(OUT)))
        for row in G.read_jsonl(path):
            for kind, why in G.stop_reasons(row, probe=run.endswith("/beta0")).items():  # part 2 of the beta-0 test scores a reference on purpose
                found.setdefault((run, kind, row["step"]), {})[json.dumps(row, sort_keys=True)] = why  # a crash can leave a row in two files
    return {key: list(rows.values()) for key, rows in found.items()}


def replayed_elsewhere() -> list[str]:
    """Runs and GPU checks outside the resume test with replayed answers in their log. The trainer refuses that, so there should be none."""
    found = []
    for path in sorted([*OUT.glob("runs/*/metrics*.jsonl"), *OUT.glob("smoke/*/*/metrics*.jsonl")]):
        leg = re.sub(r"\.broken-\d+$", "", path.parent.name) if path.relative_to(OUT).parts[0] == "smoke" else ""
        with contextlib.suppress(ValueError):  # a log that cannot be read is an open question already
            if leg not in ("repeat", "resumed") and any(r.get("replayed") for r in G.read_jsonl(path)):
                found.append(str(path.parent.relative_to(OUT)))
    return list(dict.fromkeys(found))


def saved_stops() -> list[dict]:
    """Every stop that a run or a GPU check has saved, also one of an earlier code, with the words that let M7 go on and the owner's
    decision, if there is one. If a run stops again at the same step, it needs a row of its own.

    A fault in the logs without a stop for the same run, kind and step counts as a stop too. So it does not help to delete or change
    the file of stops: the row has to name what the log says."""
    file, seen, found = OUT / STOPS, Counter(), []
    stops = [json.loads(line) for line in (file.read_text().splitlines() if file.exists() else [])]
    kept = Counter((s["run"], s["kind"], s["step"]) for s in stops)
    for (run, kind, step), reasons in logged_faults().items():
        missing = len(reasons) - kept[run, kind, step]
        stops += [{"run": run, "kind": kind, "step": step, "why": f"{why}. This is in the log of the run, but {STOPS} has no stop for it"} for why in reasons[:max(missing, 0)]]
    for stop in stops:
        top, *rest = Path(stop["run"]).parts  # runs/C_42 or smoke/HASH/LEG
        name = rest[0] if top == "runs" else f"GPU check {rest[1]}"
        seen[key := (stop["kind"], name, stop["step"])] += 1
        words = GO_ON_STOP.format(*key) + (f", time {seen[key]}" if seen[key] > 1 else "")
        found.append({"run": name, "step": stop["step"], "kind": stop["kind"], "why": stop["why"], "words": words, "decision": min(P.standing(words, ROOT), default=None)})
    return found


def open_questions(manifest: dict) -> list[str]:
    """Everything for which nothing in M7 goes on before the owner has decided."""
    found, source = [x for x in [P.stopped(ROOT)] if x], manifest["source"]
    try:
        found += [f"{x['run']}, step {x['step']}: {x['why']}. {needs(x['words'])}" for x in saved_stops() if not x["decision"]]
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        found.append(f"{(OUT / STOPS).relative_to(ROOT)} or the log of a run has a line that cannot be read, so it is not known where M7 stopped")
    for number, words in ((manifest.get("decision"), P.GO_FREEZE), (source.get("model_a_decision"), f"Model A is {Path(source.get('model_a', '')).parent.name}")):
        # the runs rest on these two as long as they go on. The frozen file keeps the old number, so a later row for the same words counts
        if number not in (None, "D87") and not P.standing(words, ROOT):  # D87: a clear winner, which needed no row
            found.append(P.taken_back(number, words, ROOT) or f"the row {number} no longer approves '{words}'. {needs(words)}")
    if used := replayed_elsewhere():
        found.append(f"these runs trained on replayed answers, which only the resume test may do: {', '.join(used)}")
    if other := [x for x in other_conditions(manifest) if not x["decision"]]:
        runs = "; ".join(f"{run} ({', '.join(x['what'])})" for x in other for run in x["runs"])
        rows = " and ".join(P.row_of_approval(GO_ON_CHANGED.format(x["old"], x["new"]) + "<reason>") for x in other)
        found.append(f"these runs were made under other conditions than the present ones, so the arms could not be compared: {runs}. M7 goes on only after "
                     f"a committed row in exactly this form, with a reason in plain words and without a condition: {rows}")
    found += [f"the weights are not finite numbers in {x['run']}. {needs(GO_ON.format(x['run']))}" for x in broken_weights() if not x["decision"]]
    if (OUT / "moved.json").exists() and not any(read_json(OUT / "moved.json").get("moved", {}).values()):
        found.append("no arm has moved from Model A")
    return found


def stop_and_ask(manifest: dict) -> str | None:
    """All open questions in one line."""
    return STOP_AND_ASK + " ALSO: ".join(found) if (found := open_questions(manifest)) else None


def let_pass(manifest: dict) -> dict:
    """What the owner has let pass. Every report of M7 has to list it."""
    return {"changed_conditions": [x for x in other_conditions(manifest) if x["decision"]],
            "stops": [{k: v for k, v in x.items() if k != "words"} for x in saved_stops() if x["decision"]],
            "not_finite": [x for x in broken_weights() if x["decision"]]}


def show_let_pass(found: dict) -> None:
    """One line for each entry, and nothing if there is none."""
    lines = [*(f"CHANGED CONDITIONS {x['old']} to {x['new']} ({', '.join(x['what'])}), approved in {x['decision']}, because {x['reason']}; runs from before: {', '.join(x['runs'])}"
               for x in found["changed_conditions"]),
             *(f"STOP in {x['run']}, step {x['step']}: {x['why']}; approved in {x['decision']}" for x in found["stops"]),
             *(f"WEIGHTS NOT FINITE in {x['run']}; approved in {x['decision']}" for x in found["not_finite"])]
    for line in lines:
        print(line, flush=True)


@dataclass
class Planned:
    name: str
    kind: str
    done: Callable[[], bool]
    arm: str = ""
    seed: int = 0


def order(manifest: dict, seeds: list[int]) -> list[Planned]:
    """Everything after the GPU checks, in the order of section 4 of the plan. scripts/m7_all.py runs it, and every step that is started by
    hand has to wait for the ones before it."""
    def one(arm: str, seed: int) -> list[Planned]:
        folder = OUT / f"runs/{arm}_{seed}"
        return [Planned(f"train {arm}_{seed}", "train", lambda: G.finished(folder), arm, seed),
                Planned(f"dev-select {arm}_{seed}", "devselect", (folder / "devselect.jsonl").exists, arm, seed)]

    first = [(arm, seeds[0]) for arm in MAIN]
    return [*(x for run in first for x in one(*run)),
            Planned("dev-select Model A", "model_a", (OUT / "devselect/model_a/dev-select.jsonl").exists),
            Planned("has an arm moved?", "moved", (OUT / "moved.json").exists),
            *(x for run in all_runs(manifest, seeds) if run not in first for x in one(*run)),
            Planned("go or no-go", "accept", (OUT / "accept.json").exists)]


def why_not_yet(step: str, manifest: dict) -> str | None:
    """The stop rules and the order of section 4 of the plan, for the step of this name."""
    if reason := stop_and_ask(manifest):
        return reason
    if not passed(manifest):
        return "the GPU checks have not passed for this code, these settings and these prompts (scripts/m7_smoke.sh)"
    if (seeds := decided_seeds()) is None:
        return f"the number of seeds is not decided and committed ({SEEDS})"
    steps = order(manifest, seeds)
    if step not in (names := [s.name for s in steps]):
        shallow = manifest["shallow"]
        why = "" if shallow["runs"] else f"; B'' does not run, because its advantages correlate with those of C at {shallow['correlation_with_c']}"
        return f"'{step}' is not planned{why}"
    if missing := [s.name for s in steps[: names.index(step)] if not s.done()]:
        return f"these steps come first: {', '.join(missing)}"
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
    return G.make_trainer(model, tokenizer, rows_of(order, items, tokenizer), P.rewards_of(cfg["arm"], graphs, control, cfg["seed"]), graphs, out, cfg, stops=OUT / STOPS, **k)


def model_a(data: tuple) -> Path:
    return ROOT / data[2]["source"]["model_a"]


def run(arm: str, seed: int, steps: int, out: Path, data: tuple, resume: bool = False, stop_at: int | None = None, compare_at: int | None = None, changed: bool = False,
        save_answers: bool = False, replay: Path | None = None, **overrides) -> dict:
    cfg, order = config(arm, seed, steps, data)
    if replay:
        G.refuse_replay(replay, out, cfg)
    vram = free_gpu()
    checkpoint = G.open_run(out, cfg | {"overrides": overrides}, resume, changed)
    vram.start()
    model, tokenizer = G.load_model(model_a(data) if cfg["start"] == "model_a" else None, seed)
    import torch

    trainer = build(cfg, order, data, model, tokenizer, out, checkpoint=checkpoint, stop_at=stop_at, compare_at=compare_at,
                    save_answers=save_answers, replay=replay, **overrides)
    torch.cuda.reset_peak_memory_stats()
    began = G.raw_clock()
    trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    record = G.close_run(out, cfg, trainer, checkpoint, ({"replayed": G.sha(replay.read_bytes())} if replay else {}) | {
        "train_seconds": round(G.raw_clock() - began, 1), "gpu_start_mib": vram.start_mib, "gpu_peak_device_mib": vram.peak,
        "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() // 1024**2, "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() // 1024**2})
    print("RUN " + json.dumps(record), flush=True)
    if compare_at:
        (out / "engine.json").write_text(json.dumps(G.engine_report(trainer)) + "\n")
    return record


def train(a) -> int:
    if reason := why_not_start(a.go, GO_TRAIN):
        return refuse(reason)
    data = load()
    if reason := why_not_yet(f"train {a.arm}_{a.seed}", data[2]):
        return refuse(reason)
    record = run(a.arm, a.seed, (G.COMMON | G.ARMS[a.arm])["steps"], OUT / f"runs/{a.arm}_{a.seed}", data, a.resume, changed=True)  # why_not_yet() has checked that the owner approved every change
    if not record["finite_weights"]:
        print(f"DIVERGED at step {record['step']}: the run ends here and is not repeated")
        return refuse(stop_and_ask(data[2]) or f"{STOP_AND_ASK}the weights are not finite numbers")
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
        return refuse(reason)
    data = load()
    if reason := stop_and_ask(data[2]):
        return refuse(reason)
    folder = smoke_folder(data[2])
    out = folder / a.leg
    if (out / "done").exists():
        print(f"SKIP {a.leg}: done already")
        return 0
    if a.leg in ("repeat", "resumed") and not (folder / "straight/done").exists():
        print("ABORT: the leg 'straight' comes first")
        return 1
    if out.exists():  # a leg that broke off starts again; its files are kept
        names = (folder / f"{a.leg}.broken-{n}" for n in itertools.count(int(time.time())))
        out.rename(next(p for p in names if not p.exists()))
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
        own = {"engine": {"compare_at": last, "learning_rate": ENGINE_RATE}, "straight": {"save_answers": True}, "repeat": {"replay": folder / "straight" / G.REPLAY},
               "resumed": {"replay": folder / "straight" / G.REPLAY, "compare_at": last}}.get(a.leg, {})
        run(arm, SMOKE_SEED, steps, out, data, resume=a.leg == "resumed", stop_at=last, save_steps=save, **own)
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
    gaps, limit = [g for r in logged for g in (r["library"][G.LOGP_GAP], *([r["replayed"]["engine_gap"]] if r.get("replayed") else []))], G.SETTINGS["max_logp_gap"]
    saved, replayed = G.sha((folder / "straight" / G.REPLAY).read_bytes()), {n: e.get("replayed") for n, e in ends.items()}
    after = read_json(folder / "resumed/engine.json")
    engine, answers = read_json(folder / "engine/engine.json"), G.SETTINGS["prompts_per_step"] * G.SETTINGS["group"]
    closer = paired_bootstrap(engine["start"], engine["now"]) if engine["now"] else {"ci_low": 0.0}
    loss_gaps = [abs(r["loss"] - r["loss_by_hand"]) / r["loss_size"] if r["loss_size"] else 1e6 * abs(r["loss"]) for r in logged]
    part_2 = beta["part_2"]
    checks = {
        "beta 0, part 1: no arm has beta, a reference model or a reference copy": beta["part_1"].keys() == G.ARMS.keys() and not any(beta["part_1"].values()),
        "beta 0, part 2: wrong reference values change nothing": part_2["same_with_beta_0"],
        "beta 0, part 2: they do with beta 0.02": part_2["changes_with_test_beta"] and part_2["reference_passes"] > 0,
        "beta 0, part 3: no KL value and no reference pass in any logged step": len(legs["straight"]) == last and not any(r["kl"] or r["reference_passes"] for r in logged),
        "exact resume": resume["passed"],
        f"the engine uses Model A: valid format in step 1 at least {MIN_FORMAT:.0%}": min(legs[n][0]["format_valid"] for n in ("straight", "timing")) >= MIN_FORMAT,
        f"the engine's log-probabilities are at most {limit} from the trainer's, on average in every step": all(g <= limit for g in gaps),
        "the engine follows the training: its log-probabilities match the present adapter clearly better than the starting one":
            len(engine["now"]) == answers and engine["gap_now"] <= limit and closer["ci_low"] > 0,
        f"the loss is the one worked out by hand, within {MAX_LOSS_GAP:.0%} of its size in every step": all(g <= MAX_LOSS_GAP for g in loss_gaps),
        "every leg reached its last step with finite weights": all(e["step"] == LEGS[n][2] and e["finite_weights"] for n, e in ends.items()),
        "no other part used saved answers": replayed == {n: saved if n in ("repeat", "resumed") else None for n in LEGS}
            and not any(r.get("replayed") for n in LEGS if n not in ("repeat", "resumed") for r in legs[n]),
        "no gold ID was missing": not any(r["missing_gold"] for r in logged),
    }
    seconds = G.mean_step_seconds(legs["timing"], WARM_UP)
    return {"passed": all(checks.values()), "ask": resume["ask"], "checks": checks, "beta_0": beta, "resume": resume, "engine_after_resume": {k: after.get(k) for k in ("gap_now", "gap_start", "followed", "tokens")}, "logp_gap": max(gaps),
            "engine": engine | {"closer": closer}, "loss_gap": max(loss_gaps),
            "timing": {"arm": LEGS["timing"][0], "steps": len(legs["timing"]) - WARM_UP, "mean_step_seconds": seconds, "hours_500_steps": 500 * seconds / 3600,
                       "c1_step_seconds": [r["seconds"] for r in legs["base"]], "tokens_per_answer": sum(r["tokens"] for r in trained) / len(trained)},
            "peak_device_mib": {n: e["gpu_peak_device_mib"] for n, e in ends.items()},
            "loss_against_hand": [[r["loss"], r["loss_by_hand"]] for r in legs["straight"]]}


def verdict(a) -> int:
    if reason := not_committed():
        return refuse(reason)
    data = load()
    if reason := stop_and_ask(data[2]):
        return refuse(reason)
    folder = smoke_folder(data[2])
    if missing := [n for n in ("beta0", *LEGS) if not (folder / n / "done").exists()]:
        print(f"ABORT: these legs are not done for this code, these settings and these prompts: {', '.join(missing)}")
        return 1
    result = judge(folder, model_a(data)) | {"code": G.code_hash(ROOT), "inputs": inputs(data[2]), "conditions": folder.name, "allowed_by_the_owner": let_pass(data[2])}
    (folder / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    for name, ok in result["checks"].items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    for name, ok in result["resume"]["checks"].items():
        print(f"      {'ok  ' if ok else 'FAIL'}  resume: {name}")
    t = result["timing"]
    print(f"resume: weights {100 * result['resume']['weights_gap']:.1f}% of the distance trained apart, two equal runs {100 * result['resume']['weights_gap_of_equal_runs']:.1f}%, "
          f"limit {100 * result['resume']['weights_limit']:.1f}%; both on the saved answers")
    r, x = result["resume"], result["engine_after_resume"]
    print(f"engine's own answers during the resume test: at most {max(r['engine_gap']['resumed'].values()):.4f} from the trainer after the resume; "
          f"{100 * min(r['own_answers_equal']['equal runs'].values()):.0f} to {100 * max(r['own_answers_equal']['equal runs'].values()):.0f}% of them equal to the saved ones in the repeated run")
    print(f"for information, last step of the resumed run: {x['gap_now']:.4f} from the present adapter, {x['gap_start']:.4f} from Model A; the engine has gone {100 * x['followed']:.0f}% of the way")
    e, pairs = result["engine"], result["loss_against_hand"]
    print(f"engine after {LEGS['engine'][2]} training steps: log-probabilities {e['gap_now']:.4f} from the present adapter and {e['gap_start']:.4f} from the starting one, on average over "
          f"{e['tokens']} tokens; it has gone {100 * e['followed']:.0f}% of the way; excess of the squared distance {e['closer'].get('delta', 0):.2g}, lower end {e['closer']['ci_low']:.2g}")
    print(f"loss, logged and by hand, steps 1 to {len(pairs)}: {', '.join(f'{x:.3g} {y:.3g}' for x, y in pairs)}; largest gap in any leg {100 * result['loss_gap']:.2f}% of its size")
    print(f"timing: {t['mean_step_seconds']:.1f} s per step over {t['steps']} steps, {t['tokens_per_answer']:.0f} tokens per answer, so 500 steps take {t['hours_500_steps']:.2f} h; "
          f"steps from the base model: {', '.join(f'{s:.0f}' for s in t['c1_step_seconds'])} s")
    print(f"peak GPU memory: {max(result['peak_device_mib'].values())} MiB")
    print("GPU CHECKS " + ("PASSED" if result["passed"] else "FAILED: no run may start") + f" ({folder.relative_to(ROOT)}/result.json)")
    show_let_pass(result["allowed_by_the_owner"])
    if wrong := [name for name, ok in result["checks"].items() if name.startswith("beta 0") and not ok]:
        return refuse(f"{STOP_AND_ASK}a KL error, these checks failed: {'; '.join(wrong)}")
    if result["ask"]:
        return refuse(f"{STOP_AND_ASK}two equal runs drift {100 * result['resume']['weights_gap_of_equal_runs']:.0f}% of the distance trained apart, the limit is {100 * G.MAX_DRIFT:.0f}%. "
                      "The resume test cannot tell a wrong resume from this")
    return 0 if result["passed"] else 1


def seeds(a) -> int:
    """Section 2 of the plan: ten seeds if a 500-step run takes 5 hours or less, else the first five. Decided once."""
    if reason := not_committed():
        return refuse(reason)
    manifest = load()[2]
    if reason := stop_and_ask(manifest):
        return refuse(reason)
    if (ROOT / SEEDS).exists():
        return refuse(f"{SEEDS} exists; the number of seeds is decided once")
    result = read_json(smoke_folder(manifest) / "result.json")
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

    manifest = P.load_manifest(ROOT)
    if reason := why_not_start(a.go, GO_TRAIN) or why_not_yet(f"dev-select {'Model A' if a.model_a else f'{a.arm}_{a.seed}'}", manifest):
        return refuse(reason)
    if a.model_a:  # ten answers: five of them play the part of a second sample
        jobs, name = [(model_a((None, None, manifest)), OUT / "devselect/model_a", 10)], "model_a"
    else:
        name = f"{a.arm}_{a.seed}"
        run_folder = OUT / f"runs/{name}"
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
    try:
        return {"smoke": smoke, "verdict": verdict, "seeds": seeds, "train": train, "devselect": devselect}[a.command](a)
    except G.StopAndAsk as e:  # a saved stop names the row that it needs
        return refuse(stop_and_ask(P.load_manifest(ROOT)) or f"{STOP_AND_ASK}{e}")


if __name__ == "__main__":
    sys.exit(main())
