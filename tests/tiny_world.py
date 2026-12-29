"""M7 in small on the CPU: a scratch repository with owner decisions, Model A and a frozen pool of 40 made-up prompts.

The model is tiny. The vLLM engine, the GPU meter and the evaluation script are stand-ins; everything else is the real code.
"""
# ruff: noqa: E501

import contextlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # before torch: another job may be using the GPU

import pytest
import tiny_grpo as tiny
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import m7_grpo as X  # noqa: E402, N812
import m7_moved as V  # noqa: E402, N812

G, P = X.G, X.P
torch.set_num_threads(2)
ITEMS = tiny.items(40)
LEGS = {"straight": ("C", 4, 4, 2), "repeat": ("C", 4, 2, 2), "resumed": ("C", 4, 4, 2), "engine": ("C", 3, 3, 3), "base": ("C1", 1, 1, 1),
        "timing": ("C", 500, 7, 25)}
EVALUATION = f'''
import sys
from pathlib import Path
sys.path[:0] = [{str(ROOT / "tests")!r}, {str(ROOT / "scripts")!r}]
import tiny_grpo as tiny
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
assert (a["--system"], a["--tasks"]) == ("adapter", "dev-select")
tiny.evaluate(Path(a["--adapter"]), Path(a["--out"]), a["--tasks"], int(a["--samples"]))
print("CHUNK dev-select")
print('TASK {{"score_4096": 0.123}}')
print('TYPES dev-select {{"exact": 0.123}}')
'''


def git(root: Path, *args: str) -> None:
    command = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args]
    subprocess.run(command, cwd=root, check=True, capture_output=True)


def commit(root: Path, *files: str) -> None:
    git(root, "add", *files)
    git(root, "commit", "-qm", "x")


def write(root: Path, name: str, text: str) -> None:
    (root / name).parent.mkdir(parents=True, exist_ok=True)
    (root / name).write_text(text)


@contextlib.contextmanager
def world(root: Path, shallow: float = 0.99):
    """`shallow`: how closely the advantages of B'' follow those of C. B'' runs if it is below 0.95."""
    import run_eval
    import trl.generation.vllm_generation as generation

    from ctirl.rewards import ontology

    ontology.reset_missing_gold()  # it counts for the whole process, so also what other test files left behind
    git(root, "init", "-q")
    write(root, "scripts/run_eval.py", EVALUATION)
    write(root, "DECISIONS.md", f"| D0 | APPROVED: {P.GO_FREEZE} | Owner |\n| D1 | APPROVED: {X.GO_SMOKE} | Owner |\n| D2 | APPROVED: {X.GO_TRAIN} | Owner |\n")
    write(root, V.RULE, "rule")
    folder = root / "outputs/m6/sft/quote_42/adapter"
    tiny.model().save_pretrained(str(folder))
    digest = P.open_pools.sha((folder / "adapter_model.safetensors").read_bytes())
    prompts = {i["id"]: (i["family"], i["gold"], [tiny.answer(tiny.ANSWERS[i["family"]][k % 6]) for k in range(n, n + 8)])
               for n, i in enumerate(ITEMS)}
    found = P.section_3(prompts, tiny.GRAPHS)
    found["control"]["version"], found["shallow_correlation"] = "clustered", shallow
    source = {"model_a": "outputs/m6/sft/quote_42/adapter", "adapter_sha256": digest, "rollouts_sha256": "r", "samples": 8, "prompts": 40,
              "too_long": 0, "sampling": P.open_pools.GRPO_SAMPLING, "texts_sha256": P.text_hash([i for i in ITEMS if i["id"] in found["ids"]])}
    P.freeze(found, source, "D0", root)
    commit(root, "DECISIONS.md", P.MANIFEST, V.RULE, "scripts/run_eval.py")
    arguments = G.grpo_arguments
    cpu = {"use_cpu": True, "bf16": False, "gradient_checkpointing": False, "optim": "adamw_torch"}
    with pytest.MonkeyPatch.context() as m:
        for module in (X, P, V):
            m.setattr(module, "ROOT", root)
        m.setattr(X, "OUT", root / "outputs/m7")
        m.setattr(X, "HERE", root / "scripts")
        m.setattr(X, "FOREIGN", [])
        m.setattr(X, "LEGS", LEGS)
        m.setattr(X, "free_gpu", lambda: SimpleNamespace(start_mib=0, peak=0, start=lambda: None))
        m.setattr(P, "MIN_KEPT", 10)
        m.setattr(P.open_pools, "load", lambda task: {"grpo-train": ITEMS}[task])
        m.setattr(P, "tokenizer", tiny.tokenizer)
        m.setattr(P, "templated", lambda tok, prompt: prompt)
        m.setattr(run_eval, "pinned_graphs", lambda: tiny.GRAPHS)
        m.setattr(G, "load_model", lambda adapter, seed: (tiny.model(trained=adapter is not None), tiny.tokenizer()))
        m.setattr(G, "grpo_arguments", lambda out, cfg, **k: arguments(out, cfg, **{**cpu, **k}))
        m.setitem(G.COMMON, "steps", 2)
        m.setattr(generation, "LLM", tiny.Engine)
        tiny.ignore_the_clock(m)
        m.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
        yield root
