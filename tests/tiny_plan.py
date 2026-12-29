# ruff: noqa: E501
"""What the scripts of M7 look for before they start a step, for tests in a scratch repository without a GPU and without the trainer."""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import m7_grpo as X  # noqa: E402, N812

G, P = X.G, X.P


def approval(number: str, words: str) -> str:
    return f"| {number} | APPROVED: {words} | Owner |"


def manifest(adapter: str = "a", **more) -> dict:
    """The fields of data/manifests/m7_pool.json that decide whether two runs had the same conditions."""
    return {"ids_sha256": "i", "files_sha256": {P.CONTROL: "f"}, "shallow": {"runs": True},
            "source": {"model_a": "outputs/m6/sft/quote_42/adapter", "adapter_sha256": adapter, "texts_sha256": "t"}} | more


def saved(root: Path) -> str:
    """config.json of a run made under the present conditions."""
    return json.dumps({"code": G.code_hash(root), "versions": G.versions(), "settings": G.SETTINGS, "inputs": X.inputs(P.load_manifest(root)), "overrides": {}})


def finish(root: Path, name: str, record: dict) -> Path:
    """A run with its last record, and with its Dev-Select answers."""
    folder = root / f"outputs/m7/runs/{name}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(saved(root))
    (folder / "runs.jsonl").write_text(json.dumps({"finite_weights": True} | record) + "\n")
    (folder / "devselect.jsonl").write_text("{}\n")
    return folder


def pass_gpu_checks(root: Path) -> Path:
    file = X.smoke_folder(P.load_manifest(root)) / "result.json"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text('{"passed": true}')
    return file


def stop(root: Path, run: str, step: int, kind: str = "log-probability") -> None:
    """A stop as the trainer saves it (tests/test_m7_grpo.py), in the file of all stops."""
    file = root / "outputs/m7/stops.jsonl"
    file.parent.mkdir(parents=True, exist_ok=True)
    row = {"run": run, "kind": kind, "step": step, "why": f"made up {kind}", "clock": 1.0, "metrics": {"step": step}}
    with file.open("a") as f:
        f.write(json.dumps(row) + "\n")


def logged(root: Path, run: str, step: int, kind: str = "log-probability", file: str = "metrics.jsonl", clock: float = 1.0) -> None:
    """The row that the trainer writes to the log of a run in a step that stops; with the kind "" in a step without a fault."""
    path = root / "outputs/m7" / run / file
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"step": step, "clock": clock, "kl": 0.3 if kind == "KL" else None, "reference_passes": 0, "library": {G.LOGP_GAP: 0.06 if kind == "log-probability" else 0.01}}
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def wanted(shown: str) -> list[str]:
    """What the owner would have to approve, from the rows that a script asks for."""
    return list(dict.fromkeys(re.findall(r"\| Dnn \| APPROVED: (.+?) \| Owner \|", shown)))
