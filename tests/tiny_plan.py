# ruff: noqa: E501
"""What the scripts of M7 look for before they start a step, for tests in a scratch repository without a GPU and without the trainer."""

import json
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
