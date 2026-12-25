# ruff: noqa: E501
"""Items of the open pools with their text, for evaluation, pruning and GRPO. The sealed pools cannot be opened from here.

  dev-select   250 validation items. Dev-Accept is not offered: it is kept for the go or no-go at the end of M7 (D89).
  sft-choice   1,000 GRPO-pool prompts set aside for the choice of the SFT set (D87). Never used for pruning or GRPO.
  grpo-train   the other 6,000 GRPO-pool prompts: the only ones that pruning and GRPO may use.
  sft-pool     the 2,000 SFT-pool prompts, for dry runs of code.

The frozen pool files hold IDs, labels and text hashes, no text. Each file is checked against data/manifests/m4_partitions.sha256,
each text against the hash in its pool file, and the SFT-choice list against its manifest. The prompt is the student prompt of
SFT and GRPO (src/ctirl/data/prompts.py).
"""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
OPEN = ("sft", "validation", "grpo")
TASKS = {"dev-select": ("validation", 250), "sft-choice": ("grpo", 1000), "grpo-train": ("grpo", 6000), "sft-pool": ("sft", 2000)}
FAMILY = {"nvd": "cwe", "attack": "attack"}
# How GRPO samples its answers in every arm, and so how Model A answers in the pruning rollouts (D93). Only the temperature differs from
# the evaluations, which keep SAMPLING in run_eval.py for all systems. Read it from here, so that pruning and training cannot differ.
GRPO_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}


def sha(body: bytes | str) -> str:
    return hashlib.sha256(body if isinstance(body, bytes) else body.encode()).hexdigest()


def id_hash(ids) -> str:
    """Hash of a set of IDs: sorted, one per line."""
    return sha("\n".join(sorted(ids)) + "\n")


def pool_items(name: str, root: Path = ROOT) -> list[dict]:
    """One frozen open pool: id, family, gold, text hash and the metadata of the pool file. No text."""
    if name not in OPEN:
        raise ValueError(f"{name!r} is not an open pool; the sealed pools are for M10 only")
    relative = f"data/m4/pools/{name}.json"
    body = (root / relative).read_bytes()
    want = dict(reversed(x.split("  ", 1)) for x in (root / "data/manifests/m4_partitions.sha256").read_text().splitlines())
    if sha(body) != want[relative]:
        raise SystemExit(f"ABORT: {relative} differs from its manifest")
    pool = json.loads(body)
    return [it | {"family": FAMILY[part], "gold": it["label"]} for part in ("nvd", "attack") for it in pool[part]]


def choice_ids(root: Path = ROOT) -> set[str]:
    """The SFT-choice IDs. Without the list and its committed hash there is no GRPO prompt either."""
    path, manifest = root / "outputs/m6/sft_choice_ids.json", root / "data/manifests/m6_sft_choice.json"
    if not path.exists() or not manifest.exists():
        raise SystemExit("ABORT: the SFT-choice list or its manifest is missing, so GRPO prompts cannot be told apart from it")
    ids = json.loads(path.read_text())
    if len(ids) != len(set(ids)) or id_hash(ids) != json.loads(manifest.read_text())["ids_sha256"]:
        raise SystemExit("ABORT: the SFT-choice list differs from its manifest")
    return set(ids)


def select(task: str, root: Path = ROOT) -> list[dict]:
    if task not in TASKS:
        raise ValueError(f"{task!r} is not an open-pool task; known: {sorted(TASKS)}")
    pool, size = TASKS[task]
    items = pool_items(pool, root)
    if task == "dev-select":
        items = [i for i in items if i["dev"] == "Dev-Select"]
    if pool == "grpo":
        chosen = choice_ids(root)
        if not chosen <= {i["id"] for i in items}:
            raise SystemExit("ABORT: the SFT-choice list has IDs that are not in the GRPO pool")
        items = [i for i in items if (i["id"] in chosen) == (task == "sft-choice")]
    if root == ROOT and len(items) != size:
        raise SystemExit(f"ABORT: {task} has {len(items)} items, expected {size}")
    return items


def _raw_texts() -> dict[str, str]:
    from m4_dedup import load_nvd
    from m4_pools import procedures

    return {i: t for i, t, _ in load_nvd()} | {p["id"]: p["text"] for p in procedures()}


def with_text(items: list[dict], root: Path = ROOT, raw=_raw_texts) -> list[dict]:
    """Adds the text. A local copy saves reading the raw files again; every text is checked against its hash either way."""
    cache = root / "outputs/m6/open_pool_texts.json"
    texts = json.loads(cache.read_text()) if cache.exists() else {}
    if any(i["id"] not in texts for i in items):
        everything = raw()
        texts = {i["id"]: everything[i["id"]] for name in OPEN for i in pool_items(name, root)}
        cache.parent.mkdir(parents=True, exist_ok=True)
        partial = cache.with_suffix(".partial")
        partial.write_text(json.dumps(texts))
        partial.replace(cache)
    for i in items:
        if sha(texts[i["id"]]) != i["text_sha256"]:
            raise SystemExit("ABORT: a text differs from the hash in the frozen pool file")
    return [i | {"text": texts[i["id"]]} for i in items]


def load(task: str) -> list[dict]:
    """Items as scripts/run_eval.py needs them."""
    from ctirl.data.prompts import student_prompt

    return [{"id": i["id"], "task": task, "family": i["family"], "gold": i["gold"], "prompt": student_prompt(i["family"], i["text"])}
            for i in with_text(select(task))]
