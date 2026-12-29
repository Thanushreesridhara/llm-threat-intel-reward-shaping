"""Open pools, SFT-choice exclusion, answer types and the adapter option of run_eval.py. Toy data; no GPU."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from toy_stix import OBJECTS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import open_pools as O  # noqa: E402, N812
import run_eval as E  # noqa: E402, N812

from ctirl.eval.answer_types import TYPES, answer_type, outcome, shares  # noqa: E402
from ctirl.rewards.composite import reward_functions  # noqa: E402
from ctirl.rewards.graph import build_attack_graph  # noqa: E402

GRAPHS = {"attack": build_attack_graph(OBJECTS)}


def text_of(i: str) -> str:
    return f"text of {i}"


def make(root: Path, choice=("g1", "a3")) -> Path:
    """Three open pools and a sealed one, in the layout of data/m4/pools."""
    def item(i, label, **k):
        return {"id": i, "label": label, "text_sha256": hashlib.sha256(text_of(i).encode()).hexdigest()} | k

    pools = {
        "sft": {"nvd": [item("s1", "CWE-79")], "attack": [item("s2", "T1059")]},
        "validation": {"nvd": [item("v1", "CWE-79", dev="Dev-Select"), item("v2", "CWE-79", dev="Dev-Accept")],
                       "attack": [item("v3", "T1059", dev="Dev-Select")]},
        "grpo": {"nvd": [item(f"g{k}", "CWE-79") for k in range(4)],
                 "attack": [item(f"a{k}", "T1059.001") for k in range(4)]},
        "holdout": {"nvd": [item("h1", "CWE-79")], "attack": []},
    }
    (root / "data/m4/pools").mkdir(parents=True)
    (root / "data/manifests").mkdir(parents=True)
    (root / "outputs/m6").mkdir(parents=True)
    lines = []
    for name, pool in pools.items():
        path = root / f"data/m4/pools/{name}.json"
        path.write_text(json.dumps(pool))
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  data/m4/pools/{name}.json")
    (root / "data/manifests/m4_partitions.sha256").write_text("\n".join(lines) + "\n")
    if choice:
        (root / "outputs/m6/sft_choice_ids.json").write_text(json.dumps(sorted(choice)))
        (root / "data/manifests/m6_sft_choice.json").write_text(json.dumps({"ids_sha256": O.id_hash(choice)}))
    return root


def test_the_choice_prompts_are_never_in_the_training_prompts(tmp_path):
    root = make(tmp_path)
    ids = {t: {i["id"] for i in O.select(t, root)} for t in ("sft-choice", "grpo-train")}
    assert ids["sft-choice"] == {"g1", "a3"} and ids["grpo-train"] == {"g0", "g2", "g3", "a0", "a1", "a2"}


def test_no_grpo_prompt_without_a_valid_choice_list(tmp_path):
    root = make(tmp_path, choice=())
    for task in ("grpo-train", "sft-choice"):
        with pytest.raises(SystemExit, match="missing"):
            O.select(task, root)
    root = make(tmp_path / "b")
    (root / "outputs/m6/sft_choice_ids.json").write_text(json.dumps(["g1"]))  # one ID taken out by hand
    with pytest.raises(SystemExit, match="differs from its manifest"):
        O.select("grpo-train", root)


def test_dev_select_leaves_dev_accept_out_and_sealed_pools_are_refused(tmp_path):
    root = make(tmp_path)
    assert {i["id"] for i in O.select("dev-select", root)} == {"v1", "v3"}
    for name in ("holdout", "temporal", "dev-accept", "grpo"):
        with pytest.raises(ValueError):
            O.select(name, root)
    with pytest.raises(ValueError, match="sealed"):
        O.pool_items("holdout", root)


def test_a_changed_pool_file_or_text_is_refused(tmp_path):
    root = make(tmp_path)
    texts = {i: text_of(i) for i in ("s1", "s2", "v1", "v2", "v3", *(f"{x}{k}" for x in "ga" for k in range(4)))}
    rows = O.with_text(O.select("sft-choice", root), root, raw=lambda: texts)
    assert {r["id"]: r["text"] for r in rows} == {"g1": "text of g1", "a3": "text of a3"}
    again = O.with_text(O.select("grpo-train", root), root, raw=lambda: 1 / 0)  # now from the local copy
    assert again[0]["text"] == text_of(again[0]["id"])
    cache = root / "outputs/m6/open_pool_texts.json"
    cache.write_text(cache.read_text().replace("text of g1", "another text"))
    with pytest.raises(SystemExit, match="text differs"):
        O.with_text(O.select("sft-choice", root), root, raw=lambda: texts)
    pool = root / "data/m4/pools/grpo.json"
    pool.write_text(pool.read_text() + " ")
    with pytest.raises(SystemExit, match="differs from its manifest"):
        O.select("grpo-train", root)


def says(answer: str) -> str:
    return f"<think>\nx\n</think>\n\n<answer>{answer}</answer>"


@pytest.mark.parametrize("answer,gold,kind,near,bad_id", [
    ("T1059.001", "T1059.001", "exact", False, False), ("t1059.001", "T1059.001", "exact", False, False),
    ("T1059", "T1059.001", "parent", False, False), ("T1059.001", "T1059", "child", False, False),
    ("T1059.003", "T1059.001", "sibling", False, False), ("T1053", "T1059.001", "unrelated", True, False),
    ("T1547", "T1059.001", "unrelated", False, False), ("T9999", "T1059.001", "invalid", False, True),
    ("T1562", "T1059.001", "invalid", False, True), ("CWE-79", "T1059.001", "invalid", False, False),
])
def test_answer_types(answer, gold, kind, near, bad_id):
    got = outcome(says(answer), {"family": "attack", "gold": gold}, GRAPHS)
    assert (got["type"], got["near"], got["invalid_id"], got["format_valid"]) == (kind, near, bad_id, True)
    # the type is the tier that arm C pays for the same completion
    paid = reward_functions("ontology", GRAPHS)[1]([says(answer)], gold_id=[gold], family=["attack"])[0]
    tier = {1.0: "exact", 0.5: "parent", 0.4: "child", 0.15: "sibling", 0.05: "unrelated", 0.0: "unrelated",
            -0.5: "invalid"}
    assert tier[paid] == kind


def test_a_cut_off_answer_is_no_answer_and_shares_add_up():
    item = {"family": "attack", "gold": "T1059.001"}
    texts = ["<think>it is T1059.001", says("T1059.001"), says("T9999"), "<think>x</think> T1059"]
    got = [outcome(t, item, GRAPHS) for t in texts]
    assert [g["type"] for g in got] == ["invalid", "exact", "invalid", "parent"]
    s = shares(got)
    assert sum(s[t] for t in TYPES) == pytest.approx(1)
    assert (s["invalid_id_rate"], s["no_answer"], s["format_valid"], s["outputs"]) == (0.25, 0.25, 0.5, 4)
    with pytest.raises(ValueError, match="gold"):
        answer_type("T1059", "T1562", "attack", GRAPHS["attack"])


def test_run_eval_scores_pool_items_by_exact_match_and_keeps_the_benchmark_scores():
    item = {"task": "sft-choice", "family": "attack", "gold": "T1059.001"}
    assert E.judged(item, says("T1059.001"), GRAPHS)[0] == 1.0
    score, kind = E.judged(item, says("T1059"), GRAPHS)
    assert score == 0.0 and kind["type"] == "parent"  # partial credit never counts as accuracy
    assert E.judged({"task": "rcm", "gold": "CWE-79"}, says("CWE-79"), {}) == (1.0, None)
    rows = [{"family": "attack", "outcome_1024": kind, "outcome_4096": E.judged(item, says("T1059.001"), GRAPHS)[1]}]
    summary = E.pool_summary(rows)
    assert summary["attack"]["4096"]["exact"] == 1.0 and summary["all"]["1024"]["parent"] == 1.0
    assert "cwe" not in summary


def test_the_adapter_must_be_the_one_its_run_recorded(tmp_path):
    folder = tmp_path / "adapter"
    folder.mkdir()
    (folder / "adapter_model.safetensors").write_bytes(b"weights")
    (folder / "adapter_config.json").write_text(json.dumps({"r": 16}))
    digest = hashlib.sha256(b"weights").hexdigest()
    assert E.adapter_info(folder) == {"adapter_sha256": digest, "rank": 16}
    (tmp_path / "runs.jsonl").write_text(json.dumps({"adapter_sha256": digest, "config_hash": "c"}) + "\n")
    assert E.adapter_info(folder)["training_config"] == "c"
    (folder / "adapter_model.safetensors").write_bytes(b"other")
    with pytest.raises(SystemExit, match="not the adapter"):
        E.adapter_info(folder)


@pytest.mark.parametrize("argv", [
    ["--system", "adapter", "--out", "x"], ["--system", "b1", "--adapter", "a", "--out", "x"],
    ["--system", "b2", "--tasks", "dev-select", "--out", "x"],
    ["--system", "b1", "--tasks", "dev-select", "--training-sampling", "--out", "x"],
    ["--system", "b1", "--tasks", "sft-choice", "rcm", "--training-sampling", "--out", "x"],
    ["--system", "b1", "--training-sampling", "--out", "x"],
    ["--system", "b1", "--tasks", "grpo-train", "--information-only", "--out", "x"],
    ["--system", "adapter", "--adapter", "a", "--tasks", "sft-choice", "--information-only", "--out", "x"],
    ["--system", "adapter", "--adapter", "a", "--tasks", "grpo-train", "dev-select", "--information-only", "--out",
     "x"],
])
def test_wrong_options_are_refused(argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_eval.py", *argv])
    with pytest.raises(SystemExit):
        E.main()


def test_training_samples_as_the_evaluation_does():
    """D91 and D99: temperature 0.6 in all arms."""
    assert E.SAMPLING == {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
    assert O.GRPO_SAMPLING == E.SAMPLING


@pytest.fixture
def engine(monkeypatch):
    """A stand-in for vLLM and three made-up prompts; returns the list of the sampling settings that it is asked for."""
    used = []

    class LLM:
        def __init__(self, **kwargs):
            pass

        def get_tokenizer(self):
            return SimpleNamespace(apply_chat_template=lambda messages, **k: messages[-1]["content"],
                                   decode=lambda ids, **k: says("T1059.001"))

        def generate(self, prompts, params, lora_request=None):
            used.append(params)
            one = SimpleNamespace(token_ids=[1, 2, 3], text=says("T1059.001"), finish_reason="stop")
            return [SimpleNamespace(outputs=[one] * params.n) for _ in prompts]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=LLM, SamplingParams=lambda **k: SimpleNamespace(**k)))
    monkeypatch.setitem(sys.modules, "vllm.lora.request", SimpleNamespace(LoRARequest=lambda *a: a))
    monkeypatch.setattr(E.open_pools, "load", lambda task: ITEMS)
    monkeypatch.setattr(E, "pinned_graphs", lambda: GRAPHS)
    monkeypatch.setattr(E, "snapshot_download", lambda *a, **k: "model")
    return used


ITEMS = [{"id": f"p{i}", "task": "grpo-train", "family": "attack", "gold": "T1059.001", "prompt": "x"}
         for i in range(3)]


def run(monkeypatch, *argv) -> int:
    monkeypatch.setattr(sys, "argv", ["run_eval.py", "--tasks", "grpo-train", "--samples", "8", *map(str, argv)])
    return E.main()


@pytest.mark.parametrize(("flag", "want"), [([], E.SAMPLING), (["--training-sampling"], O.GRPO_SAMPLING)])
def test_the_sampling_reaches_the_engine_and_the_configuration(flag, want, engine, monkeypatch, tmp_path):
    """The whole runner with a stand-in for vLLM."""
    assert not run(monkeypatch, "--system", "b1", "--out", tmp_path, *flag)
    assert [{k: getattr(p, k) for k in want} for p in engine] == [want]
    assert json.loads((tmp_path / "config.json").read_text())["sampling"] == want
    rows = [json.loads(x) for x in (tmp_path / "grpo-train.jsonl").read_text().splitlines()]
    assert len(rows) == 24 and all(r["score_4096"] == 1.0 for r in rows)


def test_the_training_sampling_is_read_from_its_one_place(engine, monkeypatch, tmp_path):
    """Both settings are equal since D99, so the test above would not notice a flag that does nothing."""
    monkeypatch.setitem(O.GRPO_SAMPLING, "temperature", 0.9)
    assert not run(monkeypatch, "--system", "b1", "--training-sampling", "--out", tmp_path)
    assert [p.temperature for p in engine] == [0.9]


def test_another_seed_gives_new_answers_and_is_recorded(engine, monkeypatch, tmp_path):
    """D100. Without the option nothing changes, so earlier runs still resume; a folder never mixes two seeds."""
    assert not run(monkeypatch, "--system", "b1", "--out", tmp_path / "old")
    assert not run(monkeypatch, "--system", "b1", "--sampling-seed", 1000, "--out", tmp_path / "new")
    assert [p.seed for p in engine] == [42, 1000]
    old, new = (json.loads((tmp_path / f / "config.json").read_text()) for f in ("old", "new"))
    assert "sampling_seed" not in old and new["sampling_seed"] == 1000 and old["config_hash"] != new["config_hash"]
    assert run(monkeypatch, "--system", "b1", "--out", tmp_path / "new") == 2


def test_rollouts_for_information_are_refused_as_the_pruned_pool(engine, monkeypatch, tmp_path):
    """The check is the one that scripts/m7_pool.py makes before it freezes anything. Without the mark it takes the same
    answers, so it is the mark that it refuses. The mark cannot be taken off by running again without it (D96)."""
    import m7_pool

    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    (adapter / "adapter_config.json").write_text(json.dumps({"r": 16}))
    digest = E.adapter_info(adapter)["adapter_sha256"]
    common = ["--system", "adapter", "--adapter", adapter, "--training-sampling", "--sampling-seed", 1000]  # D100
    assert not run(monkeypatch, *common, "--out", tmp_path / "real")
    assert not run(monkeypatch, *common, "--information-only", "--out", tmp_path / "info")
    prompts, _ = m7_pool.read_rollouts(tmp_path / "real", ITEMS, digest, set())
    assert len(prompts) == 3
    with pytest.raises(SystemExit, match="other settings.*adapter, information only"):
        m7_pool.read_rollouts(tmp_path / "info", ITEMS, digest, set())
    before = (tmp_path / "info/config.json").read_text()
    assert run(monkeypatch, *common, "--out", tmp_path / "info") == 2
    assert (tmp_path / "info/config.json").read_text() == before


def test_real_pools_if_present():
    if not (ROOT / "data/m4/pools/validation.json").exists():
        pytest.skip("pools are local")
    items = O.select("dev-select")
    assert len(items) == 250 and sum(i["family"] == "cwe" for i in items) == 125
