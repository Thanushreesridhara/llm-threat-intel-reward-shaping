"""The table of the three options (D96), on made-up answers. No GPU, no project data."""
# ruff: noqa: E501

import json
import sys
from pathlib import Path

import pytest
import tiny_grpo as tiny

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import m6_options as X  # noqa: E402, N812

ITEMS = tiny.items(9)  # even numbers are ATT&CK, odd ones CWE; the right IDs are T1059.001 and CWE-89
LATE = tiny.answer("CWE-89", "so " * 1100)  # right, but only after the first 1,024 tokens (here: words)
ANSWERS = [
    ["T1059.001"] * 8,  # always right: dropped
    ["CWE-89"] * 5 + ["CWE-74"] * 3,  # mixed; the wrong ones are the parent
    ["T1547"] * 8,  # never right, unrelated
    ["CWE-89"] * 7 + [LATE],  # mixed, because the last answer comes too late
    ["T1059.001"] * 4 + ["T1059"] * 4,  # mixed
    ["CWE-79"] * 8,  # never right, a sibling
    ["T1059.001"] * 8,  # a prompt that is too long
    ["CWE-89"] * 8,  # always right: dropped
    ["T1059.001"] + ["T1562"] * 7,  # mixed; the wrong ones do not exist
]


def rows() -> list[dict]:
    out = []
    for item, answers in zip(ITEMS, ANSWERS, strict=True):
        for n, a in enumerate(answers):
            text = a if a is LATE else tiny.answer(a)
            short = " ".join(text.split()[:1024])
            (now, kind), (later, _) = (X.E.judged(item | {"task": "grpo-train"}, t, tiny.GRAPHS) for t in (short, text))
            out.append({"id": item["id"], "sample": n, "completion": text, "tokens": len(text.split()), "score_1024": now, "score_4096": later, "outcome_1024": kind})
    return out


def cut(prompts: dict, limit: int) -> None:
    for _, _, texts in prompts.values():
        texts[:] = [" ".join(t.split()[:limit]) for t in texts]


@pytest.fixture
def found(monkeypatch):
    monkeypatch.setattr(X.A, "cut_completions", cut)
    return X.figures(rows(), ITEMS, {"p006"}, tiny.GRAPHS)


def test_the_counts_are_the_ones_worked_out_by_hand(found):
    per = {k: v.tolist() for k, v in found["per_prompt"].items()}  # without p006, in the order of the IDs
    assert per["accuracy"] == [1, 5 / 8, 0, 7 / 8, 4 / 8, 0, 1, 1 / 8]
    assert per["kept"] == [0, 1, 1, 1, 1, 1, 0, 1] and per["mixed"] == [0, 1, 0, 1, 1, 0, 0, 1]
    assert found["families"] == {"attack": 3, "cwe": 3} and found["kept_at_4096"] == 5  # p003 is always right there
    assert (found["format"], found["invalid"], found["over"]) == (63 / 64, 8 / 64, 1 / 64)
    assert found["parsers_differ"] == 0 and found["tokens"] == (63 * 9 + 1105) / 64


def test_the_signal_is_the_one_that_the_pool_script_would_find(found):
    prompts = {i["id"]: (i["family"], i["gold"], [a if a is LATE else tiny.answer(a) for a in answers]) for i, answers in zip(ITEMS, ANSWERS, strict=True) if i["id"] != "p006"}
    cut(prompts, 1024)
    pool = X.P.section_3(prompts, tiny.GRAPHS)
    assert (found["version"], found["limits"], found["shallow"]) == (pool["control"]["version"], pool["limits"], pool["shallow_correlation"])
    # B': p002 and p005 never have variance, p001 and p004 always; p003 and p008 lack it when their odd answer is not drawn (2 of 8)
    assert 2 / 6 < found["signal"]["B'"]["zero_variance"] < 3 / 6
    assert set(found["signal"]) == {"B'", "C", "R even", "R clustered"}


def test_the_table_puts_every_value_in_its_place(found):
    other = found | {"version": None, "format": 0.5, "tokens": 77.0}
    lines = X.table({"a": found | {"version": "even"}, "b": other}).splitlines()
    cells = {c[1].strip(): [x.strip() for x in c[2:4]] for c in (line.split("|") for line in lines[2:])}
    assert lines[0] == "| | a | b |" and len(cells) == 9
    assert cells["Right answers, first 1,024 tokens"][0] == "51.6%" and cells["Valid format, first 1,024 tokens"] == ["98.44%", "50.00%"]
    assert cells["Prompts kept after dropping 8 of 8 right"][0] == "6 (75.0%)" and cells["Mixed prompts"][0] == "4 (50.0%)"
    size = found["signal"]
    assert cells["Mean size of the advantage, B' / C / R"] == [" / ".join(f"{size[a]['mean_abs']:.3f}" for a in ("B'", "C", "R even")), f"{size[chr(66) + chr(39)]['mean_abs']:.3f} / {size['C']['mean_abs']:.3f} / none"]
    assert cells["Version of R by the rule of D91"] == ["even", "neither, stop and ask"] and cells["Tokens per answer, mean"][1] == "77"


@pytest.fixture
def world(tmp_path):
    """The files of the three options, as scripts/run_eval.py writes them."""
    for folder, model, temperature in X.OPTIONS.values():
        adapter, out = tmp_path / f"outputs/m6/sft/{model}/adapter", tmp_path / X.FOLDER / folder
        adapter.mkdir(parents=True, exist_ok=True)
        (adapter / "adapter_model.safetensors").write_bytes(model.encode())
        (adapter / "adapter_config.json").write_text('{"r": 16}')
        out.mkdir(parents=True)
        cfg = {"system": "adapter, information only", "sampling": X.E.SAMPLING | {"temperature": temperature}, "samples": 8, "cap": 4096, "limit": None,
               "adapter": X.E.adapter_info(adapter), "pool_ids_sha256": {"grpo-train": X.open_pools.id_hash(i["id"] for i in ITEMS)}}
        (out / "config.json").write_text(json.dumps(cfg))
        (out / "grpo-train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows()))
    return tmp_path


def test_only_the_marked_rollouts_of_the_right_model_and_temperature_are_read(world):
    for option in X.OPTIONS:
        assert len(X.read(option, ITEMS, world)[0]) == 72
    path = world / X.FOLDER / "v24_42_t06/config.json"
    good = json.loads(path.read_text())
    other = json.loads((world / X.FOLDER / "quote_42_t1/config.json").read_text())
    for change in ({"system": "adapter"}, {"sampling": other["sampling"]}, {"adapter": other["adapter"]}, {"samples": 5}, {"prompt_tokens_max": 1536}, {"pool_ids_sha256": {"grpo-train": "x"}}):
        path.write_text(json.dumps(good | change))
        with pytest.raises(SystemExit, match=f"other settings: .*{next(iter(change))}"):
            X.read("v2.4, 0.6", ITEMS, world)
    path.write_text(json.dumps(good))
    answers = path.with_name("grpo-train.jsonl")
    answers.write_text("".join(answers.read_text().splitlines(keepends=True)[1:]))
    with pytest.raises(SystemExit, match="8 answers"):
        X.read("v2.4, 0.6", ITEMS, world)


def test_the_whole_command_prints_no_id_and_writes_no_file(world, monkeypatch, capsys):
    monkeypatch.setattr(X, "ROOT", world)
    monkeypatch.setattr(X.A, "cut_completions", cut)
    monkeypatch.setattr(X.E, "pinned_graphs", lambda: tiny.GRAPHS)
    monkeypatch.setattr(X.open_pools, "load", lambda task: {"grpo-train": ITEMS}[task])
    monkeypatch.setattr(X.P, "tokenizer", lambda: None)
    monkeypatch.setattr(X.P, "too_long", lambda items, tok: {"p006"})
    with pytest.raises(SystemExit, match="the plan says 13"):
        X.main()
    monkeypatch.setattr(X.P, "LONG_PROMPTS", 1)
    before = sorted(world.rglob("*"))
    assert X.main() == 0 and sorted(world.rglob("*")) == before
    out = capsys.readouterr().out
    assert "FOR INFORMATION ONLY" in out and "| | quote, 1.0 | v2.4, 1.0 | v2.4, 0.6 |" in out
    assert "right answers +0.0 (+0.0 to +0.0)" in out and not any(i["id"] in out for i in ITEMS)
