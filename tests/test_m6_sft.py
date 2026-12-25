"""M6 SFT: labels, end token, template, truncation, hash check, equal settings, resume. A tiny random model on the CPU; no GPU."""
# ruff: noqa: E501

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import m6_sft as X  # noqa: E402

from ctirl.data.prompts import student_prompt  # noqa: E402
from ctirl.train import sft  # noqa: E402

TRACE = '<think>\nThe text says: "logs keys". This matches T1056.001, Keylogging.\n</think>\n\n<answer>T1056.001</answer>'


@pytest.fixture(scope="module")
def tok():
    try:
        return X.tokenizer()
    except Exception as e:
        pytest.skip(f"pinned tokenizer not present: {type(e).__name__}")


def test_loss_only_on_the_response_and_the_end_token_is_trained(tok):
    e = sft.encode(tok, "attack", "The tool logs keys.", TRACE)
    prompt = sft.prompt_text(tok, "attack", "The tool logs keys.")
    n = sum(y == sft.IGNORE for y in e["labels"])
    assert e["labels"][:n] == [sft.IGNORE] * n and sft.IGNORE not in e["labels"][n:] and e["labels"][n:] == e["input_ids"][n:]
    assert tok.decode(e["input_ids"][:n]) == prompt and tok.decode(e["labels"][n:]) == TRACE + "<|im_end|>"
    assert e["labels"][-1] == tok.eos_token_id == tok.convert_tokens_to_ids("<|im_end|>")  # the token that stops a generation


def test_the_prompt_is_the_evaluation_prompt_with_thinking_on(tok):
    text = "A flaw in <b>foo</b>.\n\nSecond line."
    p = sft.prompt_text(tok, "cwe", text)
    assert p.endswith("<|im_start|>assistant\n") and "<think></think>" in p and p.count("<|im_start|>") == 2  # no system message, no closed think block
    source = re.sub(r"\s+", " ", (ROOT / "scripts/run_eval.py").read_text())
    call = 'tok.apply_chat_template([*shots, {"role": "user", "content": i["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=True)'
    assert call in source  # if the evaluation changes its template call, this test fails
    assert p == eval(call, {"tok": tok, "shots": [], "i": {"prompt": student_prompt("cwe", text)}})
    whole = tok.apply_chat_template([{"role": "user", "content": student_prompt("cwe", text)}, {"role": "assistant", "content": TRACE}], tokenize=False, enable_thinking=True)
    assert whole == p + TRACE + "<|im_end|>\n"
    assert tok.encode(p) == tok.encode(p, add_special_tokens=False)  # nothing is added in front, here or in vLLM


def test_nothing_is_truncated(tok):
    with pytest.raises(ValueError, match="not truncated"):
        sft.encode(tok, "cwe", "word " * 3000, TRACE)
    with pytest.raises(ValueError, match="not truncated"):
        sft.encode(tok, "cwe", "x", "<think>\n" + "word " * 1100 + "\n</think>\n\n<answer>CWE-79</answer>")


def test_both_frozen_sets_fit_and_differ_only_in_the_think_block(tok):
    try:
        (a, _), (b, _) = sft.verified_rows("v24"), sft.verified_rows("quote")
        items = X.pool()
    except (FileNotFoundError, ModuleNotFoundError) as e:
        pytest.skip(f"local data not present: {e}")
    cut = lambda t: re.sub(r"<think>.*?</think>", "", t, flags=re.DOTALL)  # noqa: E731
    assert len(a) == len(b) == 2702 and all((x["id"], x["sample"], cut(x["trace"])) == (y["id"], y["sample"], cut(y["trace"])) for x, y in zip(a, b, strict=True))
    for rows in (a, b):
        ex = sft.encode_all(tok, rows, items)  # raises on an example over the limit
        assert all(e["labels"][-1] == tok.eos_token_id and tok.decode([y for y in e["labels"] if y != sft.IGNORE]) == r["trace"] + sft.END for e, r in zip(ex, rows, strict=True))


@pytest.fixture
def fake_root(tmp_path, monkeypatch):
    for f, m in sft.DATA.values():
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / m).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text('{"id": "A"}\n')
        (tmp_path / m).write_text(json.dumps({"sha256": sft.hashlib.sha256(b'{"id": "A"}\n').hexdigest()}))
    return tmp_path


def test_the_hash_is_checked_before_anything_is_trained(fake_root, monkeypatch):
    assert sft.verified_rows("v24", fake_root)[0] == [{"id": "A"}]
    (fake_root / sft.DATA["quote"][0]).write_text('{"id": "B"}\n')
    with pytest.raises(SystemExit, match="nothing is trained"):
        sft.verified_rows("quote", fake_root)
    real = sft.verified_rows
    monkeypatch.setattr(sft, "verified_rows", lambda n: real(n, fake_root))
    monkeypatch.setattr(X, "load_model", lambda *a, **k: pytest.fail("the model was loaded"))
    with pytest.raises(SystemExit, match="nothing is trained"):
        X.train(SimpleNamespace(full=False, go=None, max_steps=2, longest=False, data="quote", out=fake_root / "o", seed=42, resume=False))
    assert not (fake_root / "o").exists()


def test_both_runs_have_the_same_settings_and_the_plan_values():
    a, b = sft.run_config("v24", "h1", 42, -1), sft.run_config("quote", "h2", 42, -1)
    assert {k for k in a if a[k] != b[k]} == {"data", "data_sha256", "config_hash"} and a["settings_hash"] == b["settings_hash"]
    s = sft.SETTINGS
    assert all(X.os.environ[k] == v for k, v in s["env"].items()) and s["env"]["UNSLOTH_LORA_BASE_INT8_FROM_4BIT"] == "0"  # no silent switch to int8
    assert (s["lora_r"], s["lora_alpha"], s["lora_dropout"], len(s["target_modules"])) == (16, 32, 0, 7)
    assert (s["learning_rate"], s["warmup_ratio"], s["lr_scheduler_type"], s["epochs"], s["micro_batch"], s["grad_accumulation"], s["optim"]) == (2e-4, 0.05, "cosine", 2, 1, 16, "paged_adamw_8bit")


def test_a_full_run_needs_the_owners_go(monkeypatch):
    monkeypatch.setattr(X, "examples_of", lambda *a: pytest.fail("went on"))
    text = f"| D1 | Something else. |\n| D2 | Owner: {X.GO_TEXT}. |\n"
    monkeypatch.setattr(X.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=text))
    assert not X.approved(None) and not X.approved("D1") and not X.approved("D3") and X.approved("D2")
    assert X.train(SimpleNamespace(full=True, go="D1", max_steps=None)) == 1
    assert X.train(SimpleNamespace(full=False, go=None, max_steps=None)) == 1


def test_run_folder_and_partial_checkpoints(tmp_path):
    cfg, other = sft.run_config("v24", "h", 42, 6), sft.run_config("v24", "h", 43, 6)
    out = tmp_path / "r"
    assert sft.open_run(out, cfg, False) is None
    for c, resume in ((cfg, False), (other, True), (cfg, True)):  # not empty; other seed; no checkpoint yet
        with pytest.raises(SystemExit):
            sft.open_run(out, c, resume)
    for n, files in ((9, 4), (10, 4), (100, 3)):  # the newest one was cut off while saving
        d = out / f"checkpoints/checkpoint-{n}"
        d.mkdir(parents=True)
        for f in ("optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json")[:files]:
            (d / f).write_text("x")
    assert sft.open_run(out, cfg, True).name == "checkpoint-10"


def test_resume_gives_the_same_model_as_a_straight_run(tmp_path):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM, set_seed

    cpu = {"optim": "adamw_torch", "bf16": False, "use_cpu": True, "gradient_accumulation_steps": 4}
    rng = torch.Generator().manual_seed(1)
    ex = []
    for i in range(20):  # 5 steps per epoch: the stop at step 3 is inside an epoch, step 6 is in the second one
        ids = torch.randint(0, 50, (6 + i % 5,), generator=rng).tolist()
        ex.append({"input_ids": ids, "labels": [sft.IGNORE] * 3 + ids[3:], "index": i})

    def model():
        set_seed(7)
        return Qwen3ForCausalLM(Qwen3Config(vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=8, attention_dropout=0.1))

    cfg = sft.run_config("v24", "h", 42, 8)
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        sft.open_run(d, cfg, False)
    straight = sft.make_trainer(model(), ex, a, cfg, **cpu)
    straight.train()
    sft.make_trainer(model(), ex, b, cfg, stop_at=3, **cpu).train()
    assert sorted(X.metrics(b)) == [1, 2, 3]
    set_seed(999)  # a new process has another random state
    again = sft.make_trainer(model(), ex, b, cfg, **cpu)
    again.train(resume_from_checkpoint=str(sft.open_run(b, cfg, True)))
    x, y = X.metrics(a), X.metrics(b)
    assert sorted(x) == sorted(y) == list(range(1, 9))
    for s in x:
        assert (x[s]["rows"], x[s]["lr"], x[s]["response_tokens"]) == (y[s]["rows"], y[s]["lr"], y[s]["response_tokens"]) and x[s]["loss"] == pytest.approx(y[s]["loss"], abs=1e-6), s
    assert all(torch.equal(p, q) for p, q in zip(straight.model.state_dict().values(), again.model.state_dict().values(), strict=True))
    assert sorted(i for s in range(1, 6) for i in x[s]["rows"]) == list(range(20))  # each row once per epoch
    assert x[2]["lr"] > x[8]["lr"] and x[8]["lr"] < 1e-4


def test_the_loss_is_the_mean_over_response_tokens(tmp_path):
    """Accumulation weights every response token equally, and prompt tokens do not count."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM, set_seed

    set_seed(3)
    m = Qwen3ForCausalLM(Qwen3Config(vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8))
    ex = [{"input_ids": list(range(1, n)), "labels": [sft.IGNORE] * k + list(range(1, n))[k:], "index": i} for i, (n, k) in enumerate(((9, 7), (30, 2), (12, 5), (20, 10)))]
    total = tokens = 0
    with torch.no_grad():
        for e in ex:
            k = e["labels"].count(sft.IGNORE)
            logits = m(input_ids=torch.tensor([e["input_ids"]])).logits[0, k - 1 : -1]
            total += float(torch.nn.functional.cross_entropy(logits, torch.tensor(e["input_ids"][k:]), reduction="sum"))
            tokens += len(e["input_ids"]) - k
    cfg = sft.run_config("v24", "h", 42, 1)
    sft.open_run(tmp_path / "r", cfg, False)
    sft.make_trainer(m, ex, tmp_path / "r", cfg, optim="adamw_torch", bf16=False, use_cpu=True, gradient_accumulation_steps=4).train()
    got = X.metrics(tmp_path / "r")[1]
    assert got["response_tokens"] == tokens and got["loss"] == pytest.approx(total / tokens, abs=1e-4)
