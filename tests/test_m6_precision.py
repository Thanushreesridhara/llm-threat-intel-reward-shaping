"""The verdict of the precision check, on made-up gradients. No GPU, no data."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import m6_precision as P  # noqa: E402, N812


def row(**change) -> dict:
    return {"name": "x", "sft": 0.012, "bf16": 0.010, "float16": 0.30, "logged": 2.02, "norm": 2.0} | change


def test_distance():
    ref = {"a": torch.tensor([3.0, 0.0]), "b": torch.tensor([4.0])}
    assert P.distance(ref, ref) == 0
    assert P.distance({"a": torch.tensor([3.0, 1.0]), "b": torch.tensor([4.0])}, ref) == pytest.approx(0.2)
    with pytest.raises(AssertionError):
        P.distance({"a": ref["a"]}, ref)


def test_a_clean_run_passes_and_float16_is_noticed():
    assert P.verdict([row(), row()], {"torch.bfloat16"}) == ([], 2)


@pytest.mark.parametrize(("change", "seen", "rule"), [
    ({}, {"torch.bfloat16", "torch.float16"}, "rule 1"), ({}, {"torch.float16"}, "rule 1"),
    ({"sft": 0.021}, {"torch.bfloat16"}, "rule 2"), ({"sft": float("nan")}, {"torch.bfloat16"}, "rule 2"),
    ({"logged": 2.11}, {"torch.bfloat16"}, "rule 3"), ({"logged": 1.89}, {"torch.bfloat16"}, "rule 3"),
])
def test_each_rule_is_able_to_fail(change, seen, rule):
    found, _ = P.verdict([row(), row(**change)], seen)
    assert len(found) == 1 and found[0].startswith(rule)


def test_the_counter_test_counts_only_batches_beyond_the_limit():
    assert P.verdict([row(), row(float16=0.02)], {"torch.bfloat16"})[1] == 1


def test_a_check_that_saw_no_layer_gives_no_verdict():
    with pytest.raises(ValueError, match="no layer was seen"):
        P.verdict([row()], set())


class Layer(torch.nn.Module):
    def forward(self, x):
        return x


def test_the_counter_sees_the_type_at_the_decoder_layers_only(monkeypatch):
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([Layer(), Layer()])
    model.model.layers[0].q_proj = Layer()
    seen = P.watch(model)
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda device: True)
    for dtype in (torch.bfloat16, torch.float16):
        monkeypatch.setattr(torch, "get_autocast_dtype", lambda device, dtype=dtype: dtype)
        for layer in model.model.layers:
            layer(torch.zeros(1))
        model.model.layers[0].q_proj(torch.zeros(1))
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda device: False)
    model.model.layers[1](torch.zeros(1))
    assert seen == {"torch.bfloat16": 2, "torch.float16": 2, "no autocast": 1}


def test_casting_back_and_forth_is_exact_and_leaves_the_lora_weights_alone():
    model = torch.nn.Module()
    model.norm = torch.nn.Parameter(torch.rand(50, dtype=torch.bfloat16), requires_grad=False)
    model.lora = torch.nn.Parameter(torch.rand(50))
    model.packed = torch.nn.Parameter(torch.arange(5, dtype=torch.uint8), requires_grad=False)
    model.compute_dtype, before = torch.bfloat16, model.norm.clone()
    P.all_in(model, torch.float32)
    assert model.norm.dtype == model.lora.dtype == model.compute_dtype == torch.float32
    assert model.packed.dtype == torch.uint8
    P.all_in(model, torch.bfloat16)
    assert torch.equal(model.norm, before) and model.compute_dtype == torch.bfloat16
