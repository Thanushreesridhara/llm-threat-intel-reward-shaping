"""The split into always, sometimes and never right, on made-up answers. No GPU, no data."""

import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import m6_mixed as X  # noqa: E402

R, W, V = ("CWE-79", True), ("CWE-20", False), ("CWE-89", False)


@pytest.mark.parametrize(("answers", "want"), [
    ([R] * 5, {"accuracy": 1.0, "always": 1, "mixed": 0, "never": 0, "once": 1, "vote": 1.0, "different": 1}),
    ([W] * 5, {"accuracy": 0.0, "always": 0, "mixed": 0, "never": 1, "once": 0, "vote": 0.0, "different": 1}),
    ([R, R, R, W, V], {"accuracy": 0.6, "always": 0, "mixed": 1, "never": 0, "once": 1, "vote": 1.0, "different": 3}),
    ([R, W, W, W, V], {"accuracy": 0.2, "always": 0, "mixed": 1, "never": 0, "once": 1, "vote": 0.0, "different": 3}),
    ([R, R, W, W, V], {"accuracy": 0.4, "always": 0, "mixed": 1, "never": 0, "once": 1, "vote": 0.5, "different": 3}),
])
def test_measures(answers, want):
    assert X.measures(answers) == want


def test_the_table_keeps_the_prompts_in_one_order():
    def row(i: str, answer: str | None, kind: str) -> dict:
        return {"id": i, "outcome_4096": {"answer": answer, "type": kind}}

    rows = [row("b", "CWE-79", "exact"), row("a", None, "invalid"), row("b", "CWE-79", "exact"),
            row("a", "CWE-1", "exact")]
    t = X.table(rows)
    assert t["accuracy"].tolist() == [0.5, 1.0] and t["mixed"].tolist() == [1.0, 0.0]
    assert X.table(rows[::-1])["accuracy"].tolist() == [0.5, 1.0]


@pytest.mark.parametrize(("low", "high", "valid", "want"), [
    (-0.05, 0.03, 0.999, True),   # not clearly below
    (0.02, 0.09, 0.999, True),    # clearly above
    (-0.09, -0.01, 1.0, False),   # clearly below
    (-0.05, 0.0, 0.99, True),     # both limits just met
    (-0.05, 0.03, 0.9898, False),  # too many broken formats
])
def test_the_pass_rule_of_the_temperature_test(low, high, valid, want):
    assert X.passes({"ci_low": low, "ci_high": high}, valid) is want


def answers(right: int, valid: int = 5) -> list[dict]:
    return [{"answer": f"CWE-{i if i >= right else 79}", "type": "exact" if i < right else "unrelated",
             "format_valid": i < valid} for i in range(5)]


@pytest.mark.parametrize(("right", "code"), [(3, 0), (5, 3)])
def test_the_temperature_test_reads_the_right_files(right, code, monkeypatch, tmp_path, capsys):
    """v24 has 30 of 100 mixed prompts at 0.6. The quote model has 100 at 1.0 in the first case, none in the second."""
    monkeypatch.setattr(X.M, "ROOT", tmp_path)
    monkeypatch.setattr(X.M, "eval_dir", lambda d, s: tmp_path / f"outputs/m6/eval/{d}_{s}")
    monkeypatch.setattr(X.M, "read_eval", lambda f, task: [json.loads(x) for x in (f / f"{task}.jsonl").open()])
    after = 100 if right == 3 else 0
    for name, warm, mixed in (("v24_42", False, 30), ("quote_42", False, 10), ("quote_42_t1", True, after)):
        folder = tmp_path / "outputs/m6/eval" / name
        folder.mkdir(parents=True)
        sampling = X.open_pools.GRPO_SAMPLING if warm else X.open_pools.GRPO_SAMPLING | {"temperature": 0.6}
        cfg = {"adapter": name[:5], "sampling": sampling, "config_hash": name}
        (folder / "config.json").write_text(json.dumps(cfg))
        rows = [{"id": f"p{i:03d}", "outcome_4096": o} for i in range(100) for o in answers(3 if i < mixed else 5)]
        (folder / "sft-choice.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert X.temperature_test() == code
    assert ("PASSED" in capsys.readouterr().out) == (code == 0)


def test_split_by_format():
    def row(i, right, valid, kind="unrelated", finish="stop"):
        text = "<think>a</think>\n" + "so it is " * (not valid) + "<answer>b</answer>"
        return {"id": i, "score_4096": right, "finish": finish, "outcome_4096": {"format_valid": valid, "type": kind},
                "completion": text if finish == "stop" else "<think>a"}

    mine = [row("a", 1.0, True, "exact"), row("a", 0.0, True), row("a", 0.0, True, "invalid"),
            row("b", 1.0, False, "exact"), row("b", 0.0, False, "invalid", "length")]
    other = [row("a", 1.0, True, "exact"), row("a", 0.0, True), row("b", 0.0, True), row("b", 0.0, True)]
    v = X.by_format(mine, other)
    assert (v["answers"], v["cut"], v["valid"], v["all"], v["strict"]) == (5, 1, 0.6, 0.4, 0.2)
    assert (v["in_valid"], v["in_rest"], v["in_existing"]) == pytest.approx((1 / 3, 1 / 2, 2 / 3))
    assert v["explains"] == 1  # the answer that was cut has no answer tag
    assert v["same"] == 0.5  # only prompt a has valid answers
    assert math.isnan(X.by_format(other, mine)["in_rest"])
