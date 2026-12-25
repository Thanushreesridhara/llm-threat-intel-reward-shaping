"""The split into always, sometimes and never right, on made-up answers. No GPU, no data."""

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
