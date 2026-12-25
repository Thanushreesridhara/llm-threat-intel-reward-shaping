"""D86: the code-built reasoning. Made-up descriptions."""
# ruff: noqa: E501

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import m6_quote_set as Q  # noqa: E402

from ctirl.rewards.brevity import reward_brevity  # noqa: E402
from ctirl.rewards.format import VALID, reward_format  # noqa: E402
from ctirl.rewards.parsing import primary_id  # noqa: E402


@pytest.mark.parametrize("d,t,quote", [
    ("Foo 1.2 allows attackers to read files via a ../ in the name parameter.", 'It says "attackers to read files via" some path.', "attackers to read files via"),
    ("The tool `runs a scan` of the local Network.", "so it RUNS A SCAN OF THE local network here", "runs a scan` of the local Network"),  # case and marks of the description are kept
    ("Bug in lib/foo_bar.c:parse() lets users crash it.", "the parse lets users crash it", "lib/foo_bar.c:parse() lets users crash it"),  # no token is cut
    ("one two three four. x one two three five", "one two three", None),  # three words are not enough
    ("a b c d x a b c d", "a b c d", "a b c d"),
])
def test_quote(d, t, quote):
    q, ok = Q.quote_of(d, t)
    assert q in d and ok is (quote is not None) and (quote is None or q == quote)


def test_fallback():
    long = "Word " * 40 + "end. Next."
    assert Q.quote_of("It logs all keys of the user. More text follows.", "nothing shared") == ("It logs all keys of the user", False)
    assert len(Q.quote_of(long, "nothing")[0].split()) == 30
    assert Q.quote_of("Oh no. It reads version 1.2 of the file.", "zzz")[0] == "Oh no. It reads version 1.2 of the file"
    assert Q.quote_of("Steals data", "zzz") == ("Steals data", False)
    with pytest.raises(ValueError):
        Q.quote_of("The page prints <answer> to all of the users", "prints answer to all of the users")


def test_rows_keep_ids_order_and_answers():
    src = [{"id": i, "sample": s, "trace": f"<think>\n{t}\n</think>\n\n<answer>{a}</answer>"} for i, s, t, a in (
        ("B", 3, "steals the browser cookies of users", "T1539"), ("A", 0, "none", "CWE-79"), ("A", 5, "none", "CWE-79"))]
    items = {"B": {"gold": "T1539", "text": "X steals the browser cookies of users."}, "A": {"gold": "CWE-79", "text": "A page shows input unescaped."}}
    rows, ok = Q.rows_from(src, items, {"T1539": ["Steal Web Session Cookie"], "CWE-79": ["short", "XSS name"]})
    assert [(r["id"], r["sample"]) for r in rows] == [("B", 3), ("A", 0), ("A", 5)] and ok == [True, False, False] and rows[1]["trace"] == rows[2]["trace"]
    assert rows[0]["trace"] == '<think>\nThe text says: "steals the browser cookies of users". This matches T1539, Steal Web Session Cookie.\n</think>\n\n<answer>T1539</answer>'
    assert all(reward_format(r["trace"]) == VALID and reward_brevity(r["trace"]) == 0 for r in rows) and primary_id(rows[1]["trace"], "cwe") == "CWE-79"
    items["B"]["gold"] = "T1000"
    with pytest.raises(AssertionError):
        Q.rows_from(src, items, {"T1539": ["x"]})
