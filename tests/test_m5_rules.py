import sys

# ruff: noqa: E501
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
m5_rules = pytest.importorskip("m5_rules")


@pytest.fixture(scope="module")
def onto():
    try:
        return m5_rules.ontology()
    except Exception as e:  # raw data not present on this machine
        pytest.skip(f"pinned ontology not available: {e}")


def test_right_names_and_parents_pass(onto):
    t = "T1059.001 (PowerShell) is a sub-technique of T1059 (Command and Scripting Interpreter). CWE-79 (Cross-site Scripting) fits."
    f = m5_rules.judge_think(t)
    assert not f["bad_id"], f


def test_wrong_name_is_flagged(onto):
    assert m5_rules.wrong_names("T1095 (Non-Standard Port) is the fit.")
    assert not m5_rules.wrong_names("T1095 (Non-Application Layer Protocol) is the fit.")


def test_wrong_parent_is_flagged_and_questions_are_not(onto):
    assert m5_rules.wrong_parents("T1095 is a sub-technique of T1071.")
    assert not m5_rules.wrong_parents("T1020 is a sub-technique of T1041? No, it is its own technique.")


def test_unknown_id_is_flagged(onto):
    assert m5_rules.unknown_ids("CWE-99999 applies.") == ["CWE-99999"]


def test_loops():
    assert m5_rules.loop_flags(" ".join(["the same sentence again and again"] * 6))["run3"]
    assert not any(m5_rules.loop_flags("A short and varied explanation of one flaw in an input parser that skips a check.").values())


def test_relation_claims_and_new_filters(onto):
    assert m5_rules.wrong_relations("The candidates are CWE-295 (Improper Certificate Validation) and the more general CWE-297 (Host Mismatch).")
    assert not m5_rules.wrong_relations("The candidates are CWE-297 (Host Mismatch) and the more general CWE-295 (Improper Certificate Validation).")
    assert m5_rules.self_correction("It could be T1547.001 - no. The best fit is T1564.001.")
    assert m5_rules.self_correction("Actually, the better ID is CWE-79.")
    assert m5_rules.speculation("In older versions this was a different technique.")
    assert m5_rules.parent_called_most_specific("CWE-79 is the most specific fit.")


def test_round2_filters(onto):
    assert m5_rules.parent_without_children("CWE-129 is a parent that can lead to reads.")
    assert not m5_rules.parent_without_children("CWE-79 is a parent of CWE-80.")
    assert m5_rules.bad_descendants("More specific children of CWE-611 (e.g., CWE-918 SSRF) are not stated.")
    assert m5_rules.self_relations("CWE-352 and its child CWE-352 variants")
    assert m5_rules.narrower_child_chosen("A narrower child like CWE-918 has no detail, so the broader CWE-918 is supported.", "CWE-918")
    assert not m5_rules.narrower_child_chosen("No detail defines a narrower child, so the broader CWE-476 is supported.", "CWE-476")
    assert not m5_rules.narrower_child_chosen("T1059.001 is a narrower child of T1059 and fits the text.", "T1059.001")
    assert not m5_rules.self_relations("T1543.003 (a sub-technique of T1543) versus the broader T1543.")
    assert m5_rules.names_no_id("The broad class is supported.")
    assert m5_rules.first_person("I'll choose the broader ID.") and m5_rules.first_person("Let me check.")
    assert m5_rules.however_but("However, a. But b.") == 2
    assert m5_rules.boilerplate_no_child("No sub-technique detail is named, so the parent applies.", "T1041")
    assert not m5_rules.boilerplate_no_child("No sub-technique detail is named, so the parent applies.", "T1059")
    assert m5_rules.span4("the flaw is a buffer overflow in foo", "A buffer overflow in foo bar")
