"""D77 toy sentences (made up, no trace text): what is read from each sentence and whether it holds in the pinned graph."""
# ruff: noqa: E501

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
if not (ROOT / "data").exists():
    pytest.skip("pinned data not present", allow_module_level=True)
try:
    import m5_v22_rules as Q
except (FileNotFoundError, ModuleNotFoundError) as e:
    pytest.skip(f"pinned data or modules not present: {e}", allow_module_level=True)


def read(text, chosen):
    return {(c["low"], c["up"], c["false"]) for c in Q.multi_id_claims(text, chosen)["claims"]}


CASES = [
    ("CWE-120 and CWE-787 are children of CWE-119.", "CWE-119", {("CWE-120", "CWE-119", False), ("CWE-787", "CWE-119", False)}),
    ("CWE-416 and CWE-787 are children of CWE-476.", "CWE-476", {("CWE-416", "CWE-476", True), ("CWE-787", "CWE-476", True)}),
    ("CWE-191 (Integer Underflow) is a child of CWE-190 (Integer Overflow or Wraparound).", "CWE-190", {("CWE-191", "CWE-190", True)}),
    ("CWE-190 is the parent of CWE-680.", "CWE-190", {("CWE-680", "CWE-190", False)}),
    ("CWE-119 is broader than CWE-125.", "CWE-125", {("CWE-125", "CWE-119", False)}),
    ("Candidates are CWE-89 (SQL Injection) and its child CWE-564 (SQL Injection: Hibernate).", "CWE-89", {("CWE-564", "CWE-89", False)}),
    ("Candidates are CWE-94 (Code Injection) and its parent CWE-74 (Injection), or CWE-78 (OS Command Injection).", "CWE-94", {("CWE-94", "CWE-74", False)}),
    ("Candidates are T1110 (Brute Force) and its children T1110.001 (Password Guessing) and T1003.001 (LSASS Memory).", "T1110", {("T1110.001", "T1110", False), ("T1003.001", "T1110", True)}),
    ("Children of CWE-119 (e.g., CWE-125, CWE-89) need more detail.", "CWE-119", {("CWE-125", "CWE-119", False), ("CWE-89", "CWE-119", True)}),
    ("A narrower child like CWE-23 (Relative Path Traversal) or CWE-79 (XSS) would need more.", "CWE-22", {("CWE-23", None, False), ("CWE-79", None, True)}),
    ("CWE-200 (Exposure) is the broad parent; CWE-79 (XSS) is a more specific child about scripts.", "CWE-200", {("CWE-79", None, True)}),
    ("CWE-22 (Path Traversal) as the broad parent, or CWE-23 (Relative Path Traversal) as a more specific child.", "CWE-22", {("CWE-23", None, False)}),
    ("The broader CWE-94 fits rather than a more specific child such as CWE-89.", "CWE-94", {("CWE-89", None, True)}),
    ("CWE-79 is not a child of CWE-89.", "CWE-89", set()),
    ("T1082 fits better than T1083, and a sub-technique (T1082 has none) is not needed.", "T1082", set()),
    ("The text supports the broader CWE-119 rather than CWE-125.", "CWE-119", set()),
    ("A child such as CWE-23 is possible, and CWE-79 is unrelated.", "CWE-22", {("CWE-23", None, False)}),
    # amendment 1
    ("Candidates are CWE-89 (SQL Injection) and its child CWE-564 (SQL Injection: Hibernate), or CWE-79 (XSS).", "CWE-89", {("CWE-564", "CWE-89", False)}),
    ("Candidates are T1110 (Brute Force), with child T1110.001 (Password Guessing), and T1003 (OS Credential Dumping).", "T1110.001", {("T1110.001", None, False)}),
    ("Candidates are T1110 and its children T1110.001 and T1110.002, or T1003.", "T1110", {("T1110.001", "T1110", False), ("T1110.002", "T1110", False)}),
    ("Children such as CWE-23, CWE-36, or CWE-79 need more detail than CWE-22.", "CWE-22", {("CWE-23", None, False), ("CWE-36", None, False), ("CWE-79", None, True)}),
    ("CWE-89 is chosen over a child such as CWE-79 or CWE-22.", "CWE-89", {("CWE-79", None, True), ("CWE-22", None, True)}),
]


@pytest.mark.parametrize(("text", "chosen", "want"), CASES)
def test_reads_relations(text, chosen, want):
    assert read(text, chosen) == want


def test_unparsed_is_counted_not_flagged():
    r = Q.multi_id_claims("The text supports the broader CWE-119 rather than CWE-125.", "CWE-119")
    assert r["sentences"] == 1 and len(r["unparsed"]) == 1 and not r["claims"]
