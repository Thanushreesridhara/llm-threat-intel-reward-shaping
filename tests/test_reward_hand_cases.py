"""Thirty-five reward cases worked out by hand for the pinned ATT&CK v17.1 and CWE 4.17 releases (reports/M7_review.md).

The expected values were derived from the raw STIX and XML files and written down before the reward code was run on the
cases. The answers are made up; no case comes from a data pool. The last field is the fact that decides the value.
"""

from pathlib import Path

import pytest

from ctirl.rewards.composite import make_id_term
from ctirl.rewards.cwe import load_cwe_graph
from ctirl.rewards.graph import load_attack_graph

RAW = Path(__file__).resolve().parents[1] / "data/raw"
BUNDLE, RELEASE = RAW / "attack-17.1/enterprise-attack-17.1.json", RAW / "cwe-4.17/cwec_v4.17.xml.zip"
pytestmark = pytest.mark.skipif(not (BUNDLE.exists() and RELEASE.exists()), reason="pinned taxonomies not downloaded")


def done(answer: str) -> str:
    return f"<think>reasoning here</think>\n\n<answer>{answer}</answer>"


# family, gold ID, completion, expected ID term of C, B' and B'', reason
CASES = [
    ("attack", "T1003.001", done("T1003"), 0.5, 0.0, 0.5, "parent"),
    ("attack", "T1003", done("T1003.002"), 0.4, 0.0, 0.5, "child"),
    ("attack", "T1003.001", done("T1003.002"), 0.15, 0.0, 0.0, "sibling"),
    ("attack", "T1059.001", done("T1086"), -0.5, -0.5, -0.5, "revoked, although the gold ID replaced it"),
    ("attack", "T1574.001", done("T1574.002"), -0.5, -0.5, -0.5, "revoked, although it keeps its edge to the parent"),
    ("attack", "T1059", done("T1064"), -0.5, -0.5, -0.5, "deprecated, although it shares a tactic"),
    ("attack", "T1053.005", done("T1547.001"), 0.05, 0.0, 0.0, "different parents, persistence in common"),
    ("attack", "T1082", done("T1486"), 0.0, 0.0, 0.0, "discovery against impact"),
    ("attack", "T1059.001", done("CWE-79"), -0.5, -0.5, -0.5, "wrong family"),
    ("cwe", "CWE-89", done("T1059.001"), -0.5, -0.5, -0.5, "wrong family"),
    ("attack", "T1059.001", done("T1059.0011"), -0.5, -0.5, -0.5, "one digit too many, not shortened to a real ID"),
    ("attack", "T1059.001", done("https://attack.mitre.org/techniques/T1059/001"), 0.5, 0.0, 0.5,
     "the address form reads as T1059, the parent"),
    ("attack", "T1003", done("T1059.001, T1003"), 0.0, 0.0, 0.0, "only the first ID counts, and it shares no tactic"),
    ("attack", "T1003", "<think>x</think><answer>T1003</answer><answer>T1003</answer>", -0.5, -0.5, -0.5,
     "two answer blocks"),
    ("attack", "T1003", "<think>so <answer>T1003</answer>", -0.5, -0.5, -0.5, "the think block never closes"),
    ("attack", "T1003", "<think>draft <answer>T1059</answer></think><answer>T1003</answer>", 1.0, 1.0, 1.0,
     "only the block after the thinking counts"),
    ("cwe", "CWE-89", done("CWE-943"), 0.5, 0.0, 0.5, "parent in view 1000"),
    ("cwe", "CWE-89", done("CWE-74"), 0.5, 0.0, 0.5, "parent in view 1003, grandparent in view 1000: parent wins"),
    ("cwe", "CWE-89", done("CWE-564"), 0.4, 0.0, 0.5, "child"),
    ("cwe", "CWE-416", done("CWE-672"), 0.5, 0.0, 0.5, "parent in view 1003 and grandparent through CWE-825"),
    ("cwe", "CWE-416", done("CWE-415"), 0.15, 0.0, 0.0, "siblings with two common parents, CWE-672 and CWE-825"),
    ("cwe", "CWE-416", done("CWE-119"), 0.05, 0.0, 0.0, "grandparent through CWE-825, a Class and not a Pillar"),
    ("cwe", "CWE-190", done("CWE-191"), 0.15, 0.0, 0.0, "siblings under the Pillar CWE-682, which D29 keeps at 0.15"),
    ("cwe", "CWE-190", done("CWE-682"), 0.5, 0.0, 0.5, "the parent is a Pillar"),
    ("cwe", "CWE-121", done("CWE-119"), 0.05, 0.0, 0.0, "grandparent through CWE-787 and CWE-788"),
    ("cwe", "CWE-862", done("CWE-306"), 0.0, 0.0, 0.0, "only the Pillar CWE-284 in common"),
    ("cwe", "CWE-79", done("CWE-20"), 0.0, 0.0, 0.0, "only the Pillar CWE-707 in common"),
    ("cwe", "CWE-787", done("CWE-664"), 0.0, 0.0, 0.0, "three steps up"),
    ("cwe", "CWE-284", done("CWE-264"), -0.5, -0.5, -0.5, "a category, not a weakness"),
    ("cwe", "CWE-89", done("CWE-132"), -0.5, -0.5, -0.5, "deprecated weakness"),
    ("cwe", "CWE-89", done("cwe-089"), 1.0, 1.0, 1.0, "lower case and a leading zero"),
    ("cwe", "CWE-89", done("CWE\u201189"), -0.5, -0.5, -0.5, "non-breaking hyphen"),
    ("cwe", "CWE-89", done("CWE 89"), -0.5, -0.5, -0.5, "space instead of the hyphen"),
    ("cwe", "CWE-94", done("CWE-913"), 0.5, 0.0, 0.5, "second parent, in view 1000 only"),
    ("cwe", "CWE-89", done("none"), -0.5, -0.5, -0.5, "no ID"),
]


@pytest.fixture(scope="module")
def graphs():
    return {"attack": load_attack_graph(BUNDLE), "cwe": load_cwe_graph(RELEASE)}


@pytest.mark.parametrize("family,gold,completion,c,b_binary,b_shallow,reason", CASES,
                         ids=[f"case{number:02d}" for number in range(1, len(CASES) + 1)])
def test_hand_case(graphs, family, gold, completion, c, b_binary, b_shallow, reason):
    got = [make_id_term(arm, graphs)([completion], [gold], [family])[0] for arm in ("ontology", "binary", "shallow")]
    assert got == [c, b_binary, b_shallow], reason
