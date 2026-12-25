"""What kind of answer a completion gives, relative to the gold ID in the pinned graph.

The ID is read with the evaluation parser (docs/answer_schema.md). The type is the tier that arm C would pay for it, so
the two can never disagree. `invalid` covers both an ID that is not an active entry of the pinned version and no ID at
all; `invalid_id` marks only the first, for the invalid-ID rate. `near` marks an unrelated answer that shares a tactic
or category.
"""

from collections import Counter
from collections.abc import Mapping

import networkx as nx

from ctirl.rewards import ontology
from ctirl.rewards.cwe import reward_ontology_cwe
from ctirl.rewards.format import VALID, reward_format
from ctirl.rewards.graph import is_active, normalise_id
from ctirl.rewards.parsing import eval_prediction

TYPES = ("exact", "parent", "child", "sibling", "unrelated", "invalid")
_TIER = {
    ontology.EXACT: "exact", ontology.PARENT: "parent", ontology.CHILD: "child", ontology.SIBLING: "sibling",
    ontology.SHARED_TACTIC: "unrelated", ontology.DISCONNECTED: "unrelated", ontology.INVALID: "invalid",
}
_REWARD = {"attack": ontology.reward_ontology_attack, "cwe": reward_ontology_cwe}


def answer_type(prediction: str | None, gold: str, family: str, graph: nx.DiGraph) -> str:
    if not is_active(graph, normalise_id(gold)):
        raise ValueError(f"gold ID {gold!r} is not an active entry of the pinned version")
    return _TIER[_REWARD[family](prediction, gold, graph)]


def outcome(completion: str, item: dict, graphs: Mapping[str, nx.DiGraph]) -> dict:
    family, graph = item["family"], graphs[item["family"]]
    found = eval_prediction(completion, family)
    answer = None if found is None else normalise_id(found)
    kind = answer_type(answer, item["gold"], family, graph)
    credit = _REWARD[family](answer, item["gold"], graph)
    return {"answer": answer, "type": kind, "near": credit == ontology.SHARED_TACTIC,
            "invalid_id": kind == "invalid" and answer is not None, "format_valid": reward_format(completion) == VALID}


def shares(outcomes: list[dict]) -> dict:
    """Shares of all outputs: one per type, plus the invalid-ID rate, no answer, and format validity."""
    n, kinds = len(outcomes), Counter(o["type"] for o in outcomes)
    invalid_id = sum(o["invalid_id"] for o in outcomes)
    return {t: kinds[t] / n for t in TYPES} | {
        "invalid_id_rate": invalid_id / n, "no_answer": (kinds["invalid"] - invalid_id) / n,
        "unrelated_but_near": sum(o["near"] for o in outcomes) / n,
        "format_valid": sum(o["format_valid"] for o in outcomes) / n, "outputs": n}
