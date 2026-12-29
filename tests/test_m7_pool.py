"""M7: the pruned pool, both versions of R read from their file, owner decisions. Made-up rollouts; no GPU, no real prompt."""
# ruff: noqa: E501

import contextlib
import json
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import tiny_grpo as tiny

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import m7_control_r as R  # noqa: E402, N812
import m7_pool as P  # noqa: E402, N812

from ctirl.rewards import ontology  # noqa: E402

ITEMS = tiny.items(60)


def rollouts(right: int = 5) -> dict:
    """8 answers for each prompt; the first `right` prompts are always right. Prompts differ in how often an answer earns credit."""
    rng, out = random.Random(0), {}
    for n, i in enumerate(ITEMS):
        ids = tiny.ANSWERS[i["family"]]
        picks = [ids[0]] * 8 if n < right else rng.choices(ids, weights=[2, 3 * (n % 2), 1, 1, 3, 1], k=8)
        out[i["id"]] = (i["family"], i["gold"], [tiny.answer(x) for x in picks])
    return out


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=root, check=True, capture_output=True)


def approval(number: str, words: str) -> str:
    return f"| {number} | APPROVED: {words} | Owner |"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A scratch repository with a decision, and a pool of 60 made-up prompts behind open_pools.load."""
    git(tmp_path, "init", "-q")
    rows = [approval("D1", P.GO_FREEZE), "| D3 | GRPO training still needs the owner's go | Owner / Claude |"]
    (tmp_path / "DECISIONS.md").write_text("\n".join(rows) + "\n")
    git(tmp_path, "add", "DECISIONS.md")
    git(tmp_path, "commit", "-qm", "x")
    monkeypatch.setattr(P.open_pools, "load", lambda task: {"grpo-train": ITEMS}[task])
    monkeypatch.setattr(P, "MIN_KEPT", 50)
    return tmp_path


def test_only_a_committed_decision_of_the_owner_counts(repo):
    assert P.approved("D1", P.GO_FREEZE, repo)
    assert not any(P.approved(d, P.GO_FREEZE, repo) for d in (None, "", "D3", "D4", "1", "D"))
    (repo / "DECISIONS.md").write_text(approval("D4", P.GO_FREEZE) + "\n")
    assert not P.approved("D4", P.GO_FREEZE, repo)
    git(repo, "commit", "-qam", "y")
    assert P.approved("D4", P.GO_FREEZE, repo) and not P.approved("D1", P.GO_FREEZE, repo)
    for path in ("m7_pool.py", "m7_grpo.py"):  # nothing up to D97 approves anything that these scripts start
        for words in re.findall(r'^GO_\w+ = "(.+?)"', (ROOT / "scripts" / path).read_text(), re.MULTILINE):
            assert not [n for n in P.standing(words, ROOT) if int(n[1:]) <= 97]


GO = "freeze the pruned GRPO pool"
REFUSED = {
    "a negation": f"| D5 | NOT APPROVED: {GO} | Owner |",
    "another negation": f"| D5 | APPROVED: do not {GO} | Owner |",
    "a negation behind it": f"| D5 | APPROVED: {GO}, but not yet | Owner |",
    "a quotation": f'| D5 | The words "APPROVED: {GO}" are needed here | Owner |',
    "a quotation of the words alone": f'| D5 | APPROVED: "{GO}" | Owner |',
    "the owner has not decided": f"| D5 | APPROVED: {GO} | Owner to decide |",
    "the owner decides later": f"| D5 | APPROVED: {GO} | Claude; the owner decides |",
    "not the owner alone": f"| D5 | APPROVED: {GO} | Owner / Claude |",
    "the old form": f"| D5 | {GO} | Owner |",
    "a longer text": f"| D5 | Decided today. APPROVED: {GO} | Owner |",
    "a wider scope": f"| D5 | APPROVED: {GO} and start | Owner |",
    "a narrower scope": "| D5 | APPROVED: freeze the pruned | Owner |",
    "crossed out": f"| D5 | ~~APPROVED: {GO}~~ | Owner |",
    "an example in a code block": f"```\n| D5 | APPROVED: {GO} | Owner |\n```",
    "a comment": f"<!-- not yet\n| D5 | APPROVED: {GO} | Owner |\n-->",
    "a quoted line": f"> | D5 | APPROVED: {GO} | Owner |",
    "withdrawn": f"| D5 | APPROVED: {GO} | Owner |\n| D6 | WITHDRAWN: {GO} | Owner |",
    "withdrawn in other words around it": f"| D5 | APPROVED: {GO} | Owner |\n| D6 | **Withdrawn: `{GO}`**, the prompts have changed | Owner / Claude |",
    "two rows with one number": f"| D5 | APPROVED: {GO} | Owner |\n| D5 | Something else | Owner |",
}


@pytest.mark.parametrize("case", REFUSED)
def test_only_the_fixed_form_is_an_approval(repo, case):
    (repo / "DECISIONS.md").write_text(f"| # | Decision | Reason |\n|---|---|---|\n{REFUSED[case]}\n")
    git(repo, "commit", "-qam", "y")
    assert P.approved("D5", P.GO_FREEZE, repo) is False


def test_an_approval_stands_until_its_own_scope_is_withdrawn_and_can_be_given_again(repo):
    decide(repo, approval("D4", OTHER), approval("D5", GO), f"| D6 | WITHDRAWN: {OTHER} | Owner |")
    assert P.approved("D5", GO, repo) and P.approved("D1", GO, repo) and not P.approved("D4", OTHER, repo)
    decide(repo, f"| D7 | WITHDRAWN: {GO} | Owner |", approval("D8", GO))
    assert [P.approved(d, GO, repo) for d in ("D1", "D5", "D7", "D8")] == [False, False, False, True]


OTHER = "go for the made-up test and its two repeats"
SUSPENDED = {  # what an owner's row after D5 can say. Nobody has to find the right word: naming the approval is enough
    **{x: f"| D6 | {x} | Owner |" for x in (
        "D5 is withdrawn, no runs", "WITHDRAWN: D5", "Ignore D5", "D5 is rejected", "Halt D5", "D5 is postponed", "D5 was a mistake", "Not D5", "I changed my mind about D5",
        "D5: hold off", "Please read D5 again", "Decision 5 is out", "D4 and 5 are out", "D3, D4, 5 and 7: no", "D3/5 are off", "D4 to D6 are off", "D3–D6 are off", "d05 is off",
        "D5's reasons have changed", "D5\u2019s reasons have changed", "Decisions 4 and 5 are off", "#5 is off", "Approval 5 is off", "decision no. 5 is off", "Decision No 5", "decision number 5",
        "decision #5", "Approvals 4, 5 and 6", "approvals #4/#5", "No. 5 is off", "Nos. 4 and 5", "Rows 3\u20136", "decisions 3 to 6", "Decision: 5", "D-5", "D.5", "(D5)", "D5-D6", "D 5",
        "approval nr. 5", "the D5 approval", "D4 & D5", "D4 or D5",
        "The pool was frozen as approved in D5", "REJECTED: APPROVED: something in D5", f"I take back: {GO}", f"NOT APPROVED: {GO}")},
    "in small letters": "| D6 | d5 is off | owner |",
    "with Claude": "| D6 | D5 is off | Owner / Claude |",
    "in the form of the longer rows": "| D6 | **D5 is off, 2026-12-30** (owner). The pool stays as it is. | The prompts have changed. |",
    "far down in a long row": "| D6 | " + "The figures of the second run are in the report of the reviewer. " * 5 + "| They no longer fit D5. Owner |",
    "outside the table": "D5 is off.",
    "almost the fixed form": f"| D6 | APPROVED: {OTHER} instead of D5 | Owner, today |",
}
STANDS = {
    "another approval": "| D6 | D4 is withdrawn | Owner |",
    "another approval, by its words": f"| D6 | WITHDRAWN: {OTHER} | Owner |",
    "longer words that begin with these": f"| D6 | NOT APPROVED: {GO}-2 | Owner |",
    "a longer number": "| D6 | D55 is withdrawn | Owner |",
    "longer numbers in other forms": "| D6 | Decisions 50 and 51, #55, approval 15 and decision no. 5000 are off | Owner |",
    "a number that is none of a decision": "| D6 | 5 seeds, 0.5 points, step 5, version 5 and 5% stay | Owner |",
    "a report of Claude": "| D6 | **Checked with D5.** The clustered version is not allowed; the owner has the numbers | Claude, on the rules of D90 |",
    "a decision of the owner on something else": "| D6 | The limit of 95% does not hold for C1 | Owner |",
    "another approval that names it": approval("D6", "go on with M7 with changed conditions 0123456789ab to ba9876543210, because the code of D5 was withdrawn"),
    "the same approval once more": approval("D6", GO),
}


@pytest.mark.parametrize("case", SUSPENDED)
def test_any_later_row_of_the_owner_that_names_an_approval_suspends_it(repo, case):
    decide(repo, approval("D4", OTHER), approval("D5", GO))
    assert P.approved("D5", GO, repo)
    decide(repo, SUSPENDED[case])
    assert not P.approved("D5", GO, repo)
    decide(repo, approval("D8", GO))
    assert P.approved("D8", GO, repo) and not P.approved("D5", GO, repo)  # a new row counts, the old one does not come back


@pytest.mark.parametrize("case", STANDS)
def test_a_row_that_does_not_name_it_or_is_an_approval_itself_suspends_nothing(repo, case):
    decide(repo, "| D2 | WITHDRAWN: D5 | Owner |", approval("D4", OTHER), approval("D5", GO), STANDS[case])  # an earlier row cannot suspend it
    assert P.approved("D5", GO, repo)


def test_a_step_is_not_mistaken_for_another_one(repo):
    words = "go on with M7 after the KL stop in C_42 at step 3"
    decide(repo, approval("D5", words), f"| D6 | NOT APPROVED: {words}0 | Owner |", f"| D7 | NOT APPROVED: {words}, time 2 | Owner |")
    assert P.approved("D5", words, repo)
    decide(repo, f"| D8 | NOT APPROVED: {words}, sorry | Owner |")
    assert not P.approved("D5", words, repo)


@pytest.mark.parametrize("row", ["| D6 | STOP M7 | Owner |", "| D6 | Stop M7, there is no power on Friday | Owner |", "| D6 | **STOP M7**, 2026-12-30 (owner) | The prompts have changed |",
                                 "| STOP M7 | Owner |", "| D6 | stop the M7 runs | owner |", "| D6 | For all runs: STOP M7 | Owner |", "STOP M7", "| D6 | STOP M7 | Claude |"])
def test_stop_m7_holds_until_a_later_resume_in_the_fixed_form(repo, row):
    assert P.stopped(repo) is None
    decide(repo, "| D5 | RESUME M7 | Owner |", row)
    assert "| Dnn | RESUME M7 | Owner |" in P.stopped(repo)
    for n, text in enumerate(("| D{} | resume M7 | Owner |", "| D{} | RESUME M7 if the checks pass | Owner |", "| D{} | RESUME M7 | Claude |", "| D{} | RESUME M7 | Owner to decide |", "> | D{} | RESUME M7 | Owner |",
                              "```\n| D{} | RESUME M7 | Owner |\n```", "<!--\n| D{} | RESUME M7 | Owner |\n-->", "| D3 | RESUME M7 | Owner |", "| D{} | APPROVED: RESUME M7 | Owner |")):
        decide(repo, text.format(10 + n))  # D3 is taken already
        assert P.stopped(repo), text
    with (repo / "DECISIONS.md").open("a") as f:
        f.write("| D30 | RESUME M7 | Owner |\n")
    assert P.stopped(repo)  # not committed
    git(repo, "commit", "-qam", "z")
    assert P.stopped(repo) is None and P.approved("D1", GO, repo)  # what was approved before still is
    with (repo / "DECISIONS.md").open("a") as f:
        f.write(row + "\n")
    assert P.stopped(repo)  # a stop counts as soon as it is written


def test_nothing_is_checked_or_frozen_while_m7_is_stopped(repo, monkeypatch, capsys):
    monkeypatch.setattr(P, "ROOT", repo)
    decide(repo, "| D6 | STOP M7 | Owner |")
    assert P.main(["prune", "--freeze", "D1"]) == 3
    assert capsys.readouterr().out.startswith("STOP AND ASK: ")


def test_rows_that_only_speak_of_stopping_do_not_stop_m7(repo):
    decide(repo, "| D6 | The stop rules of M7 stay as they are | Owner |", "| D7 | M7 stops after seed 42 | Owner |", "| D8 | Stop the pilot | Owner |")
    assert P.stopped(repo) is None


def test_in_the_real_log_the_approvals_of_model_a_and_of_the_pool_stand():
    text = (ROOT / "DECISIONS.md").read_text().split("| D104 |")[0]
    assert {a.number for a in P.approvals(text) if not a.taken_back} >= {"D101", "D103"}  # D102 names D101 and speaks of the owner, but is not the owner's


def test_a_withdrawal_that_is_written_but_not_committed_counts_already(repo):
    with (repo / "DECISIONS.md").open("a") as f:
        f.write("| D6 | D1 is withdrawn | Owner |\n")
    assert not P.approved("D1", GO, repo)


def test_the_pool_script_stops_and_asks_if_an_approval_was_taken_back(repo, monkeypatch, capsys):
    monkeypatch.setattr(P, "ROOT", repo)
    sft_model(repo, "v24_42")
    decide(repo, approval("D5", "Model A is v24_42"), "| D6 | D1 is withdrawn | Owner |")
    assert P.main(["prune", "--model-a", "D5", "--freeze", "D1"]) == 3
    out = capsys.readouterr().out
    assert out.startswith("STOP AND ASK: ") and "D1" in out and "D6" in out and P.row_of_approval(GO) in out
    decide(repo, "| D1 | a second row with this number | Owner |")
    assert P.main(["prune", "--freeze", "D1"]) == 3 and "D1" in capsys.readouterr().out
    decide(repo, approval("D7", GO), "| D8 | I withdraw D5 | Owner |")
    monkeypatch.setattr(P, "temperature_test", lambda: True)
    assert P.main(["prune", "--model-a", "D5"]) == 3
    out = capsys.readouterr().out
    assert out.startswith("STOP AND ASK: ") and "D5" in out and "D8" in out and P.row_of_approval("Model A is v24_42") in out


def decide(repo: Path, *rows: str) -> None:
    with (repo / "DECISIONS.md").open("a") as f:
        f.writelines(row + "\n" for row in rows)
    git(repo, "commit", "-qam", "z")


def sft_model(repo: Path, name: str) -> Path:
    folder = repo / f"outputs/m6/sft/{name}/adapter"
    folder.mkdir(parents=True)
    (folder / "adapter_model.safetensors").write_bytes(name.encode())
    (folder / "adapter_config.json").write_text('{"r": 16}')
    return folder


def test_model_a_is_the_seed_42_model_of_a_clear_winner_or_the_one_that_the_owner_names(repo):
    def refused(*decision):
        with pytest.raises(SystemExit, match="no Model A"):
            P.model_a(*(decision or [None]), repo)

    refused()
    for name in ("quote_42", "quote_1337", "v24_42"):
        folder = sft_model(repo, name)
    choice = repo / "outputs/m6/choice_result.json"
    for result in ({"winner": "quote", "clear": False}, {"winner": None, "clear": True}):
        choice.write_text(json.dumps(result))
        refused()
    decide(repo, "| D23 | not Model A is v24_42 but Model A is quote_42 | Owner |", "| D24 | the owner's go | Owner |",  # behind D20 it would take it back
           approval("D20", "Model A is v24_42"), "| D21 | APPROVED: Model A is v24_42 | Claude |", approval("D22", "Model A is quote_1337"))
    v24 = ("outputs/m6/sft/v24_42/adapter", P.open_pools.sha(b"v24_42"))
    assert P.model_a("D20", repo) == v24
    for decision in ("D21", "D22", "D23", "D24", "D25"):  # not the owner's, another seed, two names, no name, no such decision
        refused(decision)
    choice.write_text('{"winner": "quote", "clear": true}')
    assert P.model_a(None, repo) == ("outputs/m6/sft/quote_42/adapter", P.open_pools.sha(b"quote_42")) and P.model_a("D20", repo) == v24
    refused("D21")  # a decision that does not count is not passed over in silence
    (folder.parent / "runs.jsonl").write_text('{"adapter_sha256": "another", "config_hash": "x"}\n')
    with pytest.raises(SystemExit, match="not the adapter"):
        P.model_a("D20", repo)


def test_rollouts_of_other_settings_models_or_prompts_are_refused(tmp_path):
    shared = P.open_pools.GRPO_SAMPLING
    cfg = {"system": "adapter", "samples": 8, "sampling": shared, "sampling_seed": 1000, "cap": 4096, "limit": None, "adapter": {"adapter_sha256": "a"},
           "pool_ids_sha256": {"grpo-train": P.open_pools.id_hash(i["id"] for i in ITEMS)}}
    rows = [{"id": k, "mode": "sampled", "sample": n, "completion": c, "gold": "WRONG"} for k, v in rollouts().items() for n, c in enumerate(v[2])]

    def read(cfg=cfg, rows=rows, long=frozenset({"p007"})):
        (tmp_path / "config.json").write_text(json.dumps(cfg))
        (tmp_path / "grpo-train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        return P.read_rollouts(tmp_path, ITEMS, "a", set(long))

    short = {k: v for k, v in rollouts().items() if k != "p007"}
    assert read(rows=rows[::-1], long=())[0] == rollouts()  # labels from the pool, answers in the order of the samples
    assert read()[0] == short  # the long prompts were answered as well: they are left out here
    filtered = cfg | {"prompt_tokens_max": 1536}
    assert read(filtered, [r for r in rows if r["id"] != "p007"])[0] == short  # run_eval.py left them out
    with pytest.raises(SystemExit, match="8 answers"):  # it left out another prompt than the long one
        read(filtered, [r for r in rows if r["id"] != "p008"])
    with pytest.raises(SystemExit, match="8 answers"):  # one is missing although nothing was to be left out
        read(rows=[r for r in rows if r["id"] != "p007"])
    for change in ({"samples": 5}, {"cap": 1024}, {"limit": 100}, {"system": "b1"}, {"sampling": shared | {"temperature": 1.2}}, {"prompt_tokens_max": 1024}, {"prompt_tokens_min": 1536}):
        with pytest.raises(SystemExit, match="other settings"):
            read(cfg | change)
    for change in ({"sampling_seed": 42}, {"sampling_seed": 1001}, {"sampling_seed": None}):
        with pytest.raises(SystemExit, match="other settings.*sampling_seed"):  # D100: the pruning rollouts use 1000
            read(cfg | change)
    with pytest.raises(SystemExit, match="other settings.*sampling_seed.*42"):  # run_eval.py names its seed only if it is not 42
        read({k: v for k, v in cfg.items() if k != "sampling_seed"})
    with pytest.raises(SystemExit, match="not from Model A"):
        read(cfg | {"adapter": {"adapter_sha256": "b"}})
    with pytest.raises(SystemExit, match="other prompts"):
        read(cfg | {"pool_ids_sha256": {"grpo-train": "x"}})
    with pytest.raises(SystemExit, match="8 answers"):
        read(rows=rows[1:])


def test_the_seed_of_the_pruning_rollouts_is_the_one_that_their_runner_uses():
    assert re.findall(r"--sampling-seed (\d+)", (ROOT / "scripts/m7_prune.sh").read_text()) == ["1000"]


def test_the_whole_command_from_the_rollouts_to_the_frozen_pool(repo, monkeypatch, capsys):
    import run_eval

    for f in (*P.RULES, "scripts/open_pools.py", "scripts/run_eval.py"):
        (repo / f).parent.mkdir(exist_ok=True)
        shutil.copy2(ROOT / f, repo / f)
    git(repo, "add", "scripts")
    sft_model(repo, "quote_42")
    (repo / "outputs/m6/choice_result.json").write_text('{"winner": "quote", "clear": false}')
    decide(repo, approval("D20", "Model A is quote_42"))
    cfg = {"system": "adapter", "samples": 8, "sampling": P.open_pools.GRPO_SAMPLING, "sampling_seed": 1000, "cap": 4096, "limit": None, "prompt_tokens_max": 1536,
           "adapter": {"adapter_sha256": P.open_pools.sha(b"quote_42")}, "pool_ids_sha256": {"grpo-train": P.open_pools.id_hash(i["id"] for i in ITEMS)}}
    (repo / "prune").mkdir()
    (repo / "prune/config.json").write_text(json.dumps(cfg))
    rows = [{"id": k, "mode": "sampled", "sample": n, "completion": c} for k, v in rollouts().items() if k != "p007" for n, c in enumerate(v[2])]
    (repo / "prune/grpo-train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(P, "ROOT", repo)
    monkeypatch.setattr(P, "tokenizer", lambda: None)
    monkeypatch.setattr(P, "too_long", lambda items, tok: {"p007"})
    monkeypatch.setattr(P.A, "cut_completions", lambda prompts, limit: None)
    monkeypatch.setattr(run_eval, "pinned_graphs", lambda: tiny.GRAPHS)
    files, check = [repo / f for f in (P.POOL, P.CONTROL, P.MANIFEST)], [str(repo / "prune"), "--model-a", "D20"]
    for temperature, passed, stopped in ((1.0, False, True), (1.0, True, False), (0.6, False, False)):  # as in the evaluation: no test needed
        with monkeypatch.context() as m, contextlib.suppress(SystemExit):  # the command itself stops later: without a decision there is no Model A
            m.setitem(P.open_pools.GRPO_SAMPLING, "temperature", temperature)
            m.setattr(P, "temperature_test", lambda passed=passed: passed)
            P.main(check[:1])
        assert ("test of the training temperature (D93) has not passed" in capsys.readouterr().out) is stopped
    monkeypatch.setattr(P, "temperature_test", lambda: True)
    with pytest.raises(SystemExit, match="no Model A"):
        P.main(check[:1])
    assert P.main(check) == 1 and "the plan says 13" in capsys.readouterr().out
    monkeypatch.setattr(P, "LONG_PROMPTS", 1)
    with monkeypatch.context() as m:
        m.setattr(R, "DENSITY_POINTS", 0.0)
        assert P.main([*check, "--freeze", "D1"]) == 3 and "STOP AND ASK: neither version of R" in capsys.readouterr().out
    monkeypatch.setattr(R, "DENSITY_POINTS", 100.0)  # 54 prompts are too few for the real limits
    monkeypatch.setattr(R, "SIZE_SHARE", 100.0)
    assert P.main(check) == 0 and "60 prompts, 1 too long, 5 always right within 1024 tokens, 54 kept" in capsys.readouterr().out
    assert P.main([*check, "--freeze", "D20"]) == 1 and P.GO_FREEZE in capsys.readouterr().out
    for f in ("scripts/run_eval.py", "scripts/open_pools.py"):
        (repo / f).write_text("changed")
        assert P.main([*check, "--freeze", "D1"]) == 1 and f"not committed: {f}" in capsys.readouterr().out
        git(repo, "checkout", f)
    assert not any(f.exists() for f in files)  # nothing so far has written a file
    assert P.main([*check, "--freeze", "D1"]) == 0 and all(f.exists() for f in files)
    source = json.loads(files[2].read_text())["source"]
    assert (source["model_a"], source["model_a_decision"], source["too_long"]) == ("outputs/m6/sft/quote_42/adapter", "D20", 1)
    assert source["sampling"] == P.open_pools.GRPO_SAMPLING and source["sampling_seed"] == 1000
    git(repo, "add", P.MANIFEST)
    git(repo, "commit", "-qm", "freeze")
    assert "p007" not in {i["id"] for i in P.load(tiny.GRAPHS, repo)[0]}
    with pytest.raises(SystemExit, match="not overwritten"):
        P.main([*check, "--freeze", "D1"])


def test_the_file_of_r_gives_exactly_the_credits_of_the_approved_script():
    prompts = rollouts()
    found = P.section_3(prompts, tiny.GRAPHS)
    kept = {k: v for k, v in R.score_prompts(prompts, tiny.GRAPHS, False).items() if k in found["ids"]}
    assert len(kept) == 55 and found["always_right"] == 5
    control = json.loads(json.dumps(found["control"]))  # as read from the file
    seen = {}
    for version in R.VERSIONS:
        for seed in (42, 1337, 9001):
            want = R.rows_of_r(kept, version, seed, found["control"]["rates"], found["control"]["credits"], found["control"]["donors"])
            term = P.control_term(control | {"version": version}, tiny.GRAPHS, seed)
            for k in kept:
                family, gold, texts = prompts[k]
                got = term(completions=texts, gold_id=[gold] * 8, family=[family] * 8, prompt_id=[k] * 8, trainer_state=None)
                assert got == want[k].tolist()
                seen.setdefault((version, seed), []).extend(got)
    assert len({tuple(v) for v in seen.values()}) == 6  # versions and seeds are all different assignments
    with pytest.raises(SystemExit, match="no version"):
        P.control_term(control | {"version": None}, tiny.GRAPHS, 42)


def test_r_does_not_see_the_gold_id_of_a_wrong_answer():
    control = P.section_3(rollouts(), tiny.GRAPHS)["control"]
    for version in R.VERSIONS:
        term = P.control_term(control | {"version": version}, tiny.GRAPHS, 42)
        ask = {"completions": [tiny.answer("CWE-200")] * 3, "family": ["cwe"] * 3, "prompt_id": ["p007"] * 3}
        assert len(set(term(gold_id=["CWE-89", "CWE-74", "CWE-564"], **ask))) == 1
        assert term(gold_id=["CWE-200"] * 3, **ask) == [1.0] * 3


def test_the_arms_pay_the_same_except_for_a_wrong_but_valid_id():
    control = P.section_3(rollouts(), tiny.GRAPHS)["control"] | {"version": "even"}
    ids = [*tiny.ANSWERS["cwe"], "none"]
    texts = [*map(tiny.answer, ids), "<think> open"]
    ask = {"completions": texts, "gold_id": ["CWE-89"] * 8, "family": ["cwe"] * 8, "prompt_id": ["p001"] * 8}
    paid = {arm: [t(**ask) for t in P.rewards_of(arm, tiny.GRAPHS, control, 42)] for arm in P.G.ARMS}
    names = {arm: [t.__name__ for t in P.rewards_of(arm, tiny.GRAPHS, control, 42)] for arm in P.G.ARMS}
    assert all(len(v) == (2 if arm == "C2" else 3) for arm, v in paid.items())
    for arm, (form, ident, *brevity) in paid.items():
        assert form == paid["C"][0] and brevity in ([], [paid["C"][2]])
        assert (ident[0], ident[5:]) == (1.0, [-0.5] * 3)  # exact; invalid ID, no ID, never closed
        assert names[arm][0] == "format_term" and names[arm][1].startswith("id_")
    assert [paid[a][1][1:5] for a in ("Bp", "C", "Bpp")] == [[0.0] * 4, [0.5, 0.4, 0.15, 0.05], [0.5, 0.5, 0.0, 0.0]]
    assert paid["C1"] == paid["C"] and paid["C2"] == paid["C"][:2]
    assert paid["R"][1][1:5] == [R.credit("p001", x, 42, control["rates"]["cwe"]) for x in ids[1:5]]


def test_the_correlation_is_the_one_that_the_other_script_prints(tmp_path, monkeypatch, capsys):
    ontology.reset_missing_gold()  # it counts for the whole process, so also what other test files left behind
    prompts = rollouts()
    path = tmp_path / "r.jsonl"
    path.write_text("".join(json.dumps({"id": k, "completion": v[2], "gold_id": v[1]}) + "\n" for k, v in prompts.items()))
    monkeypatch.setattr(P.A, "load_attack_graph", lambda _: tiny.GRAPHS["attack"])
    monkeypatch.setattr(P.A, "load_cwe_graph", lambda _: tiny.GRAPHS["cwe"])
    monkeypatch.setattr(sys, "argv", ["m7_advantages.py", str(path)])
    P.A.main()
    total = capsys.readouterr().out.split("Total reward")[1].split("| Correlation of the advantages")[1]
    printed = float(re.search(r"\| not always exact \| ([\d.]+) ", total).group(1))
    assert P.shallow_correlation(prompts, tiny.GRAPHS) == pytest.approx(printed, abs=6e-4)


def test_below_3000_prompts_or_without_a_version_of_r_it_stops():
    found = {"ids": ["a"] * 2999, "control": {"version": "even"}}
    assert P.MIN_KEPT == 3000 and len(P.problems(found)) == 1 and not P.problems(found | {"ids": ["a"] * 3000})
    assert P.problems({"ids": ["a"] * 3000, "control": {"version": None}}) == ["neither version of R is within the limits"]


def test_training_gets_prompts_only_from_the_committed_frozen_pool(repo, monkeypatch):
    found = P.section_3(rollouts(), tiny.GRAPHS)
    found["control"]["version"] = "even"
    source = {"model_a": "m", "adapter_sha256": "a", "rollouts_sha256": "r", "samples": 8, "prompts": 60, "too_long": 0,
              "sampling": dict(P.open_pools.GRPO_SAMPLING), "texts_sha256": P.text_hash([i for i in ITEMS if i["id"] in found["ids"]])}
    with pytest.raises(SystemExit, match="not frozen"):
        P.load(tiny.GRAPHS, repo)
    manifest = P.freeze(found, source, "D1", repo)
    text = (repo / P.MANIFEST).read_text()
    assert not re.search(r"p\d{3}", text) and manifest["prompts"]["kept"] == 55 and manifest["control_r"]["version"] == "even"
    assert all((repo / f).stat().st_mode & 0o222 == 0 for f in (P.POOL, P.CONTROL))
    with pytest.raises(SystemExit, match="not overwritten"):
        P.freeze(found, source, "D1", repo)
    with pytest.raises(SystemExit, match="not frozen"):  # not committed yet
        P.load(tiny.GRAPHS, repo)
    git(repo, "add", P.MANIFEST)
    git(repo, "commit", "-qm", "freeze")
    items, control, _ = P.load(tiny.GRAPHS, repo)
    assert [i["id"] for i in items] == found["ids"] and all(i["prompt"] for i in items) and control == json.loads(json.dumps(found["control"]))

    def refused(match: str):
        with pytest.raises(SystemExit, match=match):
            P.load(tiny.GRAPHS, repo)

    (repo / P.MANIFEST).write_text(text.replace('"kept": 55', '"kept": 56'))
    refused("not frozen")
    (repo / P.MANIFEST).write_text(text)
    for f in (P.POOL, P.CONTROL):
        body = (repo / f).read_text()
        (repo / f).chmod(0o644)
        (repo / f).write_text(body + " ")
        refused("differs from its manifest")
        (repo / f).write_text(body)
    with monkeypatch.context() as m:
        m.setattr(P.open_pools, "load", lambda task: ITEMS[:-1])
        refused("not GRPO training prompts")
    with monkeypatch.context() as m:
        m.setattr(P, "MIN_KEPT", 3000)
        refused("stop and ask")
    with monkeypatch.context() as m:
        m.setitem(P.open_pools.GRPO_SAMPLING, "temperature", 1.2)  # pruning and training cannot differ
        refused("sampled in another way than training")
    with monkeypatch.context() as m:
        m.setattr(P.open_pools, "load", lambda task: [i | {"prompt": i["prompt"] + " so"} if i["id"] == "p021" else i for i in ITEMS])
        refused("not the same as when the pool was frozen")
        m.setattr(P, "text_hash", lambda items: source["texts_sha256"])
        m.setattr(P.open_pools, "load", lambda task: [i | {"gold": "CWE-9"} if i["id"] == "p021" else i for i in ITEMS])
        refused("1 gold IDs are not active")
    assert len(P.load(tiny.GRAPHS, repo)[0]) == 55


def test_the_pools_are_read_only_through_open_pools():
    for path in ("scripts/m7_pool.py", "scripts/m7_grpo.py", "scripts/m7_moved.py", "src/ctirl/train/grpo.py"):
        text = (ROOT / path).read_text()
        assert not re.search(r"data/m4|m4_pools|m4_dedup|pool_items|sealed|dev-accept", text, re.IGNORECASE), path
    assert re.findall(r"open_pools\.load\((.*?)\)", (ROOT / "scripts/m7_pool.py").read_text()) == ['"grpo-train"'] * 2


def test_the_temperature_test_is_the_one_of_d93(monkeypatch):
    asked = []
    for code, passed in ((0, True), (3, False), (1, False)):  # 3: it failed; 1: its answers are missing
        monkeypatch.setattr(P.subprocess, "run", lambda command, code=code, **k: asked.append(command) or subprocess.CompletedProcess(command, code))
        assert P.temperature_test() is passed
    assert asked[0] == [sys.executable, str(ROOT / "scripts/m6_mixed.py"), "--temperature-test"]
    assert '["--temperature-test"]' in (ROOT / "scripts/m6_mixed.py").read_text()


def test_the_prompt_is_the_one_of_the_evaluation():
    source = re.sub(r"\s+", " ", (ROOT / "scripts/run_eval.py").read_text())
    call = 'tok.apply_chat_template([*shots, {"role": "user", "content": i["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=True)'
    assert call in source  # if the evaluation changes its template call, this test fails
    try:
        tok = P.tokenizer()
    except Exception as e:
        pytest.skip(f"pinned tokenizer not present: {type(e).__name__}")
    text = "Which weakness is it?\n\nA flaw in <b>foo</b>."
    assert P.templated(tok, text) == eval(call, {"tok": tok, "shots": [], "i": {"prompt": text}})
    long = [{"id": "short", "prompt": "word " * 1500}, {"id": "long", "prompt": "word " * 1600}]
    assert P.too_long(long, tok) == {"long"}


def test_the_values_of_c_are_unchanged():
    from ctirl.rewards import ontology as o

    assert (o.EXACT, o.PARENT, o.CHILD, o.SIBLING, o.SHARED_TACTIC, o.SHARED_CATEGORY, o.INVALID) == (1.0, 0.5, 0.4, 0.15, 0.05, 0.05, -0.5)
    assert np.isclose(o.SHALLOW_PARENT_CHILD, 0.5)
