"""M7, scripts/m7_accept.py: go or no-go on Dev-Accept (docs/m7_accept_rule.md). Made-up items, runs and answers; no GPU."""
# ruff: noqa: E501

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # before m7_grpo keeps a copy of the environment

import numpy as np
import pytest
import tiny_grpo as tiny
import tiny_plan as plan

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import m7_accept as A  # noqa: E402, N812

X, G, P, O = A.X, A.G, A.P, A.open_pools  # noqa: E741
SEEDS = [42, 1337]
RUNS = [f"{a}_{s}" for s in SEEDS for a in ("Bp", "C", "R", "Bpp")] + ["C1_42", "C2_42"]
POOL = [i | {"dev": ("Dev-Select", "Dev-Accept")[n % 4 > 1]} for n, i in enumerate(tiny.items(500))]
ACCEPT = [i["id"] for i in POOL if i["dev"] == "Dev-Accept"]


# --- the rule ---------------------------------------------------------------------------------------------------------


def judged(lost: dict | None = None, valid: dict | None = None) -> dict:
    """Model A is right on the first 100 items. `lost`: how many of them a model gets wrong in every sample; `valid`: its valid formats."""
    base = np.array([1.0] * 100 + [0.0] * 150)
    shares = {A.MODEL_A: (base.tolist(), 1.0)}
    for name in RUNS:
        right = base.copy()
        right[: (lost or {}).get(name, 0)] = 0
        shares[name] = (right.tolist(), (valid or {}).get(name, 1.0))
    return A.judge(shares, SEEDS)


def test_equal_models_are_a_go_and_every_final_model_but_c1_needs_95_percent_valid_format():
    assert judged() == {"go": True, "valid_format": dict.fromkeys(RUNS, 1.0), "clearly_worse": {"Bp": False, "C": False}}
    for name in set(RUNS) - {"C1_42"}:  # C2, R and B'' count as well
        assert judged(valid={name: 0.95})["go"] and not judged(valid={name: 0.9496})["go"]


def test_the_valid_format_of_c1_is_reported_and_cannot_cause_a_no_go():
    for share in (0.9496, 0.403, 0.0):
        got = judged(valid={"C1_42": share})
        assert got["go"] and got["valid_format"]["C1_42"] == share
    assert not judged(valid={"C1_42": 0.403, "C2_42": 0.9496})["go"]  # the others keep the limit
    assert not judged(valid={"C1_42": 0.403}, lost={f"Bp_{s}": 4 for s in SEEDS})["go"]


def test_clearly_worse_means_that_the_whole_interval_is_below_0():
    # Without noise it is the t interval over 250 items. 3 lost items: -1.2 points, up to +0.16. 4 lost: -1.6, up to -0.03.
    for arm in ("Bp", "C"):
        for items, worse in ((3, False), (4, True)):
            got = judged(lost={f"{arm}_{s}": items for s in SEEDS})
            assert got["go"] is not worse and got["clearly_worse"] == {"Bp": False, "C": False} | {arm: worse}
    assert judged(lost={"C_42": 30, "C_1337": 0})["go"]  # one bad seed of two: the interval over seeds is wide
    others = [n for n in RUNS if n.rsplit("_", 1)[0] not in ("Bp", "C")]
    assert judged(lost=dict.fromkeys(others, 100))["go"]  # the rule asks this only of B' and C


# --- the whole command ------------------------------------------------------------------------------------------------


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=root, check=True, capture_output=True)


def adapter(folder: Path) -> str:
    folder.mkdir(parents=True)
    (folder / "adapter_model.safetensors").write_bytes(str(folder.parent.name).encode())
    (folder / "adapter_config.json").write_text('{"r": 16}')
    return hashlib.sha256(str(folder.parent.name).encode()).hexdigest()


def decide(root: Path, *rows: str) -> None:
    (root / "DECISIONS.md").write_text((root / "DECISIONS.md").read_text() + "".join(r + "\n" for r in rows))
    git(root, "commit", "-qam", "y")


def not_finite(root: Path, name: str, allowed: str = "") -> None:
    log = root / f"outputs/m7/runs/{name}/runs.jsonl"
    log.write_text(log.read_text().replace('"finite_weights": true', '"finite_weights": false'))
    if allowed:  # the number of the owner's decision to go on
        decide(root, plan.approval(allowed, X.GO_ON.format(name)))


class LLM:
    """Stands in for vLLM. `wrong[model]`: how many Dev-Accept items it gets wrong; `broken`: a broken format in 1 of 5 samples."""

    asked, wrong, broken, crash = [], {}, set(), None

    def __init__(self, **kwargs):
        assert "PYTORCH_CUDA_ALLOC_CONF" not in os.environ  # m7_grpo.py sets it for training; an evaluation runs without it
        self.texts = []

    def get_tokenizer(self):
        return SimpleNamespace(apply_chat_template=lambda messages, **k: messages[-1]["content"], decode=lambda ids, **k: self.texts[ids[0]])

    def generate(self, prompts, params, lora_request):
        name = Path(lora_request).parent.name
        assert (params.temperature, params.n, params.max_tokens, params.seed) == (0.6, 5, 4096, 42)
        if name == LLM.crash:
            raise MemoryError("made up")
        LLM.asked.append((name, prompts))
        out = []
        for n, prompt in enumerate(prompts):
            family = "cwe" if "CWE" in prompt else "attack"
            text = tiny.answer(tiny.ANSWERS[family][1 if n < LLM.wrong.get(name, 0) else 0])
            samples = [text] * 4 + [text.replace("<answer>", "") if name in LLM.broken else text]
            self.texts += samples
            first = len(self.texts) - 5
            out.append(SimpleNamespace(outputs=[SimpleNamespace(token_ids=[first + k], text=t, finish_reason="stop") for k, t in enumerate(samples)]))
        return out


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A scratch repository in which every planned run is finished. Its own process per model becomes a call in this one."""
    import huggingface_hub

    import ctirl.rewards.cwe
    import ctirl.rewards.graph

    git(tmp_path, "init", "-q")
    model_a = adapter(tmp_path / "outputs/m6/sft/quote_42/adapter")
    files = {"DECISIONS.md": f"{plan.approval('D1', X.GO_SMOKE)}\n{plan.approval('D2', X.GO_TRAIN)}\n", A.RULE: "rule", "scripts/open_pools.py": "code",
             X.SEEDS: json.dumps({"seeds": SEEDS}), P.MANIFEST: json.dumps(plan.manifest(model_a))}
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    git(tmp_path, "add", *files)
    git(tmp_path, "commit", "-qm", "x")
    for name, value in (("ROOT", tmp_path), ("OUT", tmp_path / "outputs/m7"), ("ALL_SEEDS", tuple(SEEDS))):
        monkeypatch.setattr(X, name, value)
    plan.pass_gpu_checks(tmp_path)
    for name in RUNS:
        plan.finish(tmp_path, name, {"adapter_sha256": adapter(tmp_path / f"outputs/m7/runs/{name}/adapter"), "config_hash": "c"})
    for name, text in {"devselect/model_a/dev-select.jsonl": "{}\n", "moved.json": '{"moved": {"Bp": false, "C": true, "R": false}}'}.items():
        (tmp_path / "outputs/m7" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "outputs/m7" / name).write_text(text)
    engine = {"vllm": SimpleNamespace(LLM=LLM, SamplingParams=lambda **k: SimpleNamespace(**k)), "vllm.lora": SimpleNamespace(),
              "vllm.lora.request": SimpleNamespace(LoRARequest=lambda name, number, path: path)}
    for name, module in engine.items():
        monkeypatch.setitem(sys.modules, name, module)
    for module, name, value in (
        (A, "ROOT", tmp_path), (X, "FOREIGN", []),
        (X, "CLEAN", {k: v for k, v in X.CLEAN.items() if k not in G.SETTINGS["env"]}),  # other test files import scripts that set some of these
        (X, "free_gpu", lambda: None),
        (O, "pool_items", lambda pool, root: {"validation": POOL}[pool]), (O, "with_text", lambda items: [i | {"text": i["prompt"]} for i in items]),
        (O, "TASKS", dict(O.TASKS)), (O, "select", O.select), (sys, "argv", sys.argv), (huggingface_hub, "snapshot_download", lambda *a, **k: "model"),
        (ctirl.rewards.cwe, "load_cwe_graph", lambda path: tiny.GRAPHS["cwe"]), (ctirl.rewards.graph, "load_attack_graph", lambda path: tiny.GRAPHS["attack"]),
        (LLM, "asked", []), (LLM, "wrong", {}), (LLM, "broken", set()), (LLM, "crash", None),
    ):
        monkeypatch.setattr(module, name, value)

    def in_this_process(command: list[str], log: Path) -> bool:
        assert command[:3] == [sys.executable, "-u", str(ROOT / "scripts/m7_accept.py")]
        before = dict(os.environ)
        try:
            return not A.main(command[3:])
        except SystemExit as e:
            return not e.code
        except MemoryError:
            return False
        finally:
            os.environ.clear()
            os.environ.update(before)

    monkeypatch.setattr(X, "evaluate", in_this_process)
    return tmp_path


def test_every_model_answers_the_dev_accept_items_once_and_only_the_verdict_is_shown(world, capsys):
    LLM.crash = "R_1337"
    assert A.main(["--go", "D2"]) == 1 and "FAIL R_1337" in capsys.readouterr().out and not (world / A.RESULT).exists()
    LLM.crash = None
    LLM.wrong = {"quote_42": 5, "C_42": 3, "C_1337": 4, "R_42": 200}
    before = len(LLM.asked)
    assert A.main(["--go", "D2"]) == 0
    assert before == 7 and [name for name, _ in LLM.asked] == ["quote_42", *RUNS]  # after the crash only the missing ones
    assert all(len(set(prompts)) == 250 and prompts == LLM.asked[0][1] for _, prompts in LLM.asked)
    rows = G.read_jsonl(world / "outputs/m7/accept/C_42/dev-accept.jsonl")
    assert {r["id"] for r in rows} == set(ACCEPT) and len(rows) == 1250
    shown = capsys.readouterr().out.splitlines()
    verdict = [x for x in shown if not x.startswith(("CHUNK", "TASK", "TYPES", "DONE"))]  # run_eval.py prints here only in this test
    assert verdict == [*(f"{G.LABELS.get(n.split('_')[0], n.split('_')[0])} {n.split('_')[1]}: valid format 100.00%" + ", reported only" * (n == "C1_42") for n in RUNS),
                       "B': not clearly worse than Model A", "C: not clearly worse than Model A", "GO to M10"]
    saved = json.loads((world / A.RESULT).read_text())
    assert set(saved) == {"go", "valid_format", "clearly_worse", "rule_sha256", "allowed_by_the_owner"} and saved["go"] is True
    assert saved["allowed_by_the_owner"] == {"changed_conditions": [], "stops": [], "not_finite": []}
    assert A.main(["--go", "D2"]) == 1 and "already" in capsys.readouterr().out  # one check
    assert A.main(["--go", "D2", "--answer", "C_42"]) == 1 and len(LLM.asked) == 11


def test_the_result_lists_every_change_and_every_stop_that_the_owner_has_let_pass(world, capsys):
    config = world / "outputs/m7/runs/Bp_42/config.json"
    config.write_text(json.dumps(json.loads(config.read_text()) | {"versions": {"vllm": "0.0.0"}}))
    plan.stop(world, "runs/C1_42", 940)
    for number in ("D7", "D8"):
        assert A.main(["--go", "D2"]) == 3 and not LLM.asked and not (world / A.RESULT).exists()
        decide(world, plan.approval(number, plan.wanted(capsys.readouterr().out)[0].replace("<reason>", "the driver needs a newer engine")))
    assert A.main(["--go", "D2"]) == 0
    after = capsys.readouterr().out.split("GO to M10")[1]
    assert "Bp_42" in after and "packages" in after and "the driver needs a newer engine" in after and "C1_42, step 940" in after
    found = json.loads((world / A.RESULT).read_text())["allowed_by_the_owner"]
    assert [c["runs"] for c in found["changed_conditions"]] == [["Bp_42"]] and [s["run"] for s in found["stops"]] == ["C1_42"]


def test_a_worse_arm_a_broken_format_or_weights_that_are_not_finite_are_a_no_go(world, capsys):
    LLM.wrong, LLM.broken = {f"C_{s}": 30 for s in SEEDS}, {"C2_42"}
    not_finite(world, "R_42", allowed="D7")
    assert A.main(["--go", "D2"]) == 3
    shown = capsys.readouterr().out
    for line in ("C2 42: valid format 80.00%, BELOW 95%", "R 42: valid format 0.00%, BELOW 95%", "C: CLEARLY WORSE than Model A",
                 "B': not clearly worse than Model A", "NO-GO: stop and ask"):
        assert line in shown.splitlines()
    assert "R_42" not in [name for name, _ in LLM.asked]  # it has no answers to give
    assert json.loads((world / A.RESULT).read_text())["go"] is False


def test_a_broken_format_or_weights_that_are_not_finite_in_c1_are_shown_and_the_result_is_a_go(world, capsys):
    LLM.broken = {"C1_42"}
    for share in ("80.00", "0.00"):
        assert A.main(["--go", "D2"]) == 0
        shown = capsys.readouterr().out.splitlines()
        assert f"C1 42: valid format {share}%, reported only" in shown and "GO to M10" in shown
        assert json.loads((world / A.RESULT).read_text())["valid_format"]["C1_42"] == float(share) / 100
        (world / A.RESULT).unlink()  # for a second check, which the real command refuses
        not_finite(world, "C1_42", allowed=f"D{share[0]}")


def test_weights_that_are_not_finite_keep_dev_accept_closed_until_the_owner_has_decided(world, capsys):
    not_finite(world, "R_42")
    assert A.main(["--go", "D2"]) == 3 and not LLM.asked and not (world / A.RESULT).exists()
    assert "STOP AND ASK: the weights are not finite numbers in R_42" in capsys.readouterr().out
    decide(world, plan.approval("D7", X.GO_ON.format("C_42")))  # for another run
    assert A.main(["--go", "D2"]) == 3 and not LLM.asked


def test_started_by_hand_it_has_the_checks_of_the_runner(world, capsys, monkeypatch):
    monkeypatch.setattr(O, "pool_items", lambda *a: pytest.fail("Dev-Accept was opened"))

    def refused(code: int, reason: str) -> None:
        for more in ([], ["--answer", "C_42"]):
            assert A.main(["--go", "D2", *more]) == code and reason in capsys.readouterr().out

    (world / "scripts/open_pools.py").write_text("changed")
    refused(1, "not committed: scripts/open_pools.py")
    git(world, "checkout", "scripts/open_pools.py")
    for name, step in (("moved.json", "has an arm moved?"), ("runs/C1_42/devselect.jsonl", "dev-select C1_42")):
        (world / "outputs/m7" / name).rename(world / "aside")
        refused(1, f"these steps come first: {step}")
        (world / "aside").rename(world / "outputs/m7" / name)
    (world / "outputs/m7/moved.json").write_text('{"moved": {"Bp": false, "C": false, "R": false}}')
    refused(3, "STOP AND ASK: no arm has moved")
    (world / "outputs/m7/moved.json").write_text('{"moved": {"C": true}}')
    decide(world, f"| D9 | WITHDRAWN: {X.GO_TRAIN} | Owner |")
    refused(3, "STOP AND ASK: ")


def test_dev_accept_stays_closed_before_the_end_and_without_a_decision(world, capsys, monkeypatch):
    monkeypatch.setattr(O, "pool_items", lambda *a: pytest.fail("Dev-Accept was opened"))

    def refused(argv: list[str], reason: str) -> None:
        for more in ([], ["--answer", "C_42"]):  # the process of one model checks everything again
            assert A.main([*argv, *more]) == 1 and reason in capsys.readouterr().out

    refused([], "committed owner decision")
    refused(["--go", "D1"], "committed owner decision")
    good = (world / A.RULE).read_text()
    (world / A.RULE).write_text("another rule")
    refused(["--go", "D2"], "docs/m7_accept_rule.md")
    (world / A.RULE).write_text(good)
    (world / X.SEEDS).write_text('{"seeds": [42]}')
    refused(["--go", "D2"], "not decided and committed")
    (world / X.SEEDS).write_text(json.dumps({"seeds": SEEDS}))
    for name in ("Bpp_1337", "C2_42"):
        (world / f"outputs/m7/runs/{name}/runs.jsonl").rename(world / name)
        refused(["--go", "D2"], f"these steps come first: train {name}")
        (world / name).rename(world / f"outputs/m7/runs/{name}/runs.jsonl")
    assert not LLM.asked and not (world / A.RESULT).exists()


def test_answers_of_another_model_or_other_settings_are_refused(world):
    A.main(["--go", "D2"])
    model, folder = A.models(P.load_manifest(world), SEEDS)["C_42"], world / "outputs/m7/accept/C_42"
    assert A.right_and_valid("C_42", model, ACCEPT) == ([1.0] * 250, 1.0)
    cfg, rows = (folder / "config.json").read_text(), (folder / "dev-accept.jsonl").read_text()
    for change in ({"samples": 3}, {"cap": 1024}, {"limit": 9}, {"sampling": O.GRPO_SAMPLING | {"temperature": 1.2}}, {"adapter": {"adapter_sha256": "x"}}, {"pool_ids_sha256": {}}):
        (folder / "config.json").write_text(json.dumps(json.loads(cfg) | change))
        with pytest.raises(SystemExit, match="other settings, by another model"):
            A.right_and_valid("C_42", model, ACCEPT)
    (folder / "config.json").write_text(cfg)
    (folder / "dev-accept.jsonl").write_text("".join(rows.splitlines(keepends=True)[1:]))
    with pytest.raises(SystemExit, match="5 answers for every item"):
        A.right_and_valid("C_42", model, ACCEPT)


def test_the_real_items_are_the_half_that_dev_select_leaves_out():
    if not (ROOT / "data/m4/pools/validation.json").exists():
        pytest.skip("pools are local")
    items, others = A.accept_items(), O.select("dev-select")  # IDs and labels only; no text is read
    assert len(items) == 250 and sum(i["family"] == "cwe" for i in items) == 125
    assert not {i["id"] for i in items} & {i["id"] for i in others}
    assert "dev-accept" not in O.TASKS  # no other script can ask for them
