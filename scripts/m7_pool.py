# ruff: noqa: E501
"""The training prompts and the credits of control R for the M7 GRPO runs, fixed from Model A's rollouts (sections 1 to 3 of
reports/M7_plan.md). Runs no model.

  m7_pool.py ROLLOUT_DIR                 the checks of section 3 on the rollouts; writes nothing
  m7_pool.py ROLLOUT_DIR --freeze DNN    the same, then writes the files below; needs the committed row
                                         | DNN | APPROVED: freeze the pruned GRPO pool | Owner |
  --model-a DNN                          names Model A when the choice of D87 was not clear; needs the committed row
                                         | DNN | APPROVED: Model A is quote_42 | Owner |   (a folder in outputs/m6/sft)

ROLLOUT_DIR is the --out folder of: run_eval.py --system adapter --adapter MODEL_A --tasks grpo-train --samples 8 --training-sampling,
with or without --prompt-tokens-max 1536, and with --sampling-seed 1000 (D100). Model A has to answer as in training (GRPO_SAMPLING in
scripts/open_pools.py). As long as that differs from the evaluation, the test of D93 has to have passed.

Kept are the 6,000 GRPO prompts without the 13 over 1,536 tokens and without those that Model A gets right 8 times out of 8 within the
first 1,024 tokens (D90, D91). The exit code is 3, stop and ask, if fewer than 3,000 are left or if no version of R is within its limits.

  outputs/m7/grpo_pool.json            the IDs of the kept prompts
  outputs/m7/control_r.json            the version of R that is used, C's rates per family, and C's credits per prompt for the donors
  data/manifests/m7_grpo_pool.json     counts, rates, limits and hashes; no IDs. Training reads the two files only through load(), which
                                       checks them against the committed manifest and takes the prompts from scripts/open_pools.py.
"""

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import m7_advantages as A  # noqa: E402, N812
import m7_control_r as R  # noqa: E402, N812
import open_pools  # noqa: E402

from ctirl.rewards import ontology  # noqa: E402
from ctirl.rewards.composite import reward_functions  # noqa: E402
from ctirl.rewards.graph import is_active, normalise_id  # noqa: E402
from ctirl.rewards.parsing import primary_id  # noqa: E402
from ctirl.train import grpo as G  # noqa: E402, N812

ROOT = Path(__file__).resolve().parents[1]
POOL, CONTROL, MANIFEST = "outputs/m7/grpo_pool.json", "outputs/m7/control_r.json", "data/manifests/m7_grpo_pool.json"
RULES = ("scripts/m7_pool.py", "scripts/m7_control_r.py", "scripts/m7_advantages.py")
GO_FREEZE = "freeze the pruned GRPO pool"
WATCHED = ("src", "uv.lock", "scripts/m7_*", "scripts/run_eval.py", "scripts/open_pools.py", "scripts/m4_counts.py", "docs/m7_*")  # nothing starts while one of them is changed and not committed
SAMPLES, MIN_KEPT, LONG_PROMPTS, SHALLOW_LIMIT = 8, 3000, 13, 0.95
PRUNING_SEED = 1000  # D100: new samples, not those of the rollouts for information only (seed 42)
MAX_NEW, MAX_PROMPT = G.SETTINGS["trainer"]["max_completion_length"], G.SETTINGS["max_prompt"]


# --- owner decisions --------------------------------------------------------------------------------------------------


def committed(relative: str, root: Path = ROOT) -> str | None:
    """The committed text of a file, or None."""
    shown = subprocess.run(["git", "show", f"HEAD:{relative}"], cwd=root, capture_output=True, text=True)
    return None if shown.returncode else shown.stdout


def row_of_approval(words: str, number: str = "Dnn") -> str:
    return f"| {number} | APPROVED: {words} | Owner |"


FORM = re.compile(r"\| (D\d+) \| APPROVED: ([^|]+) \| Owner \|")
RESUME = re.compile(r"\| (D\d+) \| RESUME M7 \| Owner \|")
NUMBER = re.compile(r"\W*(D\d+)\W*\|")


@dataclass
class Approval:
    number: str
    words: str
    line: int
    taken_back: str = ""  # which later row suspends it


def plain(text: str) -> str:
    return " ".join(re.sub(r"[*`~'\"\u2019]", "", text).lower().split())


WORD = r"(?:decision|approval|row|number|no|nr)s?"
NAMED = re.compile(rf"(?:(?<![a-z0-9])(?:{WORD}[ .:]*(?:(?:number|no|nr)s?[ .:]*)?#?|d[ .:-]?)|#) ?0*(\d{{1,6}})s?(?![a-z0-9])")
NEXT = re.compile(rf"(?:( ?(?:-|\u2013|\u2014) ?| (?:to|through|until) )|(?: ?[,/&+]| and\b| or\b)+ ?)(?:{WORD}[ .:]*|d[ .:-]?)?#?0*(\d{{1,6}})s?(?![a-z0-9])")


def numbers(text: str) -> set[int]:
    """The decisions that a text in the form of plain() names: D5, "D5's", "decision no. 5", "approval 5", "#5", and every number of a list
    or a range that begins like this: "decisions 4 and 5", "D4, 5 and 6", "D4 to D6"."""
    named = set()
    for m in NAMED.finditer(text):
        last, end = int(m[1]), m.end()
        named.add(last)
        while m := NEXT.match(text, end):
            named |= set(range(last, min(int(m[2]), last + 10000) + 1)) if m[1] else {int(m[2])}
            last, end = int(m[2]), m.end()
    return named


def of_the_owner(line: str) -> bool:
    """The log marks a row of the owner in two ways: in the last cell, or with "(owner" in the text. A line outside the table counts too."""
    text = plain(line)
    return not text.startswith("|") or "owner" in text.rstrip(" |").rsplit("|", 1)[-1] or "(owner" in text


def suspends(line: str, number: str, words: str) -> bool:
    """Does this later line suspend the approval `number` for `words`? Yes, if it is the owner's and names it by its number or by exactly its
    words, whatever else it says, so no wording can be missed. Only a row that is itself an approval in the fixed form does not."""
    if FORM.fullmatch(line) or not of_the_owner(line):
        return False
    text = plain(line)
    own_number, _, rest = text.lstrip("| ").partition("|") if text.startswith("|") else ("", "", text)
    rest = rest if re.fullmatch(r"\W*d\d+\W*", own_number) else text  # without its own number
    return int(number[1:]) in numbers(rest) or bool(re.search(rf"(?<![\w-]){re.escape(plain(words))}(?![\w-]|, time \d)", rest))


def visible(lines: list[str]) -> list[bool]:
    """False for the lines of code blocks and comments: a row in the fixed form there is only an example."""
    out, block, comment = [], False, False
    for line in lines:
        block ^= line.lstrip(" >").startswith(("```", "~~~"))
        comment = "<!--" in line or comment
        out.append(not block and not comment)
        comment = comment and "-->" not in line
    return out


def taken(lines: list[str]) -> list[str]:
    return [m[1] for x in lines if (m := NUMBER.match(x))]


def approvals(text: str) -> list[Approval]:
    """The approvals in the text of DECISIONS.md, each with the later row that suspends it, if there is one.

    A row counts only if it is row_of_approval() and nothing else, character for character. So a negation, a quotation, a longer text or
    "Owner to decide" is no approval, and neither is an example in a code block or a comment. A number that two rows share is unclear.
    """
    lines, found = text.splitlines(), []
    used, shown = taken(lines), visible(lines)
    for n, line in enumerate(lines):
        if shown[n] and (m := FORM.fullmatch(line)):
            found.append(Approval(m[1], m[2], n, "" if used.count(m[1]) == 1 else "another row with the same number"))
    for a in found:
        if not a.taken_back and (later := next((x for x in lines[a.line + 1 :] if x.strip() and suspends(x, a.number, a.words)), None)):
            a.taken_back = f"the later row {m[1]}" if (m := NUMBER.match(later)) else "a later line"
    return found


def stop_of_m7(text: str) -> str | None:
    """The last line that says STOP M7, if no row RESUME_ROW follows it. A stop is read generously: a cell of any row that begins with these
    words, in capitals or not, or a row of the owner that has them anywhere. A resume has to have the fixed form and a number of its own."""
    lines, found = text.splitlines(), None
    used, shown = taken(lines), visible(lines)
    for n, line in enumerate(lines):
        words = plain(line)
        if any(re.match(r"\W*stop (?:(?:the|all) )*m7\b", cell) for cell in words.split("|")) or of_the_owner(line) and re.search(r"\bstop m7\b", words):
            found = line
        elif shown[n] and (m := RESUME.fullmatch(line)) and used.count(m[1]) == 1:
            found = None
    return found


RESUME_ROW = "| Dnn | RESUME M7 | Owner |"


def stopped(root: Path = ROOT) -> str | None:
    """What to ask the owner while a STOP M7 holds. It counts as soon as it is written; a RESUME M7 only when it is committed."""
    file = root / "DECISIONS.md"
    if line := stop_of_m7(committed("DECISIONS.md", root) or "") or stop_of_m7(file.read_text() if file.exists() else ""):
        name = m[1] if (m := NUMBER.match(line)) else "a line without a number"
        return f"DECISIONS.md says STOP M7 ({name}). Nothing in M7 starts before a later committed row in exactly this form: {RESUME_ROW}"
    return None


def decisions(root: Path = ROOT) -> list[Approval]:
    """The approvals in the committed DECISIONS.md. One that the file on disk suspends or no longer has is suspended already."""
    file = root / "DECISIONS.md"
    on_disk = {(a.number, a.words): a.taken_back for a in approvals(file.read_text() if file.exists() else "")}
    found = approvals(committed("DECISIONS.md", root) or "")
    for a in found:
        a.taken_back = a.taken_back or on_disk.get((a.number, a.words), "the file on disk, which no longer has this row,")
    return found


def standing(words: str, root: Path = ROOT) -> set[str]:
    """The numbers of the committed decisions that approve exactly `words` and that no later row suspends."""
    return {a.number for a in decisions(root) if a.words == words and not a.taken_back}


def taken_back(decision: str | None, words: str, root: Path = ROOT) -> str | None:
    """What to ask the owner, if this approval was given and then suspended."""
    for a in decisions(root):
        if (a.number, a.words) == (decision, words) and a.taken_back:
            return (f"{a.number} approved '{a.words}', but {a.taken_back} names it or its words, so it is suspended. "
                    f"It counts again only with a new committed row in exactly this form: {row_of_approval(words)}")
    return None


def approved(decision: str | None, words: str, root: Path = ROOT) -> bool:
    return decision in standing(words, root)


def changed(paths: tuple = WATCHED, root: Path = ROOT) -> list[str]:
    """Files that differ from the last commit. Without a lock, so that it never gets in the way of a commit from another window."""
    command = ["git", "--no-optional-locks", "status", "--porcelain", "--", *paths]
    return [x[3:] for x in subprocess.run(command, cwd=root, capture_output=True, text=True, check=True).stdout.splitlines()]


# --- input ------------------------------------------------------------------------------------------------------------


def model_a(decision: str | None = None, root: Path = ROOT) -> tuple[str, str]:
    """Folder and hash of Model A, a seed-42 model (D91): the one that the owner names in `decision`, or, without a decision, that of
    the set which clearly won the choice of D87."""
    from run_eval import adapter_info

    path = root / "outputs/m6/choice_result.json"
    choice = json.loads(path.read_text()) if path.exists() else {}
    if decision:
        names = [p.name for p in (root / "outputs/m6/sft").glob("*_42") if approved(decision, f"Model A is {p.name}", root)]
    else:
        names = [f"{choice['winner']}_42"] if choice.get("winner") and choice.get("clear") else []
    if len(names) != 1:
        raise SystemExit("ABORT: there is no Model A. If the choice of D87 is missing or not clear, --model-a has to give a committed row of "
                         f"DECISIONS.md that names one model in exactly this form: {row_of_approval('Model A is quote_42')}")
    folder = f"outputs/m6/sft/{names[0]}/adapter"
    return folder, adapter_info(root / folder)["adapter_sha256"]


def templated(tok, prompt: str) -> str:
    """The prompt as the evaluation and SFT build it, thinking on."""
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=True)


def tokenizer():
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    from ctirl.utils.pins import MODEL_ID, MODEL_REVISION

    return AutoTokenizer.from_pretrained(snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True))


def too_long(items: list[dict], tok) -> set[str]:
    lengths = map(len, tok([templated(tok, i["prompt"]) for i in items], add_special_tokens=False)["input_ids"])
    return {i["id"] for i, n in zip(items, lengths, strict=True) if n > MAX_PROMPT}


def temperature_test() -> bool:
    """D93: GRPO samples at another temperature than the evaluation only if the mixed prompts and the valid format have passed the test."""
    return subprocess.run([sys.executable, str(Path(__file__).with_name("m6_mixed.py")), "--temperature-test"], capture_output=True).returncode == 0


def read_rollouts(folder: Path, items: list[dict], adapter: str, long: set[str]) -> tuple[dict, str]:
    """{prompt: (family, gold ID, [8 completions])} without the prompts in `long`, and the hash of the file. Labels come from the frozen
    pool, not from the file. The long prompts may be missing from the file only if run_eval.py was told to leave them out."""
    from run_eval import CAP, SEED

    cfg, body = json.loads((folder / "config.json").read_text()), (folder / "grpo-train.jsonl").read_bytes()
    got = {k: cfg.get(k) for k in ("system", "samples", "sampling", "cap", "limit", "prompt_tokens_max", "prompt_tokens_min")}
    got["sampling_seed"] = cfg.get("sampling_seed", SEED)  # run_eval.py names it only if it is not its usual one
    filtered = got["prompt_tokens_max"] is not None
    want = {"system": "adapter", "samples": SAMPLES, "sampling": open_pools.GRPO_SAMPLING, "cap": CAP, "limit": None,
            "prompt_tokens_max": MAX_PROMPT if filtered else None, "prompt_tokens_min": None, "sampling_seed": PRUNING_SEED}
    if got != want:
        raise SystemExit(f"ABORT: the rollouts were made with other settings: { {k: got[k] for k in want if got[k] != want[k]} }")
    if cfg["adapter"]["adapter_sha256"] != adapter:
        raise SystemExit("ABORT: the rollouts are not from Model A")
    if cfg["pool_ids_sha256"].get("grpo-train") != open_pools.id_hash(i["id"] for i in items):
        raise SystemExit("ABORT: the rollouts are for other prompts")
    found: dict = {}
    for row in map(json.loads, body.decode().splitlines()):
        if row["mode"] == "sampled":
            found.setdefault(row["id"], {})[row["sample"]] = row["completion"]
    known = {i["id"]: i for i in items}
    if found.keys() != known.keys() - (long if filtered else set()) or any(set(s) != set(range(SAMPLES)) for s in found.values()):
        raise SystemExit(f"ABORT: the rollouts do not have {SAMPLES} answers for every prompt")
    return {k: (known[k]["family"], known[k]["gold"], [s[n] for n in range(SAMPLES)]) for k, s in found.items() if k not in long}, open_pools.sha(body)


# --- section 3 --------------------------------------------------------------------------------------------------------


def shallow_correlation(prompts: dict, graphs: dict, group: int = 6, draws: int = 20) -> float:
    """Correlation of the advantages of B'' and C on the prompts that are not always right: the figure of scripts/m7_advantages.py."""
    tables = [A.reward_rows(*p, graphs, False)[0] for p in prompts.values()]
    kept, rng, k = np.array([(t[:, 0] != ontology.EXACT).any() for t in tables]), np.random.default_rng(0), len(A.NAMES)
    groups = [np.stack([t[rng.choice(len(t), group, replace=False)] for t in tables])[kept] for _ in range(draws)]
    assert A.PAIRS[0] == ("B''", "C")
    return float(np.mean([A.measure(g[..., :k] + g[..., k:])[3 * k] for g in groups]))


def section_3(prompts: dict, graphs: dict) -> dict:
    """`prompts` as from read_rollouts, already cut at 1,024 tokens and without the long ones."""
    scored = R.score_prompts(prompts, graphs, False)
    compared, right = R.compare(scored), R.always_exact(scored)
    kept = {k: v for k, v in scored.items() if k not in right}
    credits = {k: v[2][R.wrong_but_valid(v[2])].tolist() for k, v in sorted(kept.items()) if R.wrong_but_valid(v[2]).any()}
    donors = {f: [k for k in credits if kept[k][0] == f] for f in sorted({kept[k][0] for k in credits})}
    return {"ids": sorted(kept), "always_right": len(right), "family": {f: sum(v[0] == f for v in kept.values()) for f in ("attack", "cwe")},
            "control": {"version": compared["choice"]["use"], "rates": compared["rates"], "credits": credits, "donors": donors},
            "limits": compared["choice"]["versions"], "shallow_correlation": shallow_correlation(prompts, graphs)}


def problems(found: dict) -> list[str]:
    out = []
    if len(found["ids"]) < MIN_KEPT:
        out.append(f"only {len(found['ids'])} prompts are kept, the plan needs {MIN_KEPT}")
    if found["control"]["version"] is None:
        out.append("neither version of R is within the limits")
    return out


# --- freeze and load --------------------------------------------------------------------------------------------------


def text_hash(items: list[dict]) -> str:
    """Of everything that training reads about the prompts."""
    return open_pools.sha(json.dumps(sorted([i["id"], i["family"], i["gold"], i["prompt"]] for i in items)))


def freeze(found: dict, source: dict, decision: str, root: Path = ROOT) -> dict:
    """Writes the two local files and the manifest. Nothing that exists is overwritten."""
    if any((root / f).exists() for f in (POOL, CONTROL, MANIFEST)):
        raise SystemExit("ABORT: the pool is frozen already; frozen files are not overwritten")
    bodies = {POOL: json.dumps(found["ids"]) + "\n", CONTROL: json.dumps(found["control"]) + "\n"}
    manifest = {
        "decision": decision, "date": str(date.today()), "source": source, "rule_sha256": {f: open_pools.sha((ROOT / f).read_bytes()) for f in RULES},
        "right_within_tokens": MAX_NEW, "prompts": {"grpo_train": source["prompts"], "over_1536_tokens": source["too_long"], "always_right": found["always_right"], "kept": len(found["ids"]), **found["family"]},
        "ids_sha256": open_pools.id_hash(found["ids"]), "files_sha256": {f: open_pools.sha(b) for f, b in bodies.items()},
        "control_r": {"version": found["control"]["version"], "rates": found["control"]["rates"], "donors": {f: len(d) for f, d in found["control"]["donors"].items()}, "limits": found["limits"]},
        "shallow": {"correlation_with_c": round(found["shallow_correlation"], 6), "limit": SHALLOW_LIMIT, "runs": found["shallow_correlation"] < SHALLOW_LIMIT},
    }
    for f, body in bodies.items():
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_text(body)
        (root / f).chmod(0o444)
    (root / MANIFEST).parent.mkdir(parents=True, exist_ok=True)
    (root / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def load_manifest(root: Path = ROOT) -> dict:
    text = committed(MANIFEST, root)
    if text is None or not (root / MANIFEST).exists() or (root / MANIFEST).read_text() != text:
        raise SystemExit("ABORT: the pruned pool is not frozen: its manifest is missing, changed or not committed")
    return json.loads(text)


def load(graphs: dict, root: Path = ROOT) -> tuple[list[dict], dict, dict]:
    """The kept prompts with their text, the file of R, and the manifest. The only way in which training gets a prompt."""
    manifest = load_manifest(root)
    for f, digest in manifest["files_sha256"].items():
        if not (root / f).exists() or open_pools.sha((root / f).read_bytes()) != digest:
            raise SystemExit(f"ABORT: {f} is missing or differs from its manifest")
    ids, control = (json.loads((root / f).read_text()) for f in (POOL, CONTROL))
    items = {i["id"]: i for i in open_pools.load("grpo-train")}  # refuses without the SFT-choice list
    if not set(ids) <= items.keys() or len(set(ids)) != len(ids) or open_pools.id_hash(ids) != manifest["ids_sha256"]:
        raise SystemExit("ABORT: the pruned pool has prompts that are not GRPO training prompts")
    if len(ids) < MIN_KEPT:
        raise SystemExit(f"ABORT: {len(ids)} prompts, the plan needs {MIN_KEPT}; stop and ask")
    if manifest["source"]["sampling"] != open_pools.GRPO_SAMPLING:
        raise SystemExit("ABORT: the rollouts were sampled in another way than training would sample now")
    kept = [items[i] for i in ids]
    if text_hash(kept) != manifest["source"]["texts_sha256"]:
        raise SystemExit("ABORT: the prompts are not the same as when the pool was frozen")
    if bad := sum(not is_active(graphs[i["family"]], normalise_id(i["gold"])) for i in kept):
        raise SystemExit(f"ABORT: {bad} gold IDs are not active entries of the pinned versions")
    return kept, control, manifest


# --- rewards of an arm ------------------------------------------------------------------------------------------------


def control_term(control: dict, graphs: dict, seed: int):
    """The ID term of R. The gate that all arms share pays exact and invalid answers; R's own rule never sees the gold ID."""
    def credit(prompt_id: str, answer: str, family: str) -> float:
        if control["version"] == "even":
            return R.credit(prompt_id, answer, seed, control["rates"][family])
        donor = R.donor_of(prompt_id, seed, control["donors"][family])
        return R.donated(prompt_id, answer, seed, control["credits"][donor])

    def id_control(completions: list, gold_id: list[str], family: list[str], prompt_id: list[str], **_) -> list[float]:
        paid = []
        for completion, gold, f, key in zip(completions, gold_id, family, prompt_id, strict=True):
            answer = normalise_id(primary_id(completion, f))
            shared = ontology.gate(answer, normalise_id(gold), graphs[f])
            paid.append(credit(key, answer, f) if shared is None else shared)
        return paid

    if control["version"] not in R.VERSIONS:
        raise SystemExit("ABORT: the file of R names no version")
    return id_control


def rewards_of(arm: str, graphs: dict, control: dict, seed: int) -> list:
    """Format, ID term and brevity. Format and brevity are the same functions in every arm; C2 has no brevity."""
    own = G.COMMON | G.ARMS[arm]
    if own["id_term"] != "control":
        return reward_functions(own["id_term"], graphs, own["brevity"])
    terms = reward_functions("binary", graphs, own["brevity"])
    terms[1] = control_term(control, graphs, seed)
    return terms


def main(argv: list[str] | None = None) -> int:
    from run_eval import SAMPLING, pinned_graphs

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("rollouts", type=Path)
    p.add_argument("--freeze", metavar="DECISION")
    p.add_argument("--model-a", metavar="DECISION")
    a = p.parse_args(argv)
    if reason := stopped(ROOT):
        print(f"STOP AND ASK: {reason}")
        return 3
    asked = [(a.freeze, GO_FREEZE), *((a.model_a, f"Model A is {m.name}") for m in sorted((ROOT / "outputs/m6/sft").glob("*_42")))]
    if reason := next(filter(None, (taken_back(decision, words, ROOT) for decision, words in asked)), None):
        print(f"STOP AND ASK: {reason}")
        return 3
    if a.freeze and not approved(a.freeze, GO_FREEZE, ROOT):
        print(f"ABORT: --freeze needs a committed row of DECISIONS.md in exactly this form: {row_of_approval(GO_FREEZE)}")
        return 1
    if a.freeze and (files := changed(root=ROOT)):
        print(f"ABORT: not committed: {', '.join(files)}")
        return 1
    if open_pools.GRPO_SAMPLING != SAMPLING and not temperature_test():
        print("ABORT: the test of the training temperature (D93) has not passed: scripts/m6_mixed.py --temperature-test")
        return 1
    folder, adapter = model_a(a.model_a, ROOT)
    items = open_pools.load("grpo-train")
    long = too_long(items, tokenizer())
    if len(long) != LONG_PROMPTS:
        print(f"ABORT: {len(long)} prompts are over {MAX_PROMPT} tokens, the plan says {LONG_PROMPTS}")
        return 1
    prompts, digest = read_rollouts(a.rollouts, items, adapter, long)
    A.cut_completions(prompts, MAX_NEW)
    found = section_3(prompts, pinned_graphs())
    control = found["control"]
    print(f"{len(items)} prompts, {len(long)} too long, {found['always_right']} always right within {MAX_NEW} tokens, {len(found['ids'])} kept {found['family']}")
    for version, m in found["limits"].items():
        print(f"R {version}: worst seed {m['worst_density_points']:.2f} points and {100 * m['worst_size_share']:.1f}% from C, {'allowed' if m['allowed'] else 'NOT ALLOWED'}; "
              f"mean gap in groups without variance {100 * m['zero_variance_gap']:.2f} points")
    print(f"version of R: {control['version']}; B'' and C correlate at {found['shallow_correlation']:.4f}, so B'' {'runs' if found['shallow_correlation'] < SHALLOW_LIMIT else 'does not run'}")
    if stop := problems(found):
        print("STOP AND ASK: " + "; ".join(stop))
        return 3
    if a.freeze:
        ids = set(found["ids"])
        source = {"model_a": folder, "model_a_decision": a.model_a or "D87", "adapter_sha256": adapter, "rollouts_sha256": digest, "samples": SAMPLES,
                  "sampling": open_pools.GRPO_SAMPLING, "sampling_seed": PRUNING_SEED, "texts_sha256": text_hash([i for i in items if i["id"] in ids]), "prompts": len(items), "too_long": len(long)}
        freeze(found, source, a.freeze, ROOT)
        print(f"FROZEN: {POOL}, {CONTROL} and {MANIFEST}. Commit the manifest; training refuses to start without it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
