# ruff: noqa: E501
"""All GRPO runs of M7 in the order of section 4 of reports/M7_plan.md, one step after the other, each in its own process.

  m7_all.py --status                     what is done, what runs or comes next, how many GPU hours are left; starts nothing
  m7_all.py --smoke D97 --train D98      goes on from there. In the background:
  nohup setsid .venv/bin/python -u scripts/m7_all.py --smoke D97 --train D98 >> logs/m7_all.log 2>&1 &

  1  the GPU checks and the timing run (scripts/m7_smoke.sh)
  2  the number of seeds                               STOP: commit data/manifests/m7_seeds.json
  3  seed 42 of B', C and R, then: has an arm moved?   STOP in any case; it goes on only if an arm has moved
  4  seed 42 of B'' if it runs, the other seeds one after another, then C1 and C2
  5  go or no-go on the held-back validation items (scripts/m7_accept.py)

Every run is followed by its Dev-Select answers. What is done is read from the files of the steps. So after a stop, a crash or a restart
of the computer, the same command goes on where things stand. A run that crashes is resumed from its last checkpoint, again and again as
long as it gets on; if it crashes twice at the same point, this script stops. --smoke and --train are the numbers of the owner's
decisions. They are handed to the steps: each step checks its own approval and its place in the order, and nothing here can skip that.
While code is not committed or another job uses the GPU, this script waits. Killed on its own, it leaves the running step to finish and
starts nothing more; to stop both, use the process group that it names in its first line: kill -- -NUMBER.
Exit code 0: finished, or a planned stop. 3: stop and ask. 1: a step was refused or failed.
"""

import argparse
import contextlib
import fcntl
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import m7_grpo as X  # noqa: E402, N812

G, P = X.G, X.P
ROOT = X.ROOT
CODE = ("src", "uv.lock", "scripts/m7_*", "scripts/run_eval.py", "scripts/open_pools.py", "docs/m7_*")
EVALUATION_HOURS = 0.05  # one model on 250 items x 5 answers: section 8 of the plan has 10 h for about 200 of them
ASK = 3


@dataclass
class Step:
    name: str
    done: Callable[[], bool]
    command: Callable[[], list[str]] | None = None  # None: a condition that a person has to settle
    progress: Callable[[], int] | None = None  # grows as the step gets on; without it a crash is final
    show: bool = False  # its output holds no score and is repeated here
    stop: str = ""  # said when the step is done, or when the condition does not hold; this script then ends with `code`
    code: int = 0


def say(text: str) -> None:
    print(f"{datetime.now():%F %T} {text}", flush=True)


# --- the order --------------------------------------------------------------------------------------------------------


def last_step(folder: Path) -> int:
    checkpoint = G.last_checkpoint(folder)
    return int(checkpoint.name.split("-")[1]) if checkpoint else 0


def script(name: str, *argv: str) -> list[str]:
    return [sys.executable, "-u", f"scripts/{name}", *argv]


def one_run(arm: str, seed: int, go: str) -> Iterator[Step]:
    name, folder, which = f"{arm}_{seed}", X.OUT / f"runs/{arm}_{seed}", ["--arm", arm, "--seed", str(seed), "--go", go]
    yield Step(f"train {name}", lambda: G.finished(folder), progress=lambda: last_step(folder),
               command=lambda: script("m7_grpo.py", "train", *which, *(["--resume"] if (folder / "config.json").exists() else [])))
    yield Step(f"dev-select {name}", (folder / "devselect.jsonl").exists, progress=lambda: len(list(folder.glob("devselect/*/dev-select.jsonl"))),
               command=lambda: script("m7_grpo.py", "devselect", *which))


def steps(smoke: str, go: str) -> Iterator[Step]:
    """In the order of the plan, as far as it is known: the number of seeds is decided only after the timing run."""
    manifest, moved, model_a = P.load_manifest(ROOT), X.OUT / "moved.json", X.OUT / "devselect/model_a/dev-select.jsonl"
    yield Step("all runs so far were started with the present code", lambda: not X.other_code(), code=ASK,
               stop="STOP AND ASK: the code has changed since the first runs, so the arms could not be compared")
    yield Step("GPU checks and timing run", lambda: X.passed(manifest), lambda: ["bash", "scripts/m7_smoke.sh", smoke], show=True)
    yield Step("number of seeds", (ROOT / X.SEEDS).exists, lambda: script("m7_grpo.py", "seeds"), show=True)
    yield Step(f"{X.SEEDS} is committed", lambda: X.decided_seeds() is not None, stop=f"STOP as planned: commit {X.SEEDS}, then start the same command again")
    if (seeds := X.decided_seeds()) is None:
        return
    first, runs = [(arm, seeds[0]) for arm in X.MAIN], X.all_runs(manifest, seeds)
    for run in first:
        yield from one_run(*run, go)
    yield Step("dev-select Model A", model_a.exists, lambda: script("m7_grpo.py", "devselect", "--model-a", "--go", go), progress=lambda: 0)
    yield Step("has an arm moved?", moved.exists, lambda: script("m7_moved.py"), show=True,
               stop="STOP as planned after seed 42: start the same command again for the other seeds")
    yield Step("an arm has moved", lambda: any(X.read_json(moved).get("moved", {}).values()), stop="STOP AND ASK: no arm has moved from Model A", code=ASK)
    for run in runs:
        if run not in first:
            yield from one_run(*run, go)
    yield Step("go or no-go", (X.OUT / "accept.json").exists, lambda: script("m7_accept.py", "--go", go), show=True,
               progress=lambda: len(list(X.OUT.glob("accept/*/dev-accept.jsonl"))))


def hours_left() -> str:
    """From the timing run, with the plan's figure for the evaluations. C1 answers at length, so it is timed on its own."""
    manifest = P.load_manifest(ROOT)
    timing, seeds = X.read_json(X.smoke_folder(manifest) / "result.json").get("timing"), X.read_json(ROOT / X.SEEDS).get("seeds")
    if not timing or not seeds:
        return "GPU hours left: known after the timing run"
    hours, open_runs, base = 0.0, 0, timing["c1_step_seconds"]
    for arm, seed in X.all_runs(manifest, seeds):
        own, folder = G.COMMON | G.ARMS[arm], X.OUT / f"runs/{arm}_{seed}"
        if not (folder / "devselect.jsonl").exists():
            hours += EVALUATION_HOURS * own["steps"] / G.SETTINGS["keep_every"]
        if not (X.OUT / "accept.json").exists():
            hours += EVALUATION_HOURS
        if not G.finished(folder):
            open_runs += 1
            hours += (own["steps"] - last_step(folder)) * (sum(base) / len(base) if own["start"] == "base" else timing["mean_step_seconds"]) / 3600
    return f"{open_runs} runs and about {hours:.0f} GPU hours left"


# --- one step ---------------------------------------------------------------------------------------------------------


def in_the_way() -> tuple[str, str] | None:
    """What has to pass before a step can start. The steps check it again themselves."""
    if files := X.changed(*CODE):
        return "not committed", ", ".join(files)
    used = X.Vram().start_mib
    return ("the GPU is in use", f"{used} MiB") if used > X.MAX_USED_MIB else None


def wait(seconds: int = 60) -> None:
    said = None
    while reason := in_the_way():
        if reason[0] != said:
            say(f"WAIT: {reason[0]} ({reason[1]})")
            said = reason[0]
        time.sleep(seconds)


def launch(command: list[str], log: Path, lock) -> tuple[int, list[str]]:
    """One process, with the environment that this script was started in. Returns its exit code and its lines.

    It writes straight to its log and holds the lock as well. So it goes on undisturbed if this script is killed, and no second one starts.
    """
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as f:
        f.write(f"--- {datetime.now():%F %T} {' '.join(command[-8:])}\n".encode())
        f.flush()
        began = f.tell()
        code = subprocess.run(command, cwd=ROOT, env=X.CLEAN, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, pass_fds=[lock.fileno()]).returncode
    return code, [x for x in log.read_bytes()[began:].decode(errors="replace").splitlines() if x.strip()]


def perform(step: Step, lock) -> int:
    """Starts the step, and again after a crash as long as it gets on. 0: done. 3: done, stop and ask. 1: refused or failed."""
    log = ROOT / f"logs/m7_all_{''.join(c if c.isalnum() else '_' for c in step.name)}.log"
    stuck, before = 0, step.progress() if step.progress else 0
    while True:
        wait()
        say(f"START {step.name}")
        code, lines = launch(step.command(), log, lock)
        last = lines[-1] if lines else "no output"
        if step.show:
            print("\n".join(lines), flush=True)
        if step.done():
            say(f"DONE {step.name}" + (f": {last}" if last.startswith("DIVERGED") else ""))
            return ASK if code == ASK else 0
        where = f"{step.name}, exit code {code}: {last} (see {log.relative_to(ROOT)})"
        if last.startswith("ABORT"):
            say(f"REFUSED {where}")
            return 1
        if code in (-signal.SIGINT, -signal.SIGTERM):
            say(f"STOPPED by hand {where}")
            return 1
        now = step.progress() if step.progress else 0
        stuck = 0 if now > before else stuck + 1
        if step.progress is None or stuck == 2:
            say(f"FAILED {where}")
            return 1
        before = now
        say(f"CRASHED {where}. Trying again")


def lock_it(lock) -> bool:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def status(states: list[tuple[str, bool]]) -> None:
    path = X.OUT / "m7_all.lock"
    with path.open() if path.exists() else contextlib.nullcontext() as lock:
        running = lock is not None and not lock_it(lock)
    print(f"done: {sum(d for _, d in states)} of {len(states)} steps known so far")
    print(("running: " if running else "next: ") + next((name for name, d in states if not d), "nothing, M7 is finished"))
    print(hours_left())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke", metavar="DECISION", default="", help=f"says '{X.GO_SMOKE}'")
    p.add_argument("--train", metavar="DECISION", default="", help=f"says '{X.GO_TRAIN}'")
    p.add_argument("--status", action="store_true")
    a = p.parse_args(argv)
    if a.status:
        status([(s.name, s.done()) for s in steps(a.smoke, a.train)])
        return 0
    left = hours_left()  # stops here if the prompts are not frozen and committed
    X.OUT.mkdir(parents=True, exist_ok=True)
    with (X.OUT / "m7_all.lock").open("w") as lock:
        if not lock_it(lock):
            print("ABORT: another m7_all.py, or a step that it started, is still running")
            return 1
        say(f"process group {os.getpgrp()}; {left}")
        while step := next((s for s in steps(a.smoke, a.train) if not s.done()), None):
            if step.command and (code := perform(step, lock)):
                return code
            if step.stop:
                say(step.stop + ("" if step.code else f". {hours_left()}"))
                return step.code
        say("M7 is finished; its result is in outputs/m7/accept.json. M10 needs its own decision")
        return 0 if X.read_json(X.OUT / "accept.json")["go"] else ASK


if __name__ == "__main__":
    sys.exit(main())
