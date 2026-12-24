"""M5 full teacher-trace run (D70). Resumable; every call is appended to a JSONL file, a restart skips what is done.

  m5_full.py --test-fallback   V4 Pro with arm B's exact prompt on the 78 pilot prompts B failed, 4 samples; prints the pre-registered checks
  m5_full.py --go-b            arm B (V4.1 Flash, reasoning off, prompted <think>) on all 2,000 SFT-pool prompts, 4 samples
  m5_full.py --go-f            fallback model only on prompts with no kept B trace, 4 samples (refuses unless the fallback test passed)
  m5_full.py --finalize        pick at most 2 kept traces per prompt (teacher logged), print counts per label / tactic / CWE branch,
                               the prompts with no trace, the fallback share; write outputs/m5_full/traces.jsonl (local)
  m5_full.py --audit N         N random kept traces (seed 42, half NVD, half ATT&CK) printed for the hand audit

Only SFT-pool prompts are sent, with the blind teacher instruction; no gold label and nothing from the holdout, temporal, validation or
GRPO partitions leaves the machine. Key: OPENROUTER_API_KEY from the environment, never printed or logged. Pace: 20 requests per minute.
"""

# ruff: noqa: E501
import argparse
import collections
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m5_pilot as P  # noqa: E402

ROOT, OUT = P.ROOT, P.ROOT / "outputs/m5_full"
SAMPLES, SEED_OFF, KEEP_MAX = 4, 100, 2
STOP_USD = 25.0  # default for other stages (D70); the full arm B run pauses at USD 2 (--pause-usd)
RPM = 20
CHATTER = re.compile(r"instruction|the user|user asks|Kimi|only (the )?answer|need answer|I'll respond|we need to (output|respond)|answer only|output only|system prompt|pinned", re.I)
# pre-registered fallback checks (set before the test run), on the pilot prompts arm B failed
FALLBACK_MIN_FORMAT, FALLBACK_MAX_CHATTER, FALLBACK_MAX_LENGTH, FALLBACK_MIN_COVER = 0.90, 0.10, 0.02, 0.10


def _prompt_version(version: str = "v1") -> str:
    from ctirl.data import prompts as pr

    if version == "v1":  # the prompt sent in the arm B run (D70); the label stays tied to the frozen v1 wording
        h = hashlib.sha256((pr.V1["TEACHER_SYSTEM_NONTHINK"] + pr.V1["CWE_TASK"] + pr.V1["ATTACK_TASK"] + pr.FORMAT).encode()).hexdigest()[:12]
    else:  # D73 wording
        h = hashlib.sha256((pr.TEACHER_SYSTEM_NONTHINK + pr.CWE_TASK + pr.ATTACK_TASK + pr.FORMAT).encode()).hexdigest()[:12]
    return f"teacher-nonthink-{version}-{h}"


PROMPT_VERSION = _prompt_version("v1")
PROMPT_VERSION_V2 = _prompt_version("v2")
WORKERS = 6


def all_rows() -> list[dict]:
    from m4_dedup import load_nvd
    from m4_pools import procedures

    sft = json.loads((ROOT / "data/m4/pools/sft.json").read_text())
    nvd_text = {i: t for i, t, _ in load_nvd()}
    proc_text = {p["id"]: p["text"] for p in procedures()}
    rows = []
    for kind in ("nvd", "attack"):
        for it in sft[kind]:
            text = (nvd_text if kind == "nvd" else proc_text)[it["id"]]
            if hashlib.sha256(text.encode()).hexdigest() != it["text_sha256"]:
                raise SystemExit(f"text hash differs from the frozen manifest for {it['id']}")
            rows.append({"id": it["id"], "family": "cwe" if kind == "nvd" else "attack", "gold": it["label"], "text": text,
                         "roots": it.get("roots", []), "tactics": it.get("tactics", [])})
    assert len(rows) == 2000
    return rows


class Pacer:
    def __init__(self, rpm: float):
        self.gap, self.next, self.lock = 60.0 / rpm + 0.05, 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            now = time.time()
            slot = max(now, self.next)
            self.next = slot + self.gap
        time.sleep(max(0.0, slot - now))


def send(arm: str, rows: list[dict], path: Path, label: str, rpm: float = RPM, stop_usd: float = STOP_USD, watch: bool = False) -> int:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        print("OPENROUTER_API_KEY is not set in the environment; nothing sent")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    done = {(d["id"], d["sample"]) for d in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
    todo = [(r, s) for r in rows for s in range(SAMPLES) if (r["id"], s) not in done]
    lock, pacer = threading.Lock(), Pacer(rpm)
    state = {"spent": 0.0, "stop": None, "n": 0}
    if path.exists():  # cost of this run only (the fallback test has its own file)
        state["spent"] = sum(json.loads(line).get("cost", 0.0) for line in path.read_text().splitlines())
    attempts: collections.deque = collections.deque()  # (time, ok) of every request, for the 5-minute error rate
    recent_fmt: collections.deque = collections.deque(maxlen=200)  # format-valid flag of the last 200 answered calls
    print(f"{label}: {len(todo)} calls to send ({len(done)} already done); billed so far ${state['spent']:.4f}; pace {rpm}/min; pause at ${stop_usd:.2f}", flush=True)

    def pause(reason: str):  # caller holds the lock; the first reason wins; nothing retries after it
        if not state["stop"]:
            state["stop"] = reason
            (OUT / "PAUSED.txt").write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {label}: {reason}\n")
            print(f"PAUSE: {reason}", flush=True)

    def note_attempt(ok: bool):  # caller holds the lock
        now = time.time()
        attempts.append((now, ok))
        while attempts and attempts[0][0] < now - 300:
            attempts.popleft()
        bad = sum(not a[1] for a in attempts)
        if watch and len(attempts) >= 20 and bad / len(attempts) > 0.05:
            pause(f"error rate {100 * bad / len(attempts):.1f}% over the last 5 minutes ({bad} of {len(attempts)} requests)")

    def one(task):
        row, sample = task
        for attempt in range(6):
            with lock:
                if state["stop"]:
                    return
                if state["spent"] >= stop_usd:
                    pause(f"billed ${state['spent']:.3f} reached the pause line ${stop_usd:.2f}")
                    return
            pacer.wait()
            began = time.time()
            resp = P.call(P.request_body(arm, row, sample, SEED_OFF), key)
            err = resp.get("error")
            with lock:
                note_attempt(err is None and "choices" in resp)
            if err is None and "choices" in resp:
                break
            if err and (err.get("status") or err.get("code")) in (429, 500, 502, 503, 504, -1) and attempt < 5:
                time.sleep(min(300, 10 * 2**attempt))  # back-off: 10, 20, 40, 80, 160 s
                continue
            with lock:
                pause(f"{label} error on {row['id']} after {attempt + 1} tries: {str(resp)[:300]}")
            return
        msg, u = resp["choices"][0]["message"], resp.get("usage", {})
        rec = {"id": row["id"], "sample": sample, "arm": arm, "model_returned": resp.get("model"), "provider": resp.get("provider"),
               "finish": resp["choices"][0].get("finish_reason"), "content": msg.get("content") or "",
               "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or "",
               "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
               "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0,
               "cost": u.get("cost", 0.0) or 0.0, "seconds": round(time.time() - began, 1)}
        with lock:
            state["spent"] += rec["cost"]
            state["n"] += 1
            if watch:
                recent_fmt.append(P.judge_format(rec, P.ARMS[arm]["mode"]))
                if len(recent_fmt) == 200 and sum(recent_fmt) / 200 < 0.85:
                    pause(f"format-valid rate {100 * sum(recent_fmt) / 200:.1f}% over the last 200 calls (limit 85%)")
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if state["n"] % 200 == 0:
                print(f"{label}: {state['n']} of {len(todo)} sent; billed ${state['spent']:.4f}", flush=True)

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(one, todo))
    print(f"{label}: finished {state['n']} calls; billed ${state['spent']:.4f}")
    if state["stop"]:
        print(f"STOP: {state['stop']}; waiting for the owner")
        return 2
    return 0


def judged(arm: str, path: Path, rows_by_id: dict):
    tok, sets = P.tokenizer(), P.pinned_sets()
    recs = [json.loads(line) for line in path.read_text().splitlines()]
    out = []
    for r in recs:
        j = P.judge(r, rows_by_id[r["id"]], P.ARMS[arm]["mode"], tok, sets)
        th = re.search(r"<think>(.*?)</think>", j["trace"], re.DOTALL)
        j["chatter"] = bool(CHATTER.search(th.group(1))) if th else False
        out.append((r, j))
    return out


def pilot_b_failed() -> list[str]:
    pilot_rows = {r["id"]: r for r in json.loads((P.OUT / "prompts.json").read_text())}
    js = judged("B", P.OUT / "arm_B.jsonl", pilot_rows)
    kept = collections.Counter(r["id"] for r, j in js if j["kept"])
    return sorted(i for i in pilot_rows if kept[i] == 0)


def test_fallback(send_calls: bool) -> int:
    failed = pilot_b_failed()
    rows = {r["id"]: r for r in all_rows()}
    path = OUT / "fallback_test.jsonl"
    if send_calls:
        code = send("F", [rows[i] for i in failed], path, "fallback test")
        if code:
            return code
    js = judged("F", path, rows)
    n = len(js)
    fmt = sum(j["format"] for _, j in js) / n
    chat = sum(j["chatter"] for _, j in js) / n
    length = sum(j["length_finish"] for _, j in js) / n
    exact = sum(j["exact"] and j["format"] and j["valid_id"] for _, j in js) / n
    kept_calls = sum(j["kept"] for _, j in js)
    covered = len({r["id"] for r, j in js if j["kept"]})
    cover = covered / len(failed)
    cost = sum(r["cost"] for r, _ in js)
    chat_kept = sum(j["chatter"] for _, j in js if j["kept"])
    leak = sum(bool(j["leak"]) for _, j in js) / n  # reported beside the checks; not part of the pre-registered pass rule
    print(f"fallback test: V4 Pro 0813, arm B's exact prompt, {len(failed)} prompts B failed in the pilot, {n} calls, billed ${cost:.4f}")
    print(f"  exact-match yield {100 * exact:.1f}% of calls; kept {kept_calls} calls ({100 * kept_calls / n:.1f}%); prompts with at least one kept trace {covered} of {len(failed)} ({100 * cover:.1f}%)")
    print(f"  format valid {100 * fmt:.1f}% (need >= {100 * FALLBACK_MIN_FORMAT:.0f}%); chatter {100 * chat:.1f}% (need <= {100 * FALLBACK_MAX_CHATTER:.0f}%); length finish {100 * length:.1f}% (need <= {100 * FALLBACK_MAX_LENGTH:.0f}%); cover {100 * cover:.1f}% (need >= {100 * FALLBACK_MIN_COVER:.0f}%); chatter among kept {chat_kept} of {kept_calls}")
    print(f"  post-version leakage in the think block {100 * leak:.1f}% of calls ({sum(bool(j['leak']) for _, j in js)} of {n}); triggers {dict(collections.Counter(x.split(':')[0] + ':' + x.split(':')[1] for _, j in js for x in j['leak']).most_common(6))}")
    ok = fmt >= FALLBACK_MIN_FORMAT and chat <= FALLBACK_MAX_CHATTER and length <= FALLBACK_MAX_LENGTH and cover >= FALLBACK_MIN_COVER
    print("  FALLBACK " + ("PASSES" if ok else "FAILS"))
    (OUT / "fallback_result.txt").write_text("pass\n" if ok else "fail\n")
    return 0


def pick(rows):
    """at most KEEP_MAX kept traces per prompt: arm B first, fallback only for prompts with no kept B trace; distinct text; teacher logged"""
    by = {r["id"]: r for r in rows}
    jb = judged("B", OUT / "arm_B.jsonl", by)
    jf = judged("F", OUT / "arm_F.jsonl", by) if (OUT / "arm_F.jsonl").exists() else []
    traces, per = [], collections.defaultdict(list)
    for tag, js in (("B", jb), ("F", jf)):
        for r, j in sorted(js, key=lambda x: (x[0]["id"], x[0]["sample"])):
            if j["kept"] and (tag == "B" or not any(t["teacher"] == "B" for t in per[r["id"]])) and len(per[r["id"]]) < KEEP_MAX:
                if j["trace"] in {t["trace"] for t in per[r["id"]]}:
                    continue
                t = {"id": r["id"], "sample": r["sample"], "teacher": tag, "model": r["model_returned"], "trace": j["trace"], "think_tokens": j["think_tokens"], "chatter": j["chatter"], "prompt_version": PROMPT_VERSION}
                per[r["id"]].append(t)
                traces.append(t)
    return by, traces, per, jb, jf


def finalize() -> int:
    rows = all_rows()
    by, traces, per, jb, jf = pick(rows)
    (OUT / "traces.jsonl").write_text("".join(json.dumps(t) + "\n" for t in traces))
    n = len(rows)
    print(f"prompts {n}; with a kept trace {len(per)}; without {n - len(per)}; kept traces {len(traces)} (B {sum(t['teacher'] == 'B' for t in traces)}, fallback {sum(t['teacher'] == 'F' for t in traces)}); fallback share {100 * sum(t['teacher'] == 'F' for t in traces) / max(len(traces), 1):.1f}% of traces, {len({t['id'] for t in traces if t['teacher'] == 'F'})} prompts")
    print(f"chatter flag on kept traces: {sum(t['chatter'] for t in traces)} of {len(traces)}")
    cb = sum(r["cost"] for r, _ in jb)
    cf = sum(r["cost"] for r, _ in jf)
    print(f"billed: B ${cb:.3f}, fallback ${cf:.3f}")
    print("B stage alone: prompts with a kept B trace", len({r['id'] for r, j in jb if j['kept']}), "of", n, "; B calls kept", sum(j["kept"] for _, j in jb), "of", len(jb), f"({100 * sum(j['kept'] for _, j in jb) / max(len(jb), 1):.1f}%); format valid {100 * sum(j['format'] for _, j in jb) / max(len(jb), 1):.1f}%")
    stats = collections.defaultdict(lambda: [0, 0, 0])  # prompts, prompts with trace, traces
    for r in rows:
        keys = [f"label {r['gold']}"] + ([f"tactic {t}" for t in r["tactics"]] if r["family"] == "attack" else [f"CWE branch {b}" for b in r["roots"]])
        for k in keys:
            stats[k][0] += 1
            stats[k][1] += r["id"] in per
            stats[k][2] += len(per.get(r["id"], []))
    for pre in ("tactic ", "CWE branch "):
        print(f"\nper {pre.strip()} (prompts with a trace / prompts; traces kept):")
        for k, (a, b, c) in sorted(stats.items()):
            if k.startswith(pre):
                print(f"  {k[len(pre):]}: {b}/{a} ({100 * b / a:.0f}%), {c} traces")
    labels = {k: v for k, v in stats.items() if k.startswith("label ")}
    zero = sorted(k[6:] for k, v in labels.items() if v[1] == 0)
    print(f"\nlabels: {len(labels)} in the SFT pool; with at least one kept trace {len(labels) - len(zero)}; with none {len(zero)}: {', '.join(zero)}")
    print("\nper label (prompts with trace / prompts), labels with fewer than all covered:")
    print("  " + "; ".join(f"{k[6:]} {v[1]}/{v[0]}" for k, v in sorted(labels.items()) if v[1] < v[0] and v[0] >= 5))
    miss = sorted(r["id"] for r in rows if r["id"] not in per)
    (OUT / "no_trace.txt").write_text("\n".join(f"{i}\t{by[i]['gold']}" for i in miss) + "\n")
    print(f"\nprompts with no trace ({len(miss)}), id and gold label saved to outputs/m5_full/no_trace.txt (local); by family: {dict(collections.Counter(by[i]['family'] for i in miss))}")
    print("ids:", ", ".join(miss))
    return 0


def audit(n: int) -> int:
    rows = all_rows()
    by, traces, per, _, _ = pick(rows)
    rng = random.Random(42)
    half = n // 2
    fam = lambda t: by[t["id"]]["family"]  # noqa: E731
    sel = rng.sample([t for t in traces if fam(t) == "cwe"], half) + rng.sample([t for t in traces if fam(t) == "attack"], n - half)
    for k, t in enumerate(sel, 1):
        r = by[t["id"]]
        print(f"\n=== [{k}] {t['id']} teacher {t['teacher']} gold {r['gold']} think_tokens {t['think_tokens']} chatter {t['chatter']}")
        print("TEXT:", r["text"][:500].replace("\n", " "))
        print(t["trace"])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-fallback", action="store_true")
    ap.add_argument("--score-fallback", action="store_true")
    ap.add_argument("--go-b", action="store_true")
    ap.add_argument("--go-f", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--audit", type=int)
    ap.add_argument("--rpm", type=float, default=60.0)
    ap.add_argument("--pause-usd", type=float, default=2.0)
    a = ap.parse_args()
    if a.test_fallback:
        return test_fallback(True)
    if a.score_fallback:
        return test_fallback(False)
    if a.go_b:
        return send("B", all_rows(), OUT / "arm_B.jsonl", "arm B full", rpm=a.rpm, stop_usd=a.pause_usd, watch=True)
    if a.go_f:
        if (OUT / "fallback_result.txt").read_text().strip() != "pass":
            print("the fallback test did not pass; no fallback run")
            return 1
        rows = all_rows()
        by = {r["id"]: r for r in rows}
        _, _, per, _, _ = pick(rows)
        return send("F", [by[i] for i in sorted(by) if i not in per], OUT / "arm_F.jsonl", "fallback full")
    if a.finalize:
        return finalize()
    if a.audit:
        return audit(a.audit)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
