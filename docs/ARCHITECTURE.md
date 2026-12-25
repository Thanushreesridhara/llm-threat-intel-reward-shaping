# Architecture

This document describes the project as it stands after the M5 pilot (2026-12-23).
It tells you what exists, what is running, and what is planned.
Every part that is not built yet carries the word **planned**.
The text follows ASD-STE100 Simplified Technical English in part. Section 12 gives the measured sentence lengths and lists where the text does not follow the rules.

The research reasoning stays in its own documents. Read them for the why:
- [docs/design.md](design.md): the question, the arms, the data and the safeguards.
- [DECISIONS.md](../DECISIONS.md): each decision, its reason and its date (D1 to D70).
- [reports/](../reports/): one report per milestone, with commands, versions and numbers.
- `docs/PLAN.md` and `docs/BRIEF.md` are local files. They are not in the repository. Nobody edits `docs/PLAN.md`.

## 1. Status at a glance

| Milestone | Content | State |
|---|---|---|
| M0 | Scaffold, `scripts/check_env.py` | done |
| M1 | Environment, GRPO smoke run, Week 1 profile | done ([reports/week1_profile.md](../reports/week1_profile.md)) |
| M2 | Reward functions, answer schema, tests | done ([reports/M2.md](../reports/M2.md)) |
| M3 | Evaluation harness, baselines B1 and B2, reference model | done ([reports/M3.md](../reports/M3.md)) |
| M4 | Data layer, dedup, five pools, freeze | done, frozen, tag `m4-freeze` ([reports/M4.md](../reports/M4.md)) |
| M5 | Teacher traces | closed with an exception: the set for SFT is v2.4, frozen although it **failed** the 100-trace audit (D84, [reports/M5_v2.md](../reports/M5_v2.md)). Earlier: pilot ([reports/M5_pilot.md](../reports/M5_pilot.md)), arm B run ([reports/M5_full.md](../reports/M5_full.md)), v1 ([reports/M5_freeze.md](../reports/M5_freeze.md)) |
| M6 | Model A (supervised fine-tuning) | six models trained and compared; the choice of Model A waits for the owner (D92, D95, D98) |
| M7 | Control arms B' and B'' (GRPO) | **planned** |
| M8 | Model C (GRPO with the ontology reward) | **planned** |
| M9 | Ablations C1 and C2 | **planned** |
| M10 | Full evaluation on the sealed test pools | **planned** |
| M11 | Faithfulness and failure audit | **planned** |
| M12 | Manuscript | **planned** |
| M13 | Release | **planned** |
| Phase 2 (M14, M15, M16) | Self-training and bounded recipe search | **planned**, starts only on the owner's go |

Each milestone ends with a report.
Some milestones also end with a gate. At a gate, work stops until the owner says "go" in chat.

## 2. The research question in one paragraph

A taxonomy mapping can be nearly right. A predicted ID can be the parent, a child or a sibling of the correct ID.
The project asks one question. Does a reward that gives partial credit by ontology distance train a 4B model better than an exact-match reward, or better than credit for the direct parent and child only?
Only the reward for a valid, non-exact ID differs between the arms. See [docs/design.md](design.md).

## 3. End-to-end pipeline

```mermaid
flowchart TD
    SRC["Sources<br/>ATT&CK v17.1 STIX, CWE 4.17, NVD snapshot"] --> DEDUP["Dedup gate<br/>stage 1 keys, stage 2a MinHash, stage 2b embeddings at 0.85"]
    DEDUP --> POOLS["Five frozen pools (M4)<br/>holdout, temporal, validation, SFT, GRPO"]
    POOLS -->|"SFT pool, 2,000 prompts"| TEACH["Teacher traces (M5)<br/>cascade in section 8"]
    TEACH -->|"kept traces"| SFT["Model A: supervised fine-tuning (M6, choice open)"]
    SFT --> PRUNE["Hardness pruning of the GRPO pool<br/>with Model A (start of M7, planned)"]
    POOLS -->|"GRPO pool, 7,000 raw items"| PRUNE
    PRUNE --> GRPO["Dr. GRPO from Model A (planned)<br/>B', C and control R, plus C1 and C2"]
    REW["Reward functions (built, M2)<br/>format + ID term + brevity"] --> GRPO
    POOLS -->|"validation pool, 500"| DEV["Dev-Select and Dev-Accept<br/>all decisions (planned use)"]
    GRPO --> DEV
    POOLS -->|"holdout 1,750 and temporal 600"| EVAL["Final evaluation (M10, planned)<br/>one pass, sealed pools"]
    BENCH["CTIBench, CyberSOCEval,<br/>MMLU-Pro subset, safety slice"] --> EVAL
    GRPO --> EVAL
    HARNESS["Evaluation harness (built, M3)<br/>baselines B1 and B2"] -.-> EVAL
```

Notes on the diagram:
- The hardness pruning step needs Model A. For that reason it happens at the start of M7, not in M4.
- If fewer than 3,000 GRPO prompts survive pruning, the team asks the owner before it adds more.
- One pruned pool serves every GRPO run, including C1. This keeps the comparisons clean.
- The sealed pools are evaluated one time at M10 for Phase 1. Nobody uses them for tuning, filtering or model selection.

## 4. Components that exist

### 4.1 Code layout

| Path | Content |
|---|---|
| `src/ctirl/rewards/` | Graph builders, ID rewards, format and brevity rewards, answer parser, composite wiring |
| `src/ctirl/eval/` | Task loaders, scoring, paired bootstrap, safety and CyberSOCEval scorers, frozen entity list |
| `src/ctirl/data/prompts.py` | Student prompt and teacher system prompts |
| `src/ctirl/utils/pins.py` | Pinned model identifiers |
| `src/ctirl/train/` | SFT (`sft.py`) and GRPO (`grpo.py`). The GRPO code is tested on the CPU only and has trained nothing ([reports/M7_code.md](../reports/M7_code.md)) |
| `src/ctirl/rsi/` | Empty package |
| `scripts/` | Download, dedup, pool, freeze, evaluation and M5 scripts |
| `tests/` | 528 tests pass (`.venv/bin/python -m pytest -q`) |
| `data/manifests/` | Hash manifests and count files (committed) |
| `data/PROVENANCE.md` | Pinned versions, URLs and hashes |

`data/*` is git-ignored, except `data/PROVENANCE.md` and `data/manifests/`. `logs/`, `outputs/` and `checkpoints/` are also git-ignored.

### 4.2 Environment
- Hardware: one RTX 5070 Ti with 16 GB, Windows 11 with WSL2 (Ubuntu 24.04).
- Pinned stack: torch 2.14.0 (CUDA 13.0), vLLM 0.33.0, Unsloth 2026.12.13, TRL 1.20.0, transformers 5.18.0, PEFT 0.22.0. The full list is in `uv.lock`.
- Student model: `Qwen/Qwen3-4B`, revision `1cfa9a7208912126459214e8b04321603b3df60c`, 4-bit NF4 with LoRA, thinking mode on.
- Unsloth and vLLM run in one process (colocation). The M1 smoke run proved this.
- The 12.6 GB device peak fits in 16 GB with `gpu_memory_utilization=0.65`.
- A 500-step GRPO run takes about 15.4 h at 8 prompts per step. It takes 7.8 h at 4 prompts per step.
- 96% of completions from the untrained model hit the 1,024-token cap (M1 finding).

### 4.3 Answer format
The student writes one think block and one answer block. See [docs/answer_schema.md](answer_schema.md).

```
<think>
free-text reasoning
</think>

<answer>T1059.001</answer>
```

- The ID pattern for ATT&CK is `T\d{4}(\.\d{3})?`. The ID pattern for CWE is `CWE-\d+`.
- The primary ID is the first ID of the task family inside the answer block.
- Exactly one `<answer>` block must exist. If not, there is no prediction.
- `T1059.0011` and `T10590` parse as nothing. The parser does not shorten them to a real ID.
- CWE numbers compare without leading zeros. `CWE-089` equals `CWE-89`.
- Training uses the strict parser. Evaluation uses a tolerant parser: it takes the answer block, or else the last ID after `</think>`.
- A completion cut off inside the think block has no prediction in either parser.
- Evaluation reports format compliance as its own column.

### 4.4 Taxonomy graphs
- The ATT&CK graph (`src/ctirl/rewards/graph.py`) has only techniques and sub-techniques as nodes. Edges run from parent to child.
- Each node has `tactics` (a `frozenset`), `revoked` and `x_mitre_deprecated`.
- A sub-technique without tactics inherits the tactics of its parent.
- The real v17.1 graph has 823 technique nodes. 679 are active. Every active sub-technique has exactly one parent.
- `validate_gold_ids` fails the dataset build if a gold ID is unknown, revoked or deprecated.
- The CWE graph (`src/ctirl/rewards/cwe.py`) uses ChildOf edges from views `1000` and `1003`. It has 943 nodes for CWE 4.17.
- Each CWE node carries a `category` set. This set holds the node and its ancestors up to 2 hops (`CATEGORY_HOPS`), without the Pillar nodes.
- A CWE node can have several parents. The reason for these views is in [docs/cwe_reward_proposal.md](cwe_reward_proposal.md).

### 4.5 Evaluation harness (M3)
- Tasks: CTIBench (`ate`, `rcm`, `vsp`, `mcq`), a 200-question MMLU-Pro subset, a CyberSecEval safety slice, and CyberSOCEval (malware and threat intelligence, on fixed subsets).
- Runner: `scripts/run_eval.py`. Scoring and statistics are in `src/ctirl/eval/`.
- Primary decoding: T=0.6, top_p=0.95, top_k=20, min_p=0, three samples per prompt. Greedy decoding is a secondary column.
- Results are reported at 1,024 and at 4,096 generated tokens. One generation with a 4,096 cap gives both views.
- Paired bootstrap: 1,000 resamples, seed 42. A difference counts only if the lower bound of its 95% interval is above zero.
- The benchmark files are frozen by SHA-256. `scripts/verify_frozen.py` checks them (217 files at M3).
- Baselines done: B1 (zero-shot) and B2 (3-shot) on Qwen3-4B. The reference model `fdtn-ai/Foundation-Sec-8B-Reasoning` is a reference only. It is not a baseline for the claims.
- The B1 latency figure of 350 tok/s at one request is withdrawn (D65). The D53 re-measurement replaces it.

### 4.6 Entity list (for the faithfulness index)
- The Evidence Precision Index (EPI) measures how many entities in a reasoning chain also appear in the prompt.
- The entity list has 14 types. It is frozen in `src/ctirl/eval/entities.py`. Its hash is in `data/manifests/entity_list.json`.
- `load_frozen()` refuses a changed list. No model output has been scored with this list.
- About a third to a half of the prompts have an empty entity set. The EPI is undefined for them.
- The empty-entity rule removes these prompts from the EPI denominator. Every EPI figure must show the zero-entity share beside it.
- EPI on procedure texts is descriptive only. The main faithfulness claim rests on NVD items (D61).
- No EPI threshold is set. The team proposes one after the M5 audit and does not apply it without the owner's approval.

## 5. Reward ladder

Three arms share one reward structure. The total reward is the sum of three terms: format, ID and brevity.

```mermaid
flowchart TD
    G{"Gold ID active<br/>in the graph?"} -->|"no: counter +1"| M0["0.0 missing gold"]
    G -->|yes| P{"Prediction active?<br/>(no prediction counts as inactive)"}
    P -->|no| INV["-0.5 invalid"]
    P -->|yes| E{"Prediction equals gold?"}
    E -->|yes| EX["+1.0 exact"]
    E -->|no| ARM{"Which arm?"}
    ARM -->|"B' binary"| BZ["0.0"]
    ARM -->|"B'' shallow"| SH{"Direct parent or child?"}
    SH -->|yes| SH5["+0.5"]
    SH -->|no| SH0["0.0"]
    ARM -->|"C ontology"| O1{"Prediction is the<br/>parent of gold?"}
    O1 -->|yes| C5["+0.5"]
    O1 -->|no| O2{"Prediction is a<br/>child of gold?"}
    O2 -->|yes| C4["+0.4"]
    O2 -->|no| O3{"Same parent<br/>(sibling)?"}
    O3 -->|yes| C15["+0.15"]
    O3 -->|no| O4{"ATT&CK: shared tactic<br/>CWE: shared category"}
    O4 -->|yes| C05["+0.05"]
    O4 -->|no| C0["0.0 disconnected"]
```

Format term (`reward_format`), added to every arm:

| Completion | Value |
|---|---|
| One of each tag, in order, with text in both blocks | +0.5 |
| Well-formed but one block is empty | -0.2 |
| A tag is missing or repeated, text sits outside the blocks, or a stray `<think>` appears with thinking off | -0.5 |

Brevity term (`reward_brevity`), added to every arm except C2:
- The term looks at the closed think block only. With no think block, it returns 0.0.
- A think block over 750 words (`MAX_WORDS`) costs 0.002 per extra word. The cost is capped at 1.0.
- A think block over 16 words with more than 25% repeated 4-grams (`MAX_REPETITION_RATIO` is 0.25) costs 0.8.
- The two penalties add.

Totals before brevity, from [docs/answer_schema.md](answer_schema.md):

| Completion | Format | ID term | Total |
|---|---|---|---|
| Well formed, exact | +0.5 | +1.0 | +1.5 |
| Well formed, valid but unrelated | +0.5 | 0.0 | +0.5 |
| Well formed, invented ID | +0.5 | -0.5 | 0.0 |
| Truncated at the cap | -0.5 | -0.5 | -1.0 |

Constraints:
- All three arms use one gate (`ontology.gate`). The ceiling (+1.0), the invalid penalty (-0.5) and the bad-gold handling are identical.
- A reward function never raises an error during training. A bad gold ID returns 0.0 and a logged counter (`missing_gold_count`) goes up.
- The dataset build fails on a bad gold ID. A bad gold ID at reward time is therefore a defect signal.
- A completion with a broken format but exactly one answer block still has its ID scored. The format term carries the penalty.
- The ordering exact > parent > child > sibling > shared tactic > disconnected > invalid holds. A test checks it.
- The ontology tiers and the arm table are in [docs/design.md](design.md).
- `reward_functions(arm, graphs, brevity=True)` in `composite.py` builds the list for TRL. `brevity=False` is ablation C2.
- Arm keys are `ontology` (C, C1, C2), `binary` (B') and `shallow` (B'').
- The dataset must carry the columns `gold_id` and `family` (`attack` or `cwe`).
- The reward code is covered by tests. It is **not** yet used in any training run.

## 6. Pools and the M4 freeze

```mermaid
flowchart LR
    subgraph IN["Inputs"]
        NVD["NVD descriptions with one primary CWE<br/>156,460 usable"]
        PROC["ATT&CK procedure examples<br/>15,049 usable"]
    end
    NVD --> EX["Exclusions<br/>dedup flags, exact duplicates,<br/>post-cutoff CVEs held for the temporal pool"]
    PROC --> EX2["Exclusions<br/>under 10 words, tied to a test page,<br/>stage 2b flags, duplicates"]
    EX --> DRAW["Draw, seed 42<br/>caps: 3% per CWE or technique"]
    EX2 --> DRAW
    DRAW --> H["holdout 1,750<br/>875 NVD, 875 ATT&CK<br/>sealed"]
    DRAW --> T["temporal 600<br/>150 NVD, 450 ATT&CK<br/>sealed"]
    DRAW --> V["validation 500<br/>Dev-Select 250, Dev-Accept 250"]
    DRAW --> S["SFT 2,000<br/>1,000 NVD, 1,000 ATT&CK"]
    DRAW --> R["GRPO 7,000 raw<br/>3,500 NVD, 3,500 ATT&CK"]
    H & T & V & S & R --> FRZ["freeze_m4.py<br/>writes data/m4/pools/*.json and the manifest"]
    FRZ --> VER["verify_frozen.py<br/>must pass"]
    VER --> TAG["Git tag m4-freeze"]
```

Draw order: holdout, temporal, validation, SFT, GRPO. The seed is 42.

| Pool | Items | Use |
|---|---|---|
| holdout | 1,750 | Sealed. Evaluated once at M10 (Phase 1). Serves as the Phase 2A pool in Phase 2 |
| temporal | 600 | Sealed. Tests newer CVEs and the changed ATT&CK taxonomy. Scored strict v19/v20 and crosswalk-mapped |
| validation | 500 | Dev-Select (250) and Dev-Accept (250). All decisions use this pool |
| SFT | 2,000 | Source of teacher-trace prompts |
| GRPO | 7,000 | Raw candidate pool. 1,000 of them form SFT-choice and stay out of all GRPO training (D87). Model A prunes the rest: only prompts with 8 of 8 right answers are dropped (D88, D90, **planned**) |

The temporal pool has 3 items per technique (4 for new techniques) and 4 per CWE. The other pools have a cap of 3% of the pool per CWE and per technique.

Dedup against 5,610 benchmark test items:
1. Stage 1 compares entity keys (CVE IDs, source page URLs) and exact normalised text.
2. Stage 2a compares MinHash signatures (128 permutations, 5-word shingles, exact Jaccard above 0.85).
3. Stage 2b compares sentence embeddings (`sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`) at cosine 0.85.
- Stage 2b runs in a separate environment, `.venv-embed`.
- The threshold 0.85 is a judgement call. A hand check found 7 near-duplicates in 30 pairs between 0.88 and 0.92. No threshold separates them cleanly (D63, D64).
- 217 pairs at 0.85 inside a pool stay in place. They are not removed.

The freeze:
- `data/m4/pools/*.json` hold IDs, labels and text hashes. They hold no text. They stay local until M13.
- Committed: `data/manifests/m4_partitions.sha256`, `data/manifests/m4_expected_counts.json` and `data/manifests/m4_backup.txt`.
- `scripts/verify_frozen.py` checks that the pools are disjoint by ID and by cosine 0.85. It also checks counts, caps, the cutoff side and the benchmark flags.
- The check for duplicates inside a pool is permanent. A test covers it.
- The freeze check found a defect before the freeze (D65). Two ATT&CK items sat twice in the GRPO pool. The fix changed only the GRPO ATT&CK counts.
- One backup of the ID lists exists outside the repository folder. Its SHA-256 is in D66.
- Any later change is a logged amendment. It needs the owner's approval.

Known imbalances (full tables in [reports/M4.md](../reports/M4.md)):
- 159 distinct CWE labels exist. The top 10 hold 59.2% of the usable NVD items. The per-label cap addresses this.
- The tactics reconnaissance, impact, lateral-movement and exfiltration are thin. The holdout pools them as a "rare" group of 29 items.
- The validation pool holds only 7 items of the rare group. Dev-Select and Dev-Accept cannot judge this group.
- The ATT&CK procedure texts are short. The median is 12 words.
- The CWE root CWE-435 and CWE-697 have 1 item each in the SFT pool.

Temporal pool rules (pre-registered, D64, D65):
- The language-drift claim uses temporal items over unchanged techniques whose newest cited source is on or after 2025-06-01 (102 items). This is the stricter version.
- The full unchanged group (192 items) is the broader version.
- If the two disagree, the report gives the stricter one, with the broader one beside it.
- The effect measure is temporal accuracy against holdout accuracy on unchanged techniques, with intervals over techniques.

ATT&CK labels use v17.1. Of 679 active v17.1 IDs, 195 changed tactic set by v19.2. This is mainly because v19 split Defense Evasion into Stealth and Defense Impairment. A strict v19/v20 score penalises tactic names the model never saw. The crosswalk-mapped score exists for this reason. The only crosswalk file is `de-split-crosswalk.json` (v18 to v19). It does not cover v17.1 to v18 or v19 to v20.

## 7. Teacher traces (M5)

### 7.1 Why a teacher
Model A starts from a supervised fine-tuning step. The step needs reasoning traces in the `<think>` and `<answer>` format.
A hosted open-weight model writes them. The student model already writes `<think>` by itself. The SFT mainly teaches the `<answer>` structure and the trace style. Ablation C1 (no SFT) tests whether the SFT is needed at all.

### 7.2 Rules for the teacher
- The teacher works blind. No gold label goes into the prompt.
- Only prompts from the SFT pool leave the machine. Nothing from the holdout, temporal, validation or GRPO pools leaves it.
- The teacher system prompts name the pinned versions: ATT&CK Enterprise v17.1 and CWE 4.17. They list the 14 v17.1 tactic names. They do not name later tactics.
- Prompt templates are in `src/ctirl/data/prompts.py`: `TEACHER_SYSTEM_NATIVE` and `TEACHER_SYSTEM_NONTHINK`.
- Settings for every arm: temperature 0.7, top_p 0.95, 2,048 max tokens.

### 7.3 Keep rules (D68)
A trace is kept only if all of these are true:
1. The format is valid (the strict format reward gives +0.5).
2. The ID exists in the pinned set (an active v17.1 technique or a CWE 4.17 node).
3. The ID equals the gold label.
4. The think block has at most 800 Qwen tokens (`THINK_LIMIT`).
5. `finish_reason` is not `length`.
6. The think block has no ATT&CK ID absent from v17.1, no later tactic name (`stealth`, `defense impairment`) and no unknown `TA` ID.

A plain-English use of the word "stealth" also counts as a leak under rule 6. The report counts it separately.

Since D72, two more rules reject a trace:
- The think block copies a run of 6 or more words from the teacher instructions.
- The think block talks about the version (`v17.1`, `CWE 4.17`, `pinned`, "exists in ...").

The unknown tactic ID rule now matches `TA0` and three digits only. The name `TA2541` is a threat actor, not a tactic.

### 7.4 Provider and data terms
- Route: OpenRouter, with one named provider, DeepInfra. The endpoints are `deepinfra/fp8` (DeepSeek models) and `deepinfra/bf16` (Kimi).
- Request flags: `provider.only` with one endpoint, `allow_fallbacks=false`, `data_collection=deny`, `zdr=true`, `enforce_distillable_text=true`, `require_parameters=true`.
- DeepInfra terms, Section 7(b): the provider does not sell customer data. It does not train on it. It does not retain it beyond processing. Listed exceptions apply (support, metadata, legal or abuse retention, opt-in features).
- No clause restricts the use of outputs to train other models. The terms forbid a use that competes with the provider and forbid export of output to sanctioned parties (D69, D70).
- Licences: DeepSeek V4.1 Flash 1214 and V4 Pro 0813 are MIT. The Kimi K3.1-Pro licence permits fine-tuning and derivative works.
- A change in OpenRouter's zero-data-retention listing is a risk to report.
- The key is in the environment variable `OPENROUTER_API_KEY`. The scripts use it only to send requests. Nothing prints or logs it.

### 7.5 Pilot results (D68, D69)
The pilot used 200 SFT-pool prompts (100 NVD, 100 ATT&CK), 2 samples each, on four arms. It cost $1.10 in total. See [reports/M5_pilot.md](../reports/M5_pilot.md).

| Arm | Teacher and mode | Kept | Format valid | Cost per kept trace |
|---|---|---|---|---|
| A | V4.1 Flash, native thinking, effort low | 55.0% | 94.0% | $0.0002 |
| B | V4.1 Flash, reasoning off, prompted short rationale | 54.8% | 95.8% | $0.0001 |
| C | Kimi K3.1 Pro, native thinking, effort low | 42.2% | 72.0% | $0.0041 |
| D | V4 Pro 0813, native thinking, effort low | 53.2% | 95.8% | $0.0016 |

Findings:
- The yields of A, B and D are within noise. The binomial standard error is about 2.5 points for 400 calls.
- Native-thinking traces from API teachers carry instruction chatter. The think block talks about the prompt ("need only answer"). A phrase count flags about 100% of A, 87% of C, 26% of D and 5% of B. The regex is crude.
- Kimi fails the format check on 28% of its outputs. It also writes two think blocks in 7 calls.
- Some traces recall the label from memory ("the procedure example from MITRE for T1486"). They do not reason toward it.
- Rare labels yield about 41% to 46% on arms A, B and D. Kimi yields 32%.
- One V4 Pro trace looped on one ATT&CK ID 96 times. It adds 96 to the leak trigger count of arm D but only one of the 11 leaking calls (2.8%).
- Harness defect 1: with `reasoning.effort=none`, the provider put the arm B think text in the `reasoning` field (383 of 400 calls). The first score read 0%. Scoring now rebuilds the trace from that field.
- Harness defect 2: arm C hit a limit of 20 requests per minute for new accounts. `scripts/m5_pilot.py` now paces arm C.
- Both defects are fixed in the scripts. No call was repeated beyond the approved pilot.

### 7.6 Scripts
- `scripts/m5_pilot.py`: the pilot. Without flags it does a dry run. It sends nothing and does not read the key.
  - `--go [--arms BADC]` sends the calls.
  - `--score` scores the saved answers.
  - `--read ARM` prints 20 random traces of one arm.
  - The run stops by itself at $10 billed.
- `scripts/m5_full.py`: the full run.
  - `--test-fallback` and `--score-fallback`
  - `--go-b`
  - `--go-f`
  - `--finalize`
  - `--audit N`
- Both scripts append every call to a JSONL file under `outputs/`. A restart skips finished calls.
- `scripts/m5_freeze.py` re-scores arm B with the D72 rules, reports coverage and freezes the trace set. `--check` verifies the hash.
- `scripts/m5_audit.py --select` builds the 100-trace audit set and the 30-trace file for the owner's independent read.
- Outputs are local. They are not in the repository. Only counts and the hash are committed.

## 8. The M5 cascade

```mermaid
flowchart TD
    P["2,000 SFT-pool prompts<br/>no gold label sent"] --> B["Arm B: V4.1 Flash, reasoning off,<br/>prompted short think rationale<br/>4 samples per prompt<br/>(planned, after the fallback test)"]
    B --> J1{"Keep rules<br/>section 7.3"}
    J1 -->|"kept"| K1["Keep at most 2 traces per prompt<br/>teacher logged: B"]
    J1 -->|"no kept trace"| T{"Fallback test<br/>passed?"}
    T -->|"no"| NEW["Stop and propose<br/>another fallback teacher"]
    T -->|"yes"| F["Fallback: V4 Pro 0813 with<br/>arm B's exact prompt<br/>4 samples per prompt"]
    F --> J2{"Keep rules"}
    J2 -->|"kept"| K2["Keep at most 2 traces<br/>teacher logged: F"]
    J2 -->|"none"| NT["No-trace list"]
    K1 --> OUT["traces.jsonl (local)"]
    K2 --> OUT
    OUT --> AUD["Report, show 5 NVD and 5 ATT&CK arm B traces,<br/>then the 50-trace audit, before any SFT"]
    NT --> AUD
```

State on 2026-12-23: the arm B run is done and the trace set is frozen (D72). The V4 Pro fallback failed its test and does not run. The recovery test for broad labels is skipped, because "most specific" is in the student prompt. The 2,658 frozen traces cover 1,397 of 2,000 prompts.

Update on 2026-12-24 (D73): the prompt wording changed. The student and teacher prompts now ask for the ID the text supports. A more specific child ID needs a stated defining detail. The v1 set stays frozen. A v2 run (`scripts/m5_v2.py`, 8 samples per prompt) is done. Its candidate set is not frozen yet. It waits for the owner's read of 30 traces. The new keep rules are in `scripts/m5_rules.py`. The judge-model screen did not meet its use rule. It is not used.

The owner read 30 v2 traces and found 6 clear failures. The gate allows 3. Round-2 filters and a new selection rule (`docs/m5_v2_selection_rule.md`) followed. The first version of the new selection failed the ATT&CK leaf coverage gate (74.8% against 80.8% for v1). D74 amends the rule: one filter becomes a selection preference. The amended selection passes the coverage gates. No set is frozen. The audit and a fresh read of 30 traces are next.

Update on 2026-12-25 (D84): several rounds followed (D75 to D83). The set used for SFT is v2.4: 2,702 traces for 1,464 of 2,000 prompts. It failed the 100-trace audit on two criteria (answer follows 93, relations correct 86, limit 95 each) and is frozen as a documented exception. v1 and v2 are references only. No claim is made that the model's explanations are reliable.

Fallback test (D70):
- Model: V4 Pro 0813 (`deepinfra/fp8`) with arm B's exact prompt and settings.
- Prompts: the 78 pilot prompts on which arm B had no kept trace. Each prompt gets 4 samples (312 calls).
- The team set the pass rule before the run. All four conditions must hold:
  - Format valid in at least 90% of calls.
  - Chatter in at most 10% of calls.
  - Length cut-offs in at most 2% of calls.
  - At least 10% of the 78 prompts get a kept trace.
- If the test fails, the fallback does not run. The team proposes another teacher.
- The fallback prompts are hard by construction. Arm B already failed on them. A low yield is expected.

Full-run rules (D70):
- Pace: 20 requests per minute for every call. 8,000 calls take about 6.8 hours at this pace. In the pilot, V4.1 Flash ran without this limit. The owner can lift the pace for V4.1 Flash and V4 Pro.
- The run is resumable. Seeds are offset by 100 so they do not repeat the pilot samples.
- The script retries a transient error (429, 5xx, network) with back-off. It stops on any other error.
- Selection: arm B traces first, distinct text, lowest sample index. The fallback only fills prompts with no kept arm B trace.
- The chatter flag is stored for each kept trace. It is **not** a keep rule, because D68 does not include it. The report counts flagged traces.
- Estimated cost: about $3. The stop line is $25. This is 1.5 times the estimate or $25, whichever is higher. At the stop line, the script halts and the team reports the cost, the new projection and the reason.
- Each paid run needs the owner's approval that names provider, model and estimated cost.

Reports after the run:
- Kept counts per label, per tactic and per CWE branch.
- The list of prompts with no trace.
- The fallback share.
- 5 NVD and 5 ATT&CK arm B traces, shown in chat.
- The 50-trace audit (**planned**): 50 random kept traces, seed 42, about half NVD and half ATT&CK. The checklist has six points: grounded in the prompt text, the answer follows from the reasoning, no hint of the gold label before it is derived, no copy of the instruction, readable and not repetitive, and within the length cap. The report gives a count per criterion with a 95% interval.
- The input-only EPI distribution of kept traces, with a proposed threshold that nobody applies yet.

## 9. Training design

SFT has run ([reports/M6.md](../reports/M6.md)). No GRPO training has run. The M1 smoke run used synthetic prompts and a toy reward.

Model A (M6):
- 4-bit NF4 with double quantisation, bf16 compute, LoRA r=16, alpha=32, dropout 0, all seven projection modules.
- Paged AdamW 8-bit, learning rate 2e-4 with 0.05 warmup and a cosine schedule, 2 epochs, sequence length 2,688 (D87), micro-batch 1, gradient accumulation 16. Two trace sets, each with seeds 42, 1337 and 80085.
- Traces must fit inside the 1,024-token training limit. The target is at most about 800 tokens.

GRPO arms (M7, M8, M9), as approved in [reports/M7_plan.md](../reports/M7_plan.md) (D91, planned):
- Settings: learning rate 1e-5, beta 0 (no KL term), G=6, 8 prompts per step, max prompt 1,536, max completion 1,024, 500 steps. The last step is the final model.
- `loss_type="dr_grpo"` and `scale_rewards="none"`. The M1 smoke run used both.
- B', C and the control R share the same initial model, prompt order, hyperparameters and seeds. Only the reward differs. B'' runs only if its advantages differ enough from those of C.
- Ten seeds if a run takes 5 hours or less, otherwise five. This is decided once, after a timing run.
- C1 is Qwen3-4B without SFT, for 1,000 steps. C2 is Model C without the brevity term.
- The team logs reward components, KL, mean |A_i|, gradient norm, completion length, entropy, 4-gram repetition and the share of groups with zero reward variance. It also dumps top and bottom completions and reads some for reward hacking.
- An exact-resume test must pass before the GRPO runs: 20 steps straight against 10 steps, resume, 10 steps.
- A slow C1 caused by truncation or format failures is a result to report. The team does not fix it by changing the setup.

## 10. Evaluation and later phases (planned)

- M10 evaluates every system once on the sealed pools and the benchmarks. It also measures latency for the accuracy-versus-latency plot.
- The M11 audit samples 100 failures across A, B', B'' and C and classifies them F1 to F5. The owner does the final judgement. This audit is for the Phase 1 paper only. None of it feeds Phase 2.
- Phase 2A (iterated self-training) and Phase 2B (bounded recipe search) start only on the owner's go. The owner approves every round. Diagnostics, strata and F1 to F5 statistics for Phase 2 come from Dev-Select only.
- Phase 2B needs a relative-step rule for the ontology weights. The 0.10 minimum step makes `w_tactic` (0.05) impossible to lower. The team proposes the rule at M15 before it implements anything.
- Sealed pools are evaluated once more at the end of Phase 2, on archived checkpoints.
- M10 also reports accuracy split by gold label type: parent-level (the label has children in the pinned graph) or leaf. The split is per family and per system (D72). It matters because the SFT traces cover broad labels less well.
- The primary test is C against B' on the holdout, then C against R only if C wins (D91). Model A, B1 and B2 are reported beside them.

## 11. Rules that bind every step

- Secrets: no code or log shows a key. Keys come from environment variables only. `.env*` is git-ignored.
- Money: each paid or hosted call needs the owner's approval first. The approval names provider, model and estimated cost.
- Network: package registries, Hugging Face, GitHub, mitre.org, nvd.nist.gov and cwe.mitre.org. OpenRouter and DeepInfra are allowed for M5 only. Anything else needs a question first.
- Test data: the benchmarks and the frozen pools are read-only. Nobody uses them to tune, filter or select a model.
- Pinning: dependencies, datasets, ATT&CK, CWE and NVD snapshots, and checkpoints are pinned. `data/PROVENANCE.md` records the pins.
- Long jobs run in `tmux` with a log file and a way to resume.
- Publishing happens only at M13, after the owner approves a licence review.
- Every decision goes in [DECISIONS.md](../DECISIONS.md).
- Ambiguity: write the question down, take the smallest reversible assumption, and flag it in the report.

## 12. Where this document does not meet ASD-STE100

`scripts/ste_check.py` measures sentence length. Run `.venv/bin/python scripts/ste_check.py docs/ARCHITECTURE.md`.
The numbers below are from that run, on the text of this commit.

| Measure | Counted | At or under the limit | Share | Over the limit |
|---|---|---|---|---|
| Descriptive sentences, limit 25 words | 406 | 404 | 99.5% | 2 |
| Procedure steps, limit 20 words | 9 | 8 | 88.9% | 1 |

Lines over the limit:
- Line 39, 30 words: the question sentence in section 2 ("Does a reward that gives partial credit ...").
- Line 400, 40 words: the audit checklist sentence in section 8 ("The checklist has six points: ...").
- Line 293, 22 words, a procedure step: keep rule 6 in section 7.3.

How the script counts:
- A numbered list item is a procedure step. Paragraphs and bullet items hold descriptive sentences.
- It skips code blocks (including the Mermaid diagrams), tables and headings. Table cells are therefore not measured.
- A text span in backticks counts as one word. A link counts as its link text.
- The 9 numbered items are 3 dedup stages in section 6 and 6 keep rules in section 7.3. The keep rules state conditions, not actions. The script counts them as steps because the rule names numbered lists.

What the script does not measure, and what this document does not meet:
- The script does not check the approved STE vocabulary, voice or tense, or one idea per sentence. Nobody measured these. The earlier claim of "about 80%" is withdrawn. It was an estimate and no measure supports it.
- Some words are not in the STE dictionary, for example "dedup", "resumable" and "back-off".
- Some sentences use passive voice, for example "is frozen" and "is kept".
- The glossary defines the project terms, not these words.

## 13. Glossary

| Term | Meaning in this project |
|---|---|
| Arm | One training setup. It differs from the others in one respect only |
| ATT&CK | MITRE's catalogue of attacker techniques. Technique IDs look like `T1059.001` |
| CWE | The catalogue of software weakness types. IDs look like `CWE-79` |
| NVD | The US database of vulnerability records (CVE records) |
| Pool | A fixed set of items for one purpose. M4 makes five pools |
| Sealed | A pool that nobody uses for tuning or selection. The team evaluates it once |
| Frozen | Stored with a SHA-256 hash and set read-only. Any change needs the owner's approval |
| Gate | A point where work stops until the owner says "go" |
| Item | One entry in a pool: an NVD description or an ATT&CK procedure example, with its label |
| Prompt | The text a model receives for one item |
| Teacher | A hosted model that writes reasoning traces for the SFT step |
| Trace | The text of one teacher answer: a think block and an answer block |
| Kept | A trace that passes all keep rules in section 7.3 |
| Fallback | A second teacher. It runs only on prompts with no kept trace from the first |
| Cascade | The order: first teacher on all prompts, fallback on the failed prompts only |
| Chatter | A think block that talks about the instructions instead of the task |
| SFT | Supervised fine-tuning. It makes Model A |
| Model A | The model after SFT. It is the common start of B', B'' and C |
| GRPO | A reinforcement-learning method that compares a group of answers for one prompt |
| Dr. GRPO | A GRPO form with no standard-deviation scaling and no length normalisation |
| G | The number of answers (rollouts) per prompt in one GRPO step |
| Rollout | One answer that the model generates during training |
| Ontology reward | The ID term that gives partial credit by distance in the taxonomy graph |
| Dev-Select, Dev-Accept | The two halves of the validation pool. Dev-Select picks. Dev-Accept confirms |
| EPI | Evidence Precision Index. It measures whether the entities in a reasoning chain also appear in the prompt |
| Temporal pool | A pool of newer items. It tests drift in CVEs and in the ATT&CK taxonomy |
| Crosswalk | A MITRE file that maps IDs and tactics between two ATT&CK versions |
| Drift | Change in the taxonomy or the language between training time and test time |
| ZDR | Zero data retention. The provider does not keep the data after it processes the request |
