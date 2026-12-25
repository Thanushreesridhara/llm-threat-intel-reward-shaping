# llm-threat-intel-reward-shaping

Research code for one question: does rewarding a small language model by **distance in a security taxonomy** (MITRE ATT&CK, MITRE CWE) train it better than exact-match or shallow partial-credit rewards?

The setting is GRPO reinforcement learning with verifiable rewards on `Qwen/Qwen3-4B`, on a single 16 GB consumer GPU. The compared arms differ only in the reward.

**Status:** early. The first supervised models are trained (M6). No reinforcement learning has run, and there are no final results yet. Progress is written up per milestone in `reports/`, and choices are logged in `DECISIONS.md`.

## Layout

| Path | Content |
|---|---|
| `src/ctirl/` | rewards, data, training, evaluation code |
| `scripts/` | environment check, smoke test, probes |
| `tests/` | unit tests |
| `docs/` | [study design](docs/design.md) and answer schema, CWE reward |
| `reports/` | one report per milestone |

## Setup

Linux (developed under WSL2) with an NVIDIA GPU, Python 3.12 and [uv](https://docs.astral.sh/uv/):

```
uv sync --locked
```

## Evaluation subsets
Two CyberSOCEval tasks are run on **subsets**, so their scores are not comparable with published full-set numbers:

| Task | Evaluated | Why | Selection |
|---|---|---|---|
| Malware analysis | 200 of 609 (subset) | very long inputs | proportional over question topic, seed 42 |
| Threat intelligence reasoning | 281 of 588 (subset) | only these report PDFs ship with the data | all CrowdStrike reports; no IC3, CISA or NSA |

The question IDs and their hashes are in `data/manifests/cybersoceval_subsets.json`.

## Not in this repository

No datasets, test splits, validation items, prompts, teacher traces or trained weights. Only code, pins, hashes and aggregate statistics.

## Development

Developed with the assistance of [Claude Code](https://claude.com/claude-code). Commits it helped write carry a `Co-Authored-By: Claude` trailer.

## License

The code is under the [MIT License](LICENSE). It covers code only: no license is claimed here for data, teacher traces or model adapters, which will be decided before any release of them.
