# M5 proposal: teacher traces (GATE; nothing is called until approved)

Date: 2026-12-23. Status: **proposal only. No paid or hosted call has been made, no key is configured, and no provider page has been read.** This follows the plan (an open-weight teacher, no proprietary API, D-numbers below) and the brief (M5 gate: provider, model, cost estimate, the provider's terms on training with outputs; wait for approval).

## 1. What would be sent, and what would not
- **Only SFT-pool prompts** (2,000 items: 1,000 NVD descriptions, 1,000 ATT&CK procedure texts), public text from NVD and ATT&CK plus my fixed instruction block. Never sent: the holdout, the temporal split, the validation pool, any benchmark item, the GRPO pool, gold labels (the teacher works blind), or anything about this project, its name, or its owner.
- The key is read from an environment variable by the client; I never read or print it. I need you to tell me the variable name and to set it yourself.

## 2. Provider and model (the choice is yours)
| | Proposal | Why | Not verified yet |
|---|---|---|---|
| Model | **Qwen3-32B** (Apache-2.0 weights), non-thinking mode, with the `<think>...</think><answer>...</answer>` format asked for in the instruction block | The plan names it; Apache-2.0 permits training on outputs; its built-in thinking mode would run to thousands of tokens, against the 800-token target (brief addendum, M1) | that the chosen provider serves exactly this model and revision |
| Provider | **Together AI** (serverless, pay per token), as first choice | Hosts Qwen3-32B and DeepSeek-R1 open weights per its public catalogue as I remember it | its current model list, price, and rate limits; I cannot read its pages (outside the allowlist) without your permission |
| Alternatives | Hugging Face Inference Providers (Hugging Face is on the allowlist; the underlying provider's terms still apply); OpenRouter; DeepSeek-R1 open weights instead of Qwen3 | | same |
| Fallback (free, no paid call) | Local Qwen3-14B, 4-bit (about 10 GB), on this GPU: about 8,000 generations of about 600 tokens, roughly 3 to 6 GPU hours at D45 (GPU time is not a constraint) | Quality below a 32B teacher; the trace style is then a 14B style | measured speed of 14B on this card |
| Not allowed | Claude, GPT or any proprietary API as teacher | The plan bans it because their terms restrict training downstream models on outputs | |

**Provider terms on training with outputs.** I have not read them. Before any call I need to read the provider's current terms and the model licence and quote the relevant clause in the final report. **Request:** may I read, read-only and without an account, the provider's public pricing page and terms of service (names to be given: the pages for the provider you choose)? Anything else stays blocked.

## 3. Cost estimate (formula first; prices are my assumption, not read from a page)
Design: k = 4 samples per SFT prompt (temperature 0.7, top_p 0.8), blind, cap of 1,024 generated tokens each, keep at most 2 distinct passing traces per prompt, target about 2,500 clean traces from 2,000 prompts.
- Generations: 2,000 × 4 = **8,000**.
- Tokens (to be measured in the test batch): about 700 input (instruction block plus prompt) and about 600 output per generation, so **about 5.6 M input and 4.8 M output tokens**.

| Assumed price per million tokens (input / output) | Total |
|---|---|
| low: $0.10 / $0.30 | about **$2.0** |
| central: $0.30 / $0.60 | about **$4.6** |
| high (three times central): $0.90 / $1.80 | about **$13.7** |

- **Spending cap I propose: $25 in total** for M5 (about five times the central estimate), enforced by the client: it adds up the token usage the provider reports and stops at 80% ($20) to ask you. This follows D45's rule of asking when a projection passes about twice the estimate.
- **Per-generation cap:** 1,024 new tokens; traces whose think plus answer exceed about 800 tokens (counted with the Qwen3 tokenizer) are dropped, and I report the survival rate under that cap (brief addendum).
- **Expected yield, three cases:** per-generation pass rate 15% gives about 1,200 clean traces (below target; I would stop and ask before sourcing more or spending more), 30% gives about 2,400, 50% gives the cap of 2 per prompt, about 3,000 to 3,500 before the 2,500 target is applied. The pass rate for a 32B model on these tasks is unknown; the test batch gives a first reading.

## 4. Twenty-prompt test batch (the first and only call before your next approval)
- 20 SFT-pool prompts, seed 42, 10 NVD and 10 ATT&CK, one sample each (about 14,000 input and 12,000 output tokens, **about $0.01** at the central price).
- Checks, reported with the raw counts: (a) the format parses (exact `<think>` then `<answer>` structure); (b) every ID in the answer exists in the pinned ATT&CK v17.1 graph or CWE 4.17 graph; (c) the answer equals gold (so I get a first pass rate); (d) think plus answer length under about 800 tokens, and the length distribution; (e) real token usage against my 700 / 600 assumption, to re-do the estimate; (f) no gold or "correct answer" wording leaks into the trace; (g) the provider's response headers or logs show nothing unexpected (for example a model substituted for the one requested).
- I stop after the batch and show you the numbers and the re-computed estimate. The full run (8,000 generations) needs your second go.

## 5. Fifty-trace audit plan (after the full run, before anything is used for SFT)
- Draw **50 kept traces at random** (seed 42), balanced as the SFT pool is (about 25 NVD, about 25 ATT&CK).
- I read each one against a fixed checklist and give you a table plus the traces: (1) reasoning is about the prompt's content and mentions no entity absent from the prompt; (2) the answer follows from the reasoning (no jump); (3) the reasoning does not name or hint at the gold label before deriving it; (4) no copy of the instruction block; (5) readable, no repetition or loop; (6) length within the cap. Each trace is marked pass or fail with the reason; I report the count per criterion and the 95% interval for the failure rate.
- Also reported: pass rates by tactic and CWE branch; the input-only EPI distribution of the kept traces with the frozen entity list and the zero-entity share beside it. **I propose an EPI threshold from that distribution but do not apply it** without your OK (brief).
- The audit cannot show that all 2,500 are good; it can show that about 50 are, within an interval of roughly ±12 points for a 10% failure rate. If more than a few traces fail the checklist, I stop and ask.

## 6. What I need from you
1. Provider and model (or the free local fallback), and whether I may read that provider's public price and terms pages.
2. The spending cap ($25 proposed) and the number of samples per prompt (4 proposed).
3. The name of the environment variable that holds the key (you set it; I do not read it).
4. Your go for the 20-prompt test batch only. Nothing is sent before that.
