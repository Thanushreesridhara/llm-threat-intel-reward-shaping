"""A tiny model, a word-level tokenizer and stand-ins for the vLLM engine and the evaluation, to run M7 on the CPU."""

import json
import random
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import toy_stix

from ctirl.rewards.graph import build_attack_graph

GRAPHS = {"attack": build_attack_graph(toy_stix.OBJECTS), "cwe": nx.DiGraph()}
for node, category in (("CWE-74", "a"), ("CWE-79", "b"), ("CWE-89", "c"), ("CWE-564", "d"), ("CWE-200", "c")):
    GRAPHS["cwe"].add_node(node, category=frozenset({category}))
GRAPHS["cwe"].add_edges_from([("CWE-74", "CWE-79"), ("CWE-74", "CWE-89"), ("CWE-89", "CWE-564")])
ANSWERS = {
    "attack": ("T1059.001", "T1059", "T1059.003", "T1053", "T1547", "T1562"),  # C pays 1, 0.5, 0.15, 0.05, 0, -0.5
    "cwe": ("CWE-89", "CWE-74", "CWE-564", "CWE-79", "CWE-200", "CWE-9"),  # C pays 1, 0.5, 0.4, 0.15, 0.05, -0.5
}
GOLD = {"attack": "T1059.001", "cwe": "CWE-89"}
LOGPROB = -0.25  # what the engine reports for every token
WORDS = ["<pad>", "<eos>", "<unk>", "<think>", "</think>", "<answer>", "</answer>", "attack", "cwe", "text", "because",
         "it", "says", "so", *(f"w{i}" for i in range(40)), *ANSWERS["attack"], *ANSWERS["cwe"]]


def tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    raw = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>",
                                   padding_side="left")


def model(trained: bool = True):
    """A new random model with a LoRA adapter; `trained` gives the adapter values that are not zero, like Model A."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    base = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=len(WORDS), hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=1, head_dim=8, max_position_embeddings=256, pad_token_id=0, eos_token_id=1))
    out = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"],
                                          task_type="CAUSAL_LM"))
    if trained:
        for name, p in out.named_parameters():
            if "lora_B" in name:
                torch.nn.init.normal_(p, std=0.1)
    return out


def items(n: int) -> list[dict]:
    family = ("attack", "cwe")
    return [{"id": f"p{i:03d}", "family": family[i % 2], "gold": GOLD[family[i % 2]],
             "prompt": f"{family[i % 2]} text w{i % 40} w{i // 40}"} for i in range(n)]


def answer(ident: str, words: str = "because it says so") -> str:
    return f"<think> {words} </think> <answer> {ident} </answer>"


def evaluate(adapter: Path, out: Path, task: str, samples: int, pool: list[dict] | None = None) -> None:
    """Stands in for scripts/run_eval.py and writes the same files. On Dev-Select Model A is always right, and every
    other model gives one of six answers. On other tasks all models are always right."""
    from open_pools import id_hash
    from run_eval import CAP, SAMPLING, adapter_info

    from ctirl.eval.answer_types import outcome

    pool, info, rows = pool or items(30), adapter_info(adapter), []
    for i in pool:
        for n in range(samples):
            rng = random.Random(f"{info['adapter_sha256']} {i['id']} {n}")
            known = 6 if task == "dev-select" and out.name != "model_a" else 1
            kind = outcome(answer(rng.choice(ANSWERS[i["family"]][:known])), i, GRAPHS)
            rows.append({"id": i["id"], "family": i["family"], "sample": n, "outcome_4096": kind, "outcome_1024": kind})
    out.mkdir(parents=True, exist_ok=True)
    cfg = {"system": "adapter", "samples": samples, "sampling": SAMPLING, "cap": CAP, "limit": None, "adapter": info,
           "pool_ids_sha256": {task: id_hash(i["id"] for i in pool)}}
    (out / "config.json").write_text(json.dumps(cfg))
    (out / f"{task}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


class Engine:
    """Stands in for vllm.LLM. The answer depends only on the prompt, the seed of the request and the synced weights."""

    made = []

    def __init__(self, **kwargs):
        self.kwargs, self.weights, self.calls, self.sampling = kwargs, {}, [], set()
        loader = SimpleNamespace(load_weights=self.load)
        runner = SimpleNamespace(model=loader)
        worker = SimpleNamespace(model_runner=runner)
        self.llm_engine = SimpleNamespace(model_executor=SimpleNamespace(driver_worker=worker),
                                          model_config=SimpleNamespace(max_model_len=256))
        Engine.made.append(self)

    def load(self, weights):
        for name, tensor in weights:
            self.weights[name] = float(tensor.detach().double().sum())

    def reset_prefix_cache(self):
        pass

    def generate(self, prompts, sampling_params=None, use_tqdm=True, **_):
        params = sampling_params if isinstance(sampling_params, list) else [sampling_params] * len(prompts)
        self.calls.append([p.seed for p in params])
        self.sampling |= {(p.temperature, p.top_p, p.top_k, p.min_p) for p in params}
        state = sum(self.weights.values())
        return [self.one(p["prompt_token_ids"], s, state) for p, s in zip(prompts, params, strict=True)]

    @staticmethod
    def one(prompt: list[int], params, state: float):
        family = WORDS[prompt[0]]
        rng = random.Random(f"{prompt} {params.seed} {state!r}")
        thought = " ".join(f"w{rng.randrange(40)}" for _ in range(rng.randrange(1, 9)))
        text = answer(rng.choice(ANSWERS[family]), thought)
        if rng.random() < 0.1:
            text = text.replace(" </answer>", "")  # a broken format
        tokens = [WORDS.index(w) for w in text.split()] + [1]
        every = SimpleNamespace(token_ids=[[*range(len(WORDS))]] * len(tokens))
        done = SimpleNamespace(index=0, token_ids=tokens, text=text, finish_reason="stop", sampling_mask=every,
                               logprobs=[{t: SimpleNamespace(logprob=LOGPROB, rank=1)} for t in tokens],
                               cumulative_logprob=LOGPROB * len(tokens))
        return SimpleNamespace(prompt_token_ids=prompt, outputs=[done])


