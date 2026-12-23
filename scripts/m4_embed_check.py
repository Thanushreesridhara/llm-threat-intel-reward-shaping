"""M4 dedup stage 2b: sentence-embedding near-duplicate check of pool candidates against the test items.

Runs in the separate `.venv-embed` environment (sentence-transformers and torch only), on the GPU when it is free.
Model: sentence-transformers/all-MiniLM-L6-v2 at a pinned commit. Counts pool candidates whose most similar test
item has cosine similarity >= 0.85, 0.90 and 0.95, and writes the ids at the proposed threshold (0.85) to
outputs/m4_draft/stage2b_flags.json, which `m4_pools.py` reads. Nothing is removed from a frozen pool.
"""

import json
import random
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
MODEL, REVISION = "sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
THRESHOLDS, PROPOSED = (0.85, 0.90, 0.95), 0.85


def main():
    rows = [json.loads(line) for line in open(ROOT / "outputs/m4_draft/embed_inputs.jsonl")]
    model = SentenceTransformer(MODEL, revision=REVISION, device="cuda" if torch.cuda.is_available() else "cpu")
    emb = model.encode(
        [r["text"] for r in rows],
        batch_size=256,
        normalize_embeddings=True,
        convert_to_tensor=True,
        show_progress_bar=False,
    )
    is_test = torch.tensor([r["kind"] == "test" for r in rows], device=emb.device)
    tests, pool = emb[is_test], emb[~is_test]
    pool_rows = [r for r in rows if r["kind"] != "test"]
    top = [(pool[i : i + 4096] @ tests.T).max(dim=1) for i in range(0, len(pool), 4096)]
    best = torch.cat([t.values for t in top]).cpu()
    nearest = torch.cat([t.indices for t in top]).cpu()
    print(f"model {MODEL}@{REVISION}; device {emb.device}; test items {len(tests)}; pool candidates {len(pool)}")
    for kind in ("nvd", "attack"):
        sims = [best[i].item() for i, r in enumerate(pool_rows) if r["kind"] == kind]
        print(kind, len(sims), {f">={t}": sum(s >= t for s in sims) for t in THRESHOLDS})
    flags = {
        kind: [r["id"] for i, r in enumerate(pool_rows) if r["kind"] == kind and best[i].item() >= PROPOSED]
        for kind in ("nvd", "attack")
    }
    (ROOT / "outputs/m4_draft/stage2b_flags.json").write_text(json.dumps(flags))
    # embeddings of the pool candidates, for the between-pool check in m4_pools.py (float16, rows in the order below)
    np.save(ROOT / "outputs/m4_draft/pool_embeddings.npy", pool.cpu().to(torch.float16).numpy())
    (ROOT / "outputs/m4_draft/pool_embedding_ids.json").write_text(json.dumps([r["id"] for r in pool_rows]))
    # about 30 pairs near the proposed threshold, for a hand check before it is fixed (similarity 0.88 to 0.92)
    test_rows = [r for r in rows if r["kind"] == "test"]
    near = [i for i in range(len(pool_rows)) if 0.88 <= best[i].item() <= 0.92]
    picked = random.Random(42).sample(near, min(30, len(near)))
    pairs = [
        {
            "similarity": round(best[i].item(), 3),
            "kind": pool_rows[i]["kind"],
            "pool_id": pool_rows[i]["id"],
            "pool_text": pool_rows[i]["text"],
            "test_source": test_rows[nearest[i].item()]["source"],
            "test_text": test_rows[nearest[i].item()]["text"],
        }
        for i in sorted(picked, key=lambda i: best[i].item())
    ]
    (ROOT / "outputs/m4_draft/near_090_pairs.json").write_text(json.dumps(pairs, indent=1))
    print(f"pairs within 0.88 to 0.92: {len(near)}; {len(pairs)} written for the hand check")
    print(f"flagged at {PROPOSED}: nvd {len(flags['nvd'])}, attack {len(flags['attack'])}")


if __name__ == "__main__":
    main()
