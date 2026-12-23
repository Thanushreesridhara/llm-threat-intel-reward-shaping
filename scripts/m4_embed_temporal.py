"""M4: stage 2b for the temporal ATT&CK candidates (runs in `.venv-embed`, same model and pin as m4_embed_check.py).

Embeds the benchmark prompts and the temporal candidates, flags candidates with cosine >= 0.85 to a benchmark prompt,
and writes the candidate embeddings so `m4_pools.py` can check them against the pools. Nothing is frozen here.
"""

import json
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/m4_draft"
MODEL, REVISION = "sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def main():
    tests = [json.loads(line) for line in open(OUT / "embed_inputs.jsonl")]
    tests = [r for r in tests if r["kind"] == "test"]
    cands = [json.loads(line) for line in open(OUT / "temporal_candidates.jsonl")]
    model = SentenceTransformer(MODEL, revision=REVISION, device="cuda" if torch.cuda.is_available() else "cpu")
    enc = lambda rows: model.encode(  # noqa: E731
        [r["text"] for r in rows], batch_size=256, normalize_embeddings=True, convert_to_tensor=True,
        show_progress_bar=False)
    t, c = enc(tests), enc(cands)
    best = (c @ t.T).max(dim=1).values.cpu()
    print(f"test items {len(tests)}; temporal candidates {len(cands)}")
    print({f">={x}": int((best >= x).sum()) for x in (0.85, 0.90, 0.95)})
    flagged = [r["id"] for r, b in zip(cands, best, strict=True) if b >= 0.85]
    (OUT / "temporal_flags.json").write_text(json.dumps(flagged))
    np.save(OUT / "temporal_embeddings.npy", c.cpu().to(torch.float16).numpy())
    (OUT / "temporal_embedding_ids.json").write_text(json.dumps([r["id"] for r in cands]))


if __name__ == "__main__":
    main()
