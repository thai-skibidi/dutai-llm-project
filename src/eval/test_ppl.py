"""Independent test-set PPL for Dense and MoE (CPU, no GPU).

Uses the SAME chunked PPL method as src/eval/ppl.py (non-overlapping chunks,
context=1024, stride=1024, shifted targets, no special tokens) on the
INDEPENDENT test set (data/tokenized/test.bin — disjoint from train + val,
verified in PPL_LEAKAGE_AUDIT.md).

This is the 'independent test PPL' for the final report (distinct from the
validation PPL used for early stopping, and from the out-of-domain WikiText-2).
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.config import load_config  # noqa: E402
from src.model.model import MiniLLM  # noqa: E402


def ppl_from_ids(model: MiniLLM, ids: np.ndarray, seq_len: int = 1024,
                 max_chunks: int | None = None) -> float:
    """Chunked PPL (non-overlapping, context=seq_len, stride=seq_len)."""
    model.eval()
    n = len(ids)
    total_loss = 0.0
    total_tokens = 0
    n_chunks = 0
    with torch.no_grad():
        for start in range(0, n - 1, seq_len):
            chunk = torch.tensor(ids[start:start + seq_len + 1],
                                dtype=torch.long).unsqueeze(0)
            inp, tgt = chunk[:, :-1], chunk[:, 1:]
            logits, _ = model(inp, track_stats=False)
            loss = F.cross_entropy(
                logits.reshape(-1, model.cfg.vocab_size), tgt.reshape(-1))
            n_tok = chunk.shape[1] - 1
            total_loss += loss.item() * n_tok
            total_tokens += n_tok
            n_chunks += 1
            if max_chunks is not None and n_chunks >= max_chunks:
                break
    return math.exp(min(total_loss / max(1, total_tokens), 20.0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=16384,
                    help="number of test tokens to evaluate")
    args = ap.parse_args()

    test_ids = np.fromfile("data/tokenized/test.bin", dtype=np.uint32)
    print(f"test set: {len(test_ids):,} tokens; evaluating first "
          f"{args.tokens:,}", flush=True)

    results = {}
    for name, ckpt, cfg in [
        ("Dense 129M", "checkpoints/dense_129m_best.pt",
         "config/dense_129m.yaml"),
        ("MoE-4", "checkpoints/moe4_best.pt", "config/moe4.yaml"),
    ]:
        mcfg, _ = load_config(cfg)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        model = MiniLLM(mcfg)
        model.load_state_dict(ck["model"])
        model.eval()
        sample = test_ids[:args.tokens]
        ppl = ppl_from_ids(model, sample)
        results[name] = ppl
        print(f"{name}: independent test PPL = {ppl:.4f} "
              f"(val PPL used for ES was the earlier number)", flush=True)
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    print("\n=== INDEPENDENT TEST PPL (CPU) ===", flush=True)
    for k, v in results.items():
        print(f"  {k}: {v:.4f}", flush=True)


if __name__ == "__main__":
    main()
