"""PPL degradation measurement: original (fp32) vs INT8-quantized (dequant to fp32).

Same precision (fp32) for both -> isolates the quantization error (no precision
confound). Sample: N tokens from data/tokenized/test.bin (the independent test set).

Usage:
  python3 src/eval/quant_ppl.py --ckpt checkpoints/dense_129m_best.pt \
      --quant checkpoints/dense_129m_best_int8.pt --config config/dense_129m.yaml \
      --tokens 8192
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
from src.quant import load_quantized, dequantize_state_dict  # noqa: E402


def ppl_from_ids(model: MiniLLM, ids: np.ndarray, seq_len: int = 1024) -> float:
    """Chunked PPL (non-overlapping, context=seq_len, stride=seq_len) — same as ppl.py."""
    model.eval()
    n = len(ids)
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for start in range(0, n - 1, seq_len):
            chunk = torch.tensor(ids[start : start + seq_len + 1], dtype=torch.long).unsqueeze(0)
            inp, tgt = chunk[:, :-1], chunk[:, 1:]
            logits, _ = model(inp, track_stats=False)
            loss = F.cross_entropy(logits.reshape(-1, model.cfg.vocab_size), tgt.reshape(-1))
            n_tok = chunk.shape[1] - 1  # seq len (not batch size)
            total_loss += loss.item() * n_tok  # correct partial-chunk weighting
            total_tokens += n_tok
    return math.exp(min(total_loss / max(1, total_tokens), 20.0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--quant", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--tokens", type=int, default=8192)
    args = ap.parse_args()

    mcfg, _ = load_config(args.config)
    data = np.fromfile("data/tokenized/test.bin", dtype=np.uint32).astype(np.int64)
    sample = data[: args.tokens]
    print(f"sample: {len(sample)} tokens from test.bin (independent test set)")

    # Original (fp32)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model_orig = MiniLLM(mcfg)
    model_orig.load_state_dict(ck["model"])
    ppl_orig = ppl_from_ids(model_orig, sample)
    print(f"PPL original (fp32)      : {ppl_orig:.4f}")
    del model_orig
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # Quantized (dequant to fp32)
    q, s, p, meta = load_quantized(args.quant)
    sd = dequantize_state_dict(q, s, p)
    model_q = MiniLLM(mcfg)
    model_q.load_state_dict(sd)
    ppl_q = ppl_from_ids(model_q, sample)
    print(f"PPL quantized (int8->fp32): {ppl_q:.4f}")
    delta = ppl_q - ppl_orig
    print(f"PPL degradation          : {delta:+.4f} ({delta / ppl_orig * 100:+.3f}%)")
    print(f"method: {meta['method']}")


if __name__ == "__main__":
    main()
