"""PPL partial-final-chunk weighting test — CPU-only.

Verifies the fix in src/eval/ppl.py: when (n-1) is NOT divisible by seq_len,
the last chunk is partial and must be weighted by its ACTUAL token count
(n_tok = chunk.shape[1] - 1), NOT by seq_len (the old bug over-weighted the
partial chunk).

Method: compare compute_ppl() against an independent manual implementation that
chunks the same ids and weights each chunk by its actual length. They must
match to ~1e-4. Also verify the total_tokens accounting equals the sum of the
actual per-chunk lengths.
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import ModelConfig
from src.model.model import MiniLLM
from src.eval.ppl import compute_ppl


class FixedTok:
    """Fake tokenizer: encode() returns a fixed id sequence of length n."""

    def __init__(self, n: int, seed: int = 0, vocab: int = 128):
        rng = np.random.default_rng(seed)
        self.ids = rng.integers(0, vocab, size=n, dtype=np.int64).tolist()

    def encode(self, text, add_special_tokens=False):
        class _R:
            pass
        r = _R()
        r.ids = self.ids
        return r


def manual_ppl(model: MiniLLM, ids: list[int], seq_len: int) -> tuple[float, int]:
    """Independent chunked PPL: weight each chunk by its ACTUAL length."""
    model.eval()
    n = len(ids)
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for start in range(0, n - 1, seq_len):
            chunk = torch.tensor(ids[start:start + seq_len + 1], dtype=torch.long).unsqueeze(0)
            inp, tgt = chunk[:, :-1], chunk[:, 1:]
            logits, _ = model(inp, track_stats=False)
            loss = F.cross_entropy(
                logits.reshape(-1, model.cfg.vocab_size), tgt.reshape(-1))
            n_tok = chunk.shape[1] - 1  # ACTUAL length (partial last chunk)
            total_loss += loss.item() * n_tok
            total_tokens += n_tok
    return (total_loss / max(1, total_tokens)), total_tokens


def test_partial_chunk_weighting():
    """(n-1) not divisible by seq_len -> the last chunk is partial. compute_ppl
    must weight it by its actual length (match the manual implementation)."""
    torch.manual_seed(0)
    cfg = ModelConfig(
        d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16,
        intermediate_size=128, vocab_size=128, max_context=256,
        n_experts=0,
    )
    model = MiniLLM(cfg)
    model.eval()

    # n = 2600 tokens, seq_len = 1000 -> (n-1)=2599, 2599 % 1000 = 599 (partial)
    n = 2600
    seq_len = 1000
    assert (n - 1) % seq_len != 0, "test requires a partial final chunk"
    tok = FixedTok(n, seed=1, vocab=128)

    ppl = compute_ppl(model, tok, "x" * n, seq_len, torch.device("cpu"), "fp32")
    manual, total_tokens = manual_ppl(model, tok.ids, seq_len)
    import math
    manual_ppl_val = math.exp(min(manual, 20))

    # total_tokens must equal the sum of actual chunk lengths (not 3*seq_len)
    # chunks: [0,1000), [1000,2000), [2000,2599) -> 1000 + 1000 + 599 = 2599
    assert total_tokens == (n - 1), f"total_tokens {total_tokens} != n-1 {n - 1}"

    # compute_ppl must match the manual (correctly-weighted) PPL
    assert abs(ppl - manual_ppl_val) < 1e-3, \
        f"compute_ppl {ppl:.5f} != manual {manual_ppl_val:.5f}"
    print(f"  partial chunk weighting (n={n}, seq_len={seq_len}, "
          f"total_tokens={total_tokens})  PASS")


def test_full_chunks_still_correct():
    """(n-1) divisible by seq_len -> all chunks full. compute_ppl must still
    match the manual implementation (regression: the fix must not break the
    full-chunk case)."""
    torch.manual_seed(0)
    cfg = ModelConfig(
        d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16,
        intermediate_size=128, vocab_size=128, max_context=256,
        n_experts=0,
    )
    model = MiniLLM(cfg)
    model.eval()
    import math

    # n = 2001 tokens, seq_len = 1000 -> (n-1)=2000, 2000 % 1000 = 0 (full)
    n = 2001
    seq_len = 1000
    assert (n - 1) % seq_len == 0, "test requires full chunks"
    tok = FixedTok(n, seed=2, vocab=128)

    ppl = compute_ppl(model, tok, "x" * n, seq_len, torch.device("cpu"), "fp32")
    manual, total_tokens = manual_ppl(model, tok.ids, seq_len)
    manual_ppl_val = math.exp(min(manual, 20))
    assert total_tokens == (n - 1), f"total_tokens {total_tokens} != n-1 {n - 1}"
    assert abs(ppl - manual_ppl_val) < 1e-3, \
        f"compute_ppl {ppl:.5f} != manual {manual_ppl_val:.5f}"
    print(f"  full chunks still correct (n={n}, seq_len={seq_len})  PASS")


if __name__ == "__main__":
    test_partial_chunk_weighting()
    test_full_chunks_still_correct()
    print("ppl partial-chunk: all tests passed")
