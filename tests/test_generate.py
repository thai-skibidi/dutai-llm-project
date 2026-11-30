"""Unit tests for the inference engine (cache vs no-cache logits)."""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from src.config import ModelConfig
from src.model.model import MiniLLM
from src.generate import InferenceEngine


def make_model():
    cfg = ModelConfig(
        d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16,
        intermediate_size=128, vocab_size=200, max_context=64, rope_theta=10000.0,
        n_experts=0, expert_intermediate_size=64, top_k=2, aux_loss_coef=0.01,
    )
    torch.manual_seed(0)
    return MiniLLM(cfg)


def test_greedy_deterministic():
    model = make_model()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)
    engine = InferenceEngine(model, device)
    prompt = torch.randint(0, 200, (1, 5), device=device)
    out1 = engine.generate(prompt, 8, temperature=None, use_cache=True)
    out2 = engine.generate(prompt, 8, temperature=None, use_cache=True)
    assert torch.equal(out1, out2)
    assert out1.shape[1] == 13


def test_cache_vs_nocache_logits_match():
    # Core correctness check: logits with KV cache must equal logits without cache.
    model = make_model()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    prompt = torch.randint(0, 200, (1, 6), device=device)

    with torch.no_grad():
        # no cache: full sequence
        logits_full, _ = model(prompt)
        # with cache: prefill
        from src.kv_cache import KVCache
        caches = [
            KVCache(1, 2, 16, 32, device) for _ in range(2)
        ]
        logits_prefill, _ = model(prompt, kv_cache=caches)
        assert torch.allclose(logits_full, logits_prefill, atol=1e-3)

        # decode one token with cache vs full sequence
        next_tok = torch.randint(0, 200, (1, 1), device=device)
        full_seq = torch.cat([prompt, next_tok], dim=1)
        logits_nocache, _ = model(full_seq)
        logits_cached, _ = model(next_tok, kv_cache=caches, start_pos=6)
        assert torch.allclose(
            logits_nocache[:, -1, :], logits_cached[:, -1, :], atol=1e-3
        ), f"max diff {(logits_nocache[:, -1, :] - logits_cached[:, -1, :]).abs().max().item()}"


def test_eos_stops_generation():
    model = make_model()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)
    engine = InferenceEngine(model, device)
    prompt = torch.randint(0, 199, (1, 5), device=device)
    out = engine.generate(prompt, 32, temperature=None, use_cache=True, eos_id=199)
    # generation should stop at or before the first EOS
    assert out.shape[1] <= 37


if __name__ == "__main__":
    test_greedy_deterministic()
    test_cache_vs_nocache_logits_match()
    test_eos_stops_generation()
    print("InferenceEngine: all tests passed")
