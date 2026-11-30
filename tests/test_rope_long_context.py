"""Long-context tests — CPU-only, small model, long sequence lengths.

Covers (per the plan):
  1. Forward/backward at 4096 and 8192 (loss finite, gradients flow, no NaN).
  2. Causal masking at long length (output at position i does NOT depend on
     tokens after i).
  3. KV cache: cached generation == full-recompute generation (same greedy).
  4. Extension OFF (factor=1.0) reproduces the ORIGINAL behavior (logits match
     the un-extended model exactly).
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import ModelConfig
from src.model.model import MiniLLM
from src.generate import InferenceEngine
from src.eval.niah import apply_rope_extension


def make_model(seed: int = 0) -> MiniLLM:
    torch.manual_seed(seed)
    cfg = ModelConfig(
        d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16,
        intermediate_size=128, vocab_size=128, max_context=8192,
        rope_theta=10000.0, rope_ext_factor=1.0, rope_interpolation=False,
        tie_weights=True, n_experts=0,
    )
    return MiniLLM(cfg)


def test_forward_backward_long():
    """Forward + backward at 4096 and 8192: loss finite, gradients flow, no NaN."""
    model = make_model()
    model.train()
    for L in (4096, 8192):
        torch.manual_seed(1)
        x = torch.randint(0, 128, (1, L))
        logits, _ = model(x, track_stats=False)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, 128), x.roll(-1, dims=1).reshape(-1))
        loss.backward()
        assert torch.isfinite(loss), f"loss not finite at L={L}: {loss}"
        # gradients flow to the embedding and a projection
        g_emb = model.embed.weight.grad
        assert g_emb is not None and torch.isfinite(g_emb).all(), \
            f"embedding grad missing/NaN at L={L}"
        g_q = model.blocks[0].attn.q_proj.weight.grad
        assert g_q is not None and torch.isfinite(g_q).all(), \
            f"q_proj grad missing/NaN at L={L}"
        # no NaN in the logits
        assert torch.isfinite(logits).all(), f"NaN logits at L={L}"
        model.zero_grad()
    print("  forward/backward at 4096 & 8192 (finite loss, grads flow)  PASS")


def test_causal_mask_long():
    """At a long length, the logit at position i must NOT depend on tokens after i.
    Two inputs that differ only at a FUTURE position (j > i) must give identical
    logits at position i."""
    model = make_model()
    model.eval()
    L = 4096
    i, j = 100, 3000  # i well before j
    torch.manual_seed(2)
    x1 = torch.randint(0, 128, (1, L))
    x2 = x1.clone()
    x2[0, j] = (x2[0, j] + 1) % 128  # change a future token
    # ensure they actually differ at j
    assert x1[0, j].item() != x2[0, j].item()
    with torch.no_grad():
        l1, _ = model(x1, track_stats=False)
        l2, _ = model(x2, track_stats=False)
    # logit at position i must be identical (causal: no future dependence)
    diff = (l1[0, i] - l2[0, i]).abs().max().item()
    assert diff < 1e-4, f"causal mask violated: logit at pos {i} changed by {diff}"
    # but the logit at position j (>= the changed token) SHOULD differ
    diff_j = (l1[0, j] - l2[0, j]).abs().max().item()
    assert diff_j > 1e-4, f"logit at pos {j} should differ (it saw the change)"
    print("  causal mask at long length (no future dependence)  PASS")


def test_kv_cache_matches_full():
    """Greedy generation with KV cache must equal full-recompute generation
    (same prompt, same greedy decoding)."""
    model = make_model()
    model.eval()
    torch.manual_seed(3)
    prompt = torch.randint(0, 128, (1, 256))
    engine = InferenceEngine(model, torch.device("cpu"))
    out_cache = engine.generate(prompt, 8, temperature=None, use_cache=True)
    out_full = engine.generate(prompt, 8, temperature=None, use_cache=False)
    # the generated tokens (after the prompt) must be identical
    gen_c = out_cache[0, 256:]
    gen_f = out_full[0, 256:]
    assert gen_c.shape == gen_f.shape, f"shape mismatch {gen_c.shape} vs {gen_f.shape}"
    assert torch.equal(gen_c, gen_f), \
        f"KV-cache generation differs from full recompute:\n{gen_c}\n{gen_f}"
    print("  KV cache == full recompute (greedy, 8 tokens)  PASS")


def test_ext_off_equals_original():
    """apply_rope_extension(model, 1.0, False) must reproduce the ORIGINAL model
    exactly (factor=1.0, no interpolation -> inv_freq from base theta, no
    position scaling). Logits at a long position must be bitwise-identical."""
    model = make_model()
    model.eval()
    torch.manual_seed(4)
    x = torch.randint(0, 128, (1, 4096))
    with torch.no_grad():
        l_orig, _ = model(x, track_stats=False)
    # apply a no-op extension (factor 1.0, base scaling)
    apply_rope_extension(model, 1.0, use_interpolation=False)
    with torch.no_grad():
        l_ext, _ = model(x, track_stats=False)
    max_diff = (l_orig - l_ext).abs().max().item()
    assert torch.equal(l_orig, l_ext), \
        f"factor=1.0 extension changed logits (max diff {max_diff})"
    print("  extension OFF (factor=1.0) == original (bitwise)  PASS")


if __name__ == "__main__":
    test_forward_backward_long()
    test_causal_mask_long()
    test_kv_cache_matches_full()
    test_ext_off_equals_original()
    print("rope long-context: all tests passed")
