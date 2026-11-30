"""RoPE factor-2.0 on a REAL model — CPU-only.

The existing test_rope_long_context.py tests a model built with ext_factor=1.0
and then applies apply_rope_extension(). This file verifies the OTHER path: a
model BUILT with rope_ext_factor=2.0 in the config (the path the long-context
fine-tune uses), confirming:
  1. The model (config rope_ext_factor=2.0) forward/backward at context 4096.
  2. inv_freq is EXACTLY the Base-Frequency Scaling value (1/(theta*2)^(i/half)).
  3. KV cache == full recompute when using the SAME RoPE extension (factor 2.0).
  4. Factor 1.0 (a separate model) keeps the ORIGINAL behavior (logits match a
     freshly-built factor-1.0 model; and apply_rope_extension(1.0) is a no-op).
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import ModelConfig
from src.model.model import MiniLLM
from src.generate import InferenceEngine
from src.eval.niah import apply_rope_extension


def make_model(ext_factor: float, seed: int = 0) -> MiniLLM:
    torch.manual_seed(seed)
    cfg = ModelConfig(
        d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16,
        intermediate_size=128, vocab_size=128, max_context=8192,
        rope_theta=10000.0, rope_ext_factor=ext_factor,
        rope_interpolation=False, tie_weights=True, n_experts=0,
    )
    return MiniLLM(cfg)


def test_model_factor2_inv_freq_is_base_scaling():
    """A model BUILT with rope_ext_factor=2.0 must have inv_freq EXACTLY equal
    to 1/(theta*2)^(i/half) (Base-Frequency Scaling), and NOT the base-theta
    inv_freq. This confirms ModelConfig.rope_ext_factor is actually passed into
    the RoPE module (not ignored)."""
    model = make_model(2.0)
    rope = model.blocks[0].attn.rope
    theta = 10000.0
    half = rope.head_dim // 2  # 8 for head_dim=16
    i = torch.arange(0, half, dtype=torch.float32) / half
    inv_expected = 1.0 / ((theta * 2.0) ** i)   # base scaling factor 2.0
    inv_base = 1.0 / (theta ** i)              # original (no extension)
    assert torch.allclose(rope.inv_freq, inv_expected, atol=1e-6), \
        f"inv_freq not base-scaling: {rope.inv_freq[:4]} vs {inv_expected[:4]}"
    assert not torch.allclose(rope.inv_freq, inv_base, atol=1e-6), \
        "inv_freq equals base theta (extension not applied)"
    # all blocks must have the same extended inv_freq
    for blk in model.blocks:
        assert torch.allclose(blk.attn.rope.inv_freq, inv_expected, atol=1e-6)
    print("  model(factor=2.0) inv_freq == base scaling (1/(theta*2)^(i/half))  PASS")


def test_model_factor2_forward_backward_4096():
    """The model built with factor 2.0 must forward AND backward at context 4096
    (the long-context fine-tune length): finite loss, gradients flow, no NaN."""
    model = make_model(2.0)
    model.train()
    torch.manual_seed(1)
    x = torch.randint(0, 128, (1, 4096))
    logits, _ = model(x, track_stats=False)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, 128), x.roll(-1, dims=1).reshape(-1))
    loss.backward()
    assert torch.isfinite(loss), f"loss not finite: {loss}"
    assert torch.isfinite(logits).all(), "NaN logits"
    g = model.embed.weight.grad
    assert g is not None and torch.isfinite(g).all(), "embedding grad missing/NaN"
    print("  model(factor=2.0) forward+backward @4096 (finite, grads flow)  PASS")


def test_kv_cache_equals_full_with_factor2():
    """With the SAME RoPE extension (factor 2.0), KV-cache generation must equal
    full-recompute generation (greedy). Verifies the extension is applied
    consistently in both the prefill (cache) and decode paths."""
    model = make_model(2.0)
    model.eval()
    torch.manual_seed(3)
    prompt = torch.randint(0, 128, (1, 512))
    engine = InferenceEngine(model, torch.device("cpu"))
    out_cache = engine.generate(prompt, 8, temperature=None, use_cache=True)
    out_full = engine.generate(prompt, 8, temperature=None, use_cache=False)
    gen_c = out_cache[0, 512:]
    gen_f = out_full[0, 512:]
    assert gen_c.shape == gen_f.shape
    assert torch.equal(gen_c, gen_f), \
        f"KV-cache != full recompute under factor 2.0:\n{gen_c}\n{gen_f}"
    print("  KV cache == full recompute (factor 2.0, greedy)  PASS")


def test_factor1_keeps_original_behavior():
    """Factor 1.0 must keep the ORIGINAL behavior:
    (a) a model built with factor 1.0 has inv_freq == base theta (no extension);
    (b) apply_rope_extension(model, 1.0, False) on a factor-1.0 model is a no-op
        (logits at a long position are bitwise-identical before/after)."""
    # (a) inv_freq == base theta
    model1 = make_model(1.0)
    rope = model1.blocks[0].attn.rope
    theta = 10000.0
    half = rope.head_dim // 2  # 8 for head_dim=16
    i = torch.arange(0, half, dtype=torch.float32) / half
    inv_base = 1.0 / (theta ** i)
    assert torch.equal(rope.inv_freq, inv_base), "factor 1.0 inv_freq != base theta"
    # (b) apply_rope_extension(1.0) is a no-op on a factor-1.0 model
    model1.eval()
    torch.manual_seed(4)
    x = torch.randint(0, 128, (1, 4096))
    with torch.no_grad():
        l_before, _ = model1(x, track_stats=False)
    apply_rope_extension(model1, 1.0, use_interpolation=False)
    with torch.no_grad():
        l_after, _ = model1(x, track_stats=False)
    assert torch.equal(l_before, l_after), \
        "factor 1.0 extension changed logits"
    print("  factor 1.0 keeps original behavior (inv_freq base + no-op ext)  PASS")


if __name__ == "__main__":
    test_model_factor2_inv_freq_is_base_scaling()
    test_model_factor2_forward_backward_4096()
    test_kv_cache_equals_full_with_factor2()
    test_factor1_keeps_original_behavior()
    print("rope factor-2.0 model: all tests passed")
