"""Unit tests for Causal GQA Attention."""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from src.config import ModelConfig
from src.model.attention import CausalAttention
from src.kv_cache import KVCache


def make_cfg(**kw):
    base = dict(
        d_model=64, n_layers=1, n_heads=4, n_kv_heads=2, head_dim=16,
        intermediate_size=128, vocab_size=100, max_context=64, rope_theta=10000.0,
        n_experts=0, expert_intermediate_size=64, top_k=2, aux_loss_coef=0.01,
    )
    base.update(kw)
    return ModelConfig(**base)


def test_output_shape():
    torch.manual_seed(0)
    attn = CausalAttention(make_cfg())
    x = torch.randn(2, 8, 64)
    y = attn(x)
    assert y.shape == (2, 8, 64)


def test_causal_mask_future_invariance():
    # Changing a FUTURE token must not affect the output at an earlier position.
    torch.manual_seed(0)
    attn = CausalAttention(make_cfg())
    x1 = torch.randn(1, 8, 64)
    x2 = x1.clone()
    x2[0, 7] = torch.randn(64)  # change last token only
    y1 = attn(x1)
    y2 = attn(x2)
    assert torch.allclose(y1[0, :7], y2[0, :7], atol=1e-5)
    # but the last position does change
    assert not torch.allclose(y1[0, 7], y2[0, 7], atol=1e-3)


def test_gqa_mapping():
    # 4 query heads, 2 KV heads: head h uses kv head h // 2.
    # Verify by zeroing one KV head's projection and checking which query heads
    # are affected (inspecting the pre-o_proj tensor, since o_proj mixes heads).
    torch.manual_seed(0)
    attn = CausalAttention(make_cfg())
    x = torch.randn(1, 4, 64)
    captured = {}
    def hook(module, inp, out):
        captured["pre_o"] = inp[0].detach()
    attn.o_proj.register_forward_hook(hook)
    attn(x)
    pre0 = captured["pre_o"]
    # zero out KV head 1 (2nd of 2 KV heads; each head = 16 dims, k_proj out = 32)
    with torch.no_grad():
        attn.k_proj.weight[16:32].zero_()
        attn.v_proj.weight[16:32].zero_()
    attn(x)
    pre1 = captured["pre_o"]
    # pre_o: (B, S, H*HD) -> (B, S, H, HD)
    p0 = pre0.view(1, 4, 4, 16)
    p1 = pre1.view(1, 4, 4, 16)
    assert torch.allclose(p0[:, :, :2, :], p1[:, :, :2, :], atol=1e-4), "kv head 0 should be untouched"
    assert not torch.allclose(p0[:, :, 2:, :], p1[:, :, 2:, :], atol=1e-3), "kv head 1 should be affected"


def test_kv_cache_matches_nocache():
    torch.manual_seed(0)
    attn = CausalAttention(make_cfg())
    x = torch.randn(1, 6, 64)
    # no cache: full sequence
    y_full = attn(x)
    # with cache: prefill first 4, then decode 2
    cache = KVCache(1, 2, 16, 16, x.device)
    y_prefill = attn(x[:, :4], kv_cache=cache)
    y_decode = attn(x[:, 4:], kv_cache=cache, start_pos=4)
    assert torch.allclose(y_full[:, :4], y_prefill, atol=1e-4)
    assert torch.allclose(y_full[:, 4:], y_decode, atol=1e-4)
    assert cache.shape == (1, 2, 6, 16)


def test_cache_reset():
    torch.manual_seed(0)
    attn = CausalAttention(make_cfg())
    x = torch.randn(1, 4, 64)
    cache = KVCache(1, 2, 16, 16, x.device)
    attn(x, kv_cache=cache)
    assert cache.pos == 4
    cache.reset()
    assert cache.pos == 0
    y = attn(x, kv_cache=cache)
    y_ref = attn(x)
    assert torch.allclose(y, y_ref, atol=1e-4)


def test_gradient_flow():
    x = torch.randn(2, 6, 64, requires_grad=True)
    attn = CausalAttention(make_cfg())
    attn(x).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_math_backend_matches_manual_causal_attention():
    # The GPU fix falls back to the MATH SDPA backend when EFFICIENT is
    # unavailable (e.g. ROCm gfx1200 / RX 9060 XT). This test verifies that
    # the MATH backend computes the IDENTICAL attention as the explicit
    # matmul + causal mask + softmax (which the ON/inference path uses), so
    # the KV-cache ON/OFF benchmark comparison stays fair and correct.
    from torch.nn.attention import SDPBackend, sdpa_kernel
    import torch.nn.functional as F
    torch.manual_seed(0)
    B, H, S, D = 1, 4, 8, 16
    q = torch.randn(B, H, S, D)
    k = torch.randn(B, H, S, D)
    v = torch.randn(B, H, S, D)
    scale = 1.0 / (D ** 0.5)
    with sdpa_kernel(SDPBackend.MATH):
        y_math = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    # Manual causal attention (explicit matmul + causal mask + softmax)
    attn = torch.matmul(q, k.transpose(2, 3)) * scale
    mask = torch.triu(torch.ones(S, S, device=q.device), diagonal=1).bool()
    attn = attn.masked_fill(mask, float("-inf"))
    attn = attn.softmax(dim=-1)
    y_manual = torch.matmul(attn, v)
    assert torch.allclose(y_math, y_manual, atol=1e-5), \
        "MATH backend must match manual causal attention"


if __name__ == "__main__":
    test_output_shape()
    test_causal_mask_future_invariance()
    test_gqa_mapping()
    test_kv_cache_matches_nocache()
    test_cache_reset()
    test_gradient_flow()
    test_math_backend_matches_manual_causal_attention()
    print("Attention: all tests passed")
