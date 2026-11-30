"""Tests for the final code revision (attention backend, KV cache validation,
generation, RoPE FP32, validation-loss state restoration).

CPU-only: uses a tiny randomly-initialized model (no checkpoint loaded, no GPU).
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from src.config import ModelConfig
from src.model.model import MiniLLM
from src.model.attention import CausalAttention
from src.kv_cache import KVCache
from src.generate import InferenceEngine


def make_cfg(n_layers=2, n_experts=0):
    return ModelConfig(
        d_model=32, n_layers=n_layers, n_heads=4, n_kv_heads=2, head_dim=8,
        intermediate_size=64, vocab_size=100, max_context=64,
        n_experts=n_experts, expert_intermediate_size=32, top_k=2, aux_loss_coef=0.01,
    )


# ---------------------------------------------------------------------------
# Attention backend: SDPA (default) and Manual, numerical equivalence
# ---------------------------------------------------------------------------

def test_attention_backend_default_sdpa():
    torch.manual_seed(0)
    attn = CausalAttention(make_cfg())
    assert attn.backend == "sdpa", "default backend must be 'sdpa'"
    print("  attention default backend = sdpa: PASS")


def test_attention_backend_invalid_rejected():
    try:
        CausalAttention(make_cfg(), backend="flash")
        raise AssertionError("invalid backend should raise")
    except ValueError:
        print("  attention invalid backend rejected: PASS")


def test_attention_sdpa_vs_manual_equivalence():
    """SDPA and Manual must produce equivalent outputs (within tolerance) for
    causal attention, GQA, and different sequence lengths (with and without
    KV cache). Not bit-for-bit (different floating-point operation order)."""
    torch.manual_seed(0)
    cfg = make_cfg()
    attn_sdpa = CausalAttention(cfg, backend="sdpa")
    attn_manual = CausalAttention(cfg, backend="manual")
    attn_manual.load_state_dict(attn_sdpa.state_dict())
    x = torch.randn(1, 16, 32)
    with torch.no_grad():
        y_sdpa = attn_sdpa(x)
        y_manual = attn_manual(x)
    assert torch.allclose(y_sdpa, y_manual, atol=1e-3, rtol=1e-3), \
        f"SDPA vs Manual mismatch: max diff {(y_sdpa - y_manual).abs().max().item()}"
    print("  attention SDPA vs Manual equivalence (no cache): PASS")
    cache_s = KVCache(1, cfg.n_kv_heads, cfg.head_dim, 32, x.device)
    cache_m = KVCache(1, cfg.n_kv_heads, cfg.head_dim, 32, x.device)
    with torch.no_grad():
        attn_sdpa(x, kv_cache=cache_s, start_pos=0)
        attn_manual(x, kv_cache=cache_m, start_pos=0)
        x1 = torch.randn(1, 1, 32)
        y_sdpa = attn_sdpa(x1, kv_cache=cache_s, start_pos=16)
        y_manual = attn_manual(x1, kv_cache=cache_m, start_pos=16)
    assert torch.allclose(y_sdpa, y_manual, atol=1e-3, rtol=1e-3), \
        f"SDPA vs Manual (cache) mismatch: max diff {(y_sdpa - y_manual).abs().max().item()}"
    print("  attention SDPA vs Manual equivalence (with cache): PASS")


def test_model_set_attention_backend():
    torch.manual_seed(0)
    model = MiniLLM(make_cfg())
    assert model.attention_backend() == "sdpa"
    model.set_attention_backend("manual")
    assert model.attention_backend() == "manual"
    model.set_attention_backend("sdpa")
    assert model.attention_backend() == "sdpa"
    try:
        model.set_attention_backend("flash")
        raise AssertionError("invalid backend should raise")
    except ValueError:
        pass
    print("  model set_attention_backend: PASS")


# ---------------------------------------------------------------------------
# KV cache validation
# ---------------------------------------------------------------------------

def test_kv_cache_validation():
    dev = torch.device("cpu")
    cache = KVCache(1, 2, 8, 16, dev, torch.float32)
    k = torch.randn(1, 2, 4, 8)
    v = torch.randn(1, 2, 4, 8)
    cache.update(k, v)
    assert cache.pos == 4
    try:
        cache.update(torch.randn(1, 2, 4, 8), torch.randn(1, 2, 3, 8))
        raise AssertionError("K/V shape mismatch should raise")
    except ValueError:
        pass
    try:
        cache.update(torch.randn(2, 2, 4, 8), torch.randn(2, 2, 4, 8))
        raise AssertionError("batch mismatch should raise")
    except ValueError:
        pass
    try:
        cache.update(torch.randn(1, 3, 4, 8), torch.randn(1, 3, 4, 8))
        raise AssertionError("KV heads mismatch should raise")
    except ValueError:
        pass
    try:
        cache.update(torch.randn(1, 2, 4, 16), torch.randn(1, 2, 4, 16))
        raise AssertionError("head dim mismatch should raise")
    except ValueError:
        pass
    try:
        cache.update(torch.randn(1, 2, 4, 8, dtype=torch.float16),
                     torch.randn(1, 2, 4, 8, dtype=torch.float16))
        raise AssertionError("dtype mismatch should raise")
    except ValueError:
        pass
    try:
        cache.update(torch.randn(1, 2, 20, 8), torch.randn(1, 2, 20, 8))
        raise AssertionError("overflow should raise")
    except RuntimeError:
        pass
    cache.reset()
    assert cache.pos == 0
    cache.update(k, v)
    assert cache.pos == 4
    print("  KV cache validation: PASS")


def test_kv_cache_position_mismatch():
    """start_pos != cache.pos must raise BEFORE any modification."""
    dev = torch.device("cpu")
    cache = KVCache(1, 2, 8, 16, dev, torch.float32)
    k = torch.randn(1, 2, 4, 8)
    v = torch.randn(1, 2, 4, 8)
    cache.update(k, v)
    assert cache.pos == 4
    k2 = torch.randn(1, 2, 2, 8)
    v2 = torch.randn(1, 2, 2, 8)
    try:
        cache.update(k2, v2, start_pos=0)  # cache.pos is 4
        raise AssertionError("start_pos mismatch should raise")
    except ValueError:
        pass
    assert cache.pos == 4, "cache position must be unchanged after a rejected update"
    # A matching start_pos is accepted.
    cache.update(k2, v2, start_pos=4)
    assert cache.pos == 6
    # Omitting start_pos keeps the legacy append semantics.
    cache.update(torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 8))
    assert cache.pos == 7
    print("  KV cache position mismatch: PASS")


def test_attention_cache_position_mismatch():
    """Attention must reject a start_pos that disagrees with the cache position."""
    torch.manual_seed(0)
    cfg = make_cfg()
    attn = CausalAttention(cfg)
    cache = KVCache(1, cfg.n_kv_heads, cfg.head_dim, 32, torch.device("cpu"))
    x = torch.randn(1, 8, 32)
    with torch.no_grad():
        attn(x, kv_cache=cache, start_pos=0)  # cache.pos -> 8
        try:
            attn(torch.randn(1, 4, 32), kv_cache=cache, start_pos=0)  # mismatch
            raise AssertionError("mismatched start_pos should raise")
        except ValueError:
            pass
    assert cache.pos == 8, "cache must be unmodified after a rejected forward"
    print("  attention cache position mismatch: PASS")


def test_kv_cache_independent_kv_checks():
    """K and V are validated INDEPENDENTLY: the device and dtype of EACH of
    k_new and v_new are checked against the cache, with a clear error before
    any modification (cache.pos must be unchanged after a rejected update)."""
    dev = torch.device("cpu")
    cache = KVCache(1, 2, 8, 16, dev, torch.float32)
    k = torch.randn(1, 2, 4, 8)
    v = torch.randn(1, 2, 4, 8)
    cache.update(k, v)
    assert cache.pos == 4
    # K correct, V wrong dtype
    try:
        cache.update(k, torch.randn(1, 2, 4, 8, dtype=torch.float16))
        raise AssertionError("V dtype mismatch should raise")
    except ValueError as e:
        assert "v_new" in str(e), f"error must name v_new: {e}"
    assert cache.pos == 4, "cache.pos must be unchanged after a rejected update"
    # K wrong dtype, V correct (sanity: the K check still works)
    try:
        cache.update(torch.randn(1, 2, 4, 8, dtype=torch.float16), v)
        raise AssertionError("K dtype mismatch should raise")
    except ValueError as e:
        assert "k_new" in str(e), f"error must name k_new: {e}"
    assert cache.pos == 4
    # Device mismatch checks (only if the environment supports a second device)
    if torch.cuda.is_available():
        # K correct, V wrong device
        try:
            cache.update(k, torch.randn(1, 2, 4, 8).cuda())
            raise AssertionError("V device mismatch should raise")
        except ValueError as e:
            assert "v_new" in str(e), f"error must name v_new: {e}"
        assert cache.pos == 4
        # K wrong device, V correct
        try:
            cache.update(torch.randn(1, 2, 4, 8).cuda(), v)
            raise AssertionError("K device mismatch should raise")
        except ValueError as e:
            assert "k_new" in str(e), f"error must name k_new: {e}"
        assert cache.pos == 4
        print("  KV cache independent K/V checks (dtype + device, CUDA available): PASS")
    else:
        print("  KV cache independent K/V checks (dtype checked; device skipped, no CUDA): PASS")


def test_benchmark_output_collision():
    """The run-ID collision check (unique_run_id, used by all three benchmark
    scripts) must consider .json, .csv AND .log: if ANY of the three files
    already exists, a different run ID must be chosen (no overwrite)."""
    import tempfile
    from src.eval.bench_kv_cache import unique_run_id as u_kv
    from src.eval.bench_long_context import unique_run_id as u_lc
    from src.eval.bench_dense_moe import unique_run_id as u_dm
    for fn, prefix in ((u_kv, "kv_cache_benchmark_"),
                      (u_lc, "long_context_benchmark_"),
                      (u_dm, "dense_moe_benchmark_")):
        with tempfile.TemporaryDirectory() as d:
            # Empty dir -> base ID is used.
            assert fn(d, prefix, "20260101_000000") == "20260101_000000"
            # Only .csv exists -> a different ID must be chosen.
            open(os.path.join(d, prefix + "20260101_000000.csv"), "w").close()
            assert fn(d, prefix, "20260101_000000") == "20260101_000000_1"
            # Only .log exists -> a different ID must be chosen.
            open(os.path.join(d, prefix + "20260101_000000.log"), "w").close()
            assert fn(d, prefix, "20260101_000000") == "20260101_000000_1"
            # All three exist -> still a different ID, and the chosen ID must
            # not collide with ANY existing file.
            open(os.path.join(d, prefix + "20260101_000000.json"), "w").close()
            rid = fn(d, prefix, "20260101_000000")
            assert rid != "20260101_000000"
            for ext in ("json", "csv", "log"):
                assert not os.path.exists(os.path.join(d, prefix + rid + "." + ext)), \
                    f"chosen run ID {rid} collides with an existing .{ext} file"
    print("  benchmark output collision (json+csv+log, all 3 scripts): PASS")


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def test_generation_max_new_zero():
    torch.manual_seed(0)
    model = MiniLLM(make_cfg())
    model.eval()
    engine = InferenceEngine(model, torch.device("cpu"))
    prompt = torch.randint(0, 100, (1, 4))
    out = engine.generate(prompt, 0)
    assert out.shape == (1, 4), f"max_new=0 should return the prompt, got {out.shape}"
    assert torch.equal(out, prompt), "max_new=0 should return the prompt unchanged"
    print("  generation max_new=0: PASS")


def test_generation_max_new_negative():
    torch.manual_seed(0)
    model = MiniLLM(make_cfg())
    model.eval()
    engine = InferenceEngine(model, torch.device("cpu"))
    prompt = torch.randint(0, 100, (1, 4))
    try:
        engine.generate(prompt, -1)
        raise AssertionError("negative max_new should raise")
    except ValueError:
        pass
    print("  generation max_new<0 rejected: PASS")


def test_generation_empty_prompt():
    torch.manual_seed(0)
    model = MiniLLM(make_cfg())
    model.eval()
    engine = InferenceEngine(model, torch.device("cpu"))
    try:
        engine.generate(torch.empty(1, 0), 4)
        raise AssertionError("empty prompt should raise")
    except ValueError:
        pass
    print("  generation empty prompt rejected: PASS")


def test_generation_sampling_validation():
    torch.manual_seed(0)
    model = MiniLLM(make_cfg())
    model.eval()
    engine = InferenceEngine(model, torch.device("cpu"))
    prompt = torch.randint(0, 100, (1, 4))
    try:
        engine.generate(prompt, 4, temperature=0.0)
        raise AssertionError("temperature=0 should raise")
    except ValueError:
        pass
    try:
        engine.generate(prompt, 4, top_k=0)
        raise AssertionError("top_k=0 should raise")
    except ValueError:
        pass
    try:
        engine.generate(prompt, 4, top_p=1.5)
        raise AssertionError("top_p=1.5 should raise")
    except ValueError:
        pass
    print("  generation sampling validation: PASS")


def test_generation_cache_dtype_defaults_to_model():
    torch.manual_seed(0)
    model = MiniLLM(make_cfg())
    model.eval()
    engine = InferenceEngine(model, torch.device("cpu"))
    assert engine.dtype == torch.float32, f"expected FP32 (model dtype), got {engine.dtype}"
    print("  generation cache dtype defaults to model: PASS")


# ---------------------------------------------------------------------------
# RoPE FP32 (even when the model is BF16)
# ---------------------------------------------------------------------------

def test_rope_bf16_precision():
    """RoPE must KEEP inv_freq in FP32 even after .to(BF16)/.bfloat16()
    (the buffer must not be quantized), compute frequency/sin/cos in FP32,
    and cast the result back to the input dtype. The BF16 output is compared
    against a reference computed from the ORIGINAL FP32 inv_freq (not just
    checked for finiteness).
    """
    torch.manual_seed(0)
    from src.model.rope import RoPE

    def rope_reference(x_fp32, positions, inv_freq):
        """Reference rotation computed in FP32 from the original FP32 inv_freq."""
        freqs = torch.outer(positions, inv_freq)
        cos = freqs.cos().unsqueeze(0).unsqueeze(0)
        sin = freqs.sin().unsqueeze(0).unsqueeze(0)
        x1, x2 = x_fp32[..., : x_fp32.shape[-1] // 2], x_fp32[..., x_fp32.shape[-1] // 2:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

    # head_dim 64 and 128
    for head_dim in (64, 128):
        rope = RoPE(head_dim, theta=10000.0, ext_factor=1.0, use_interpolation=False)
        assert rope.inv_freq.dtype == torch.float32
        inv_freq_ref = rope.inv_freq.detach().clone()  # the ORIGINAL FP32 values
        x_fp32 = torch.randn(1, 2, 8, head_dim)
        out_fp32 = rope(x_fp32, positions=torch.arange(8, dtype=torch.float32))
        assert out_fp32.dtype == torch.float32, f"expected FP32 output, got {out_fp32.dtype}"
        # .to(BF16) must NOT quantize inv_freq (dtype AND values)
        rope_bf16 = rope.to(torch.bfloat16)
        assert rope_bf16.inv_freq.dtype == torch.float32, \
            f"inv_freq must stay FP32 after .to(BF16), got {rope_bf16.inv_freq.dtype}"
        assert torch.equal(rope_bf16.inv_freq, inv_freq_ref), \
            "inv_freq values must be the original FP32 values after .to(BF16)"
        # .bfloat16() must NOT quantize inv_freq either
        rope_bf16b = rope.bfloat16()
        assert rope_bf16b.inv_freq.dtype == torch.float32, \
            f"inv_freq must stay FP32 after .bfloat16(), got {rope_bf16b.inv_freq.dtype}"
        assert torch.equal(rope_bf16b.inv_freq, inv_freq_ref), \
            "inv_freq values must be the original FP32 values after .bfloat16()"
        # BF16 output vs reference computed from the original FP32 inv_freq
        x_bf16 = x_fp32.to(torch.bfloat16)
        out_bf16 = rope_bf16(x_bf16, positions=torch.arange(8, dtype=torch.float32))
        assert out_bf16.dtype == torch.bfloat16, f"expected BF16 output, got {out_bf16.dtype}"
        ref = rope_reference(x_bf16.float(), torch.arange(8, dtype=torch.float32),
                            inv_freq_ref).to(torch.bfloat16)
        diff = (out_bf16.float() - ref.float()).abs().max().item()
        assert diff < 2e-2, f"BF16 RoPE deviates from FP32 reference: max diff {diff}"
        # Also vs the FP32 output: the difference is pure BF16 quantization of
        # the input and of the final output (rotation preserves the norm, so
        # values are O(1); BF16 quantum ~ value * 2^-8). atol=2e-2 covers the
        # input + output quantization for O(1)-magnitude values.
        assert torch.allclose(out_bf16.float(), out_fp32, atol=2e-2, rtol=1e-2), \
            f"BF16 RoPE deviates too much from FP32 output: max diff {(out_bf16.float() - out_fp32).abs().max().item()}"
    # Large positions: 4096 and 100000, BF16 output vs FP32 reference
    rope = RoPE(64, theta=10000.0, ext_factor=1.0, use_interpolation=False)
    inv_freq_ref = rope.inv_freq.detach().clone()
    rope_bf16 = rope.to(torch.bfloat16)
    assert rope_bf16.inv_freq.dtype == torch.float32
    for pos_max in (4096, 100000):
        x_fp32 = torch.randn(1, 1, 4, 64)
        positions = torch.linspace(0, pos_max, 4, dtype=torch.float32)
        out_bf16 = rope_bf16(x_fp32.to(torch.bfloat16), positions=positions)
        ref = rope_reference(x_fp32.to(torch.bfloat16).float(), positions,
                            inv_freq_ref).to(torch.bfloat16)
        diff = (out_bf16.float() - ref.float()).abs().max().item()
        assert torch.isfinite(out_bf16).all(), f"RoPE at positions up to {pos_max} must be finite"
        assert diff < 2e-2, f"BF16 RoPE at positions up to {pos_max} deviates: max diff {diff}"
    print("  RoPE FP32 precision (inv_freq stays FP32 after .to(BF16)/.bfloat16(); "
          "head_dim 64/128; positions 4096/100000; vs FP32 reference): PASS")


# ---------------------------------------------------------------------------
# Validation loss: restore train/eval state
# ---------------------------------------------------------------------------

def test_val_loss_restores_state():
    torch.manual_seed(0)
    model = MiniLLM(make_cfg())

    class TinyLoader:
        def __init__(self, n=2):
            self.n = n
        def __iter__(self):
            for _ in range(self.n):
                x = torch.randint(0, 100, (2, 8))
                yield x, torch.randint(0, 100, (2, 8))

    model.train()
    model.compute_val_loss(TinyLoader(), torch.device("cpu"))
    assert model.training, "model should return to train mode"
    model.eval()
    model.compute_val_loss(TinyLoader(), torch.device("cpu"))
    assert not model.training, "model should stay in eval mode"
    print("  val_loss restores train/eval state: PASS")


def test_val_loss_restores_state_on_exception():
    torch.manual_seed(0)
    model = MiniLLM(make_cfg())

    class BadLoader:
        def __iter__(self):
            yield torch.randint(0, 100, (2, 8)), torch.randint(0, 100, (2, 3))
            raise RuntimeError("simulated failure")

    model.train()
    try:
        model.compute_val_loss(BadLoader(), torch.device("cpu"))
    except (RuntimeError, AssertionError):
        pass
    assert model.training, "model should return to train mode even on exception"
    print("  val_loss restores state on exception: PASS")


if __name__ == "__main__":
    test_attention_backend_default_sdpa()
    test_attention_backend_invalid_rejected()
    test_attention_sdpa_vs_manual_equivalence()
    test_model_set_attention_backend()
    test_kv_cache_validation()
    test_kv_cache_position_mismatch()
    test_attention_cache_position_mismatch()
    test_kv_cache_independent_kv_checks()
    test_benchmark_output_collision()
    test_generation_max_new_zero()
    test_generation_max_new_negative()
    test_generation_empty_prompt()
    test_generation_sampling_validation()
    test_generation_cache_dtype_defaults_to_model()
    test_rope_bf16_precision()
    test_val_loss_restores_state()
    test_val_loss_restores_state_on_exception()
    print("Final revision: all tests passed")
