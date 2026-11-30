"""Unit tests for src/quant/quantize.py (CPU, no GPU).

Checks:
  1. Round-trip error bound: max|W - W_hat| <= max(|W|)/254 + eps (per-channel scale/2).
  2. Per-channel: each row uses its own scale (verify on a crafted tensor).
  3. Save/load equivalence: dequant(load(save(quant))) == dequant(quant) bitwise.
  4. Size reduction: quantized bytes (incl. scales + passthrough) < 0.30 x original.
  5. Determinism: quantize twice -> identical Q (bitwise).
  6. Passthrough: 1D norm gammas kept bitwise-identical.
  7. Zero-row edge case: all-zero row -> Q=0, dequant=0 (no NaN/Inf).
  8. Checkpoint pipeline: quantize_checkpoint on a synthetic ckpt -> report fields.
"""
from __future__ import annotations

import os
import sys
import tempfile

import pytest
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.quant import (  # noqa: E402
    dequantize_state_dict,
    dequantize_weight,
    load_quantized,
    measure_size,
    quantize_checkpoint,
    quantize_state_dict,
    quantize_weight,
    save_quantized,
)


@pytest.fixture
def tmp(tmp_path):
    """Pytest adapter for the script-mode `tmp: str` argument (a temp dir path).

    In script mode (if __name__ == "__main__") the tests receive the real
    TemporaryDirectory() path; under pytest this fixture provides the same
    thing, so both invocation styles keep working.
    """
    return str(tmp_path)


def test_roundtrip_error_bound():
    torch.manual_seed(0)
    W = torch.randn(512, 256) * 0.02
    Q, s = quantize_weight(W)
    W_hat = dequantize_weight(Q, s)
    max_err = (W - W_hat).abs().amax().item()
    bound = W.abs().amax().item() / 254.0  # scale/2 = (max/127)/2
    assert max_err <= bound + 1e-9, f"max_err {max_err} > bound {bound}"
    assert Q.dtype == torch.int8
    assert s.shape == (512,)
    print(f"  roundtrip: max_err={max_err:.3e}, bound={bound:.3e}  PASS")


def test_per_channel_scale():
    # Row 0 has max 1.0, row 1 has max 0.1 -> scales must differ 10x.
    W = torch.zeros(2, 4)
    W[0] = torch.tensor([1.0, -1.0, 0.5, 0.0])
    W[1] = torch.tensor([0.1, -0.1, 0.05, 0.0])
    Q, s = quantize_weight(W)
    assert abs(s[0].item() / s[1].item() - 10.0) < 1e-5, f"scale ratio {s[0].item()/s[1].item()} != 10"
    # Row 0: 1.0 -> 127, -1.0 -> -127
    assert Q[0, 0].item() == 127 and Q[0, 1].item() == -127
    # Row 1: 0.1 -> 127 (its own scale)
    assert Q[1, 0].item() == 127
    print("  per-channel scale  PASS")


def test_save_load_equivalence(tmp: str):
    torch.manual_seed(1)
    sd = {
        "a.weight": torch.randn(64, 32) * 0.02,
        "b.weight": torch.randn(128, 64) * 0.01,
        "norm.weight": torch.randn(64) + 1.0,  # 1D passthrough
    }
    quant, scales, passthrough, metadata = quantize_state_dict(sd)
    path = os.path.join(tmp, "test.quant.pt")
    save_quantized(path, quant, scales, passthrough, metadata)
    q2, s2, p2, m2 = load_quantized(path)
    deq1 = dequantize_state_dict(quant, scales, passthrough)
    deq2 = dequantize_state_dict(q2, s2, p2)
    for name in deq1:
        assert torch.equal(deq1[name], deq2[name]), f"save/load mismatch for {name}"
    assert torch.equal(passthrough["norm.weight"], p2["norm.weight"])
    print("  save/load equivalence  PASS")


def test_size_reduction(tmp: str):
    torch.manual_seed(2)
    sd = {
        "a.weight": torch.randn(4096, 1024) * 0.02,  # dominant
        "b.weight": torch.randn(1024, 4096) * 0.02,
        "norm.weight": torch.randn(1024) + 1.0,
    }
    orig_bytes, _ = measure_size(sd)
    quant, scales, passthrough, metadata = quantize_state_dict(sd)
    quant_bytes = (
        sum(t.numel() * t.element_size() for t in quant.values())
        + sum(t.numel() * t.element_size() for t in scales.values())
        + sum(t.numel() * t.element_size() for t in passthrough.values())
    )
    ratio = quant_bytes / orig_bytes
    assert ratio < 0.30, f"size ratio {ratio:.3f} >= 0.30"
    print(f"  size reduction: ratio={ratio:.4f} (int8+scale vs fp32)  PASS")


def test_determinism():
    torch.manual_seed(3)
    W = torch.randn(128, 64) * 0.02
    Q1, s1 = quantize_weight(W)
    Q2, s2 = quantize_weight(W)
    assert torch.equal(Q1, Q2) and torch.equal(s1, s2)
    print("  determinism  PASS")


def test_passthrough_bitwise():
    torch.manual_seed(4)
    gamma = torch.randn(768) + 1.0
    sd = {"norm.weight": gamma, "a.weight": torch.randn(8, 8)}
    quant, scales, passthrough, _ = quantize_state_dict(sd)
    assert torch.equal(passthrough["norm.weight"], gamma)
    assert "norm.weight" not in quant
    print("  passthrough bitwise  PASS")


def test_zero_row_edge_case():
    W = torch.zeros(2, 4)
    W[1] = torch.tensor([0.5, -0.5, 0.25, 0.0])
    Q, s = quantize_weight(W)
    W_hat = dequantize_weight(Q, s)
    assert torch.isfinite(W_hat).all(), "NaN/Inf in dequant of zero row"
    assert (W_hat[0] == 0).all(), "zero row must dequant to zero"
    assert Q[0].sum().item() == 0
    print("  zero-row edge case  PASS")


def test_checkpoint_pipeline(tmp: str):
    torch.manual_seed(5)
    sd = {
        "embed.weight": torch.randn(256, 32) * 0.02,
        "blocks.0.attn.q_proj.weight": torch.randn(64, 32) * 0.02,
        "blocks.0.attn_norm.weight": torch.randn(32) + 1.0,
    }
    ckpt_path = os.path.join(tmp, "fake.ckpt.pt")
    torch.save({"model": sd, "step": 100}, ckpt_path)
    out_path = os.path.join(tmp, "fake.quant.pt")
    rep = quantize_checkpoint(ckpt_path, out_path)
    assert os.path.exists(out_path)
    assert rep["n_quantized"] == 2 and rep["n_passthrough"] == 1
    assert rep["size_ratio"] < 0.30
    assert rep["total_max_err"] > 0 and rep["total_mean_err"] > 0
    assert rep["total_max_err"] <= rep["total_mean_err"] * 100 + 1e-9  # sanity
    print(f"  checkpoint pipeline: size_ratio={rep['size_ratio']:.4f}, "
          f"max_err={rep['total_max_err']:.3e}, mean_err={rep['total_mean_err']:.3e}  PASS")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        print("test_roundtrip_error_bound:")
        test_roundtrip_error_bound()
        print("test_per_channel_scale:")
        test_per_channel_scale()
        print("test_save_load_equivalence:")
        test_save_load_equivalence(tmp)
        print("test_size_reduction:")
        test_size_reduction(tmp)
        print("test_determinism:")
        test_determinism()
        print("test_passthrough_bitwise:")
        test_passthrough_bitwise()
        print("test_zero_row_edge_case:")
        test_zero_row_edge_case()
        print("test_checkpoint_pipeline:")
        test_checkpoint_pipeline(tmp)
    print("quant: all tests passed")
