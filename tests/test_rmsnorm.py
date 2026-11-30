"""Unit tests for RMSNorm."""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from src.model.rmsnorm import RMSNorm


def test_shape_and_values():
    torch.manual_seed(0)
    x = torch.randn(2, 5, 8)
    norm = RMSNorm(8)
    y = norm(x)
    assert y.shape == x.shape
    # manual reference (fp32)
    ref = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * norm.weight
    assert torch.allclose(y, ref, atol=1e-5)


def test_gradient_flow():
    x = torch.randn(2, 4, 8, requires_grad=True)
    norm = RMSNorm(8)
    y = norm(x)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert norm.weight.grad is not None


def test_dtype_preserved():
    x = torch.randn(2, 4, 8, dtype=torch.bfloat16)
    norm = RMSNorm(8)
    y = norm(x)
    assert y.dtype == torch.bfloat16


if __name__ == "__main__":
    test_shape_and_values()
    test_gradient_flow()
    test_dtype_preserved()
    print("RMSNorm: all tests passed")
