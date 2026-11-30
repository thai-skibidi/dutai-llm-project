"""Unit tests for SwiGLU FFN."""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F


def test_shape():
    from src.model.ffn import SwiGLU
    ffn = SwiGLU(64, 128)
    x = torch.randn(2, 5, 64)
    y = ffn(x)
    assert y.shape == (2, 5, 64)


def test_math():
    from src.model.ffn import SwiGLU
    torch.manual_seed(0)
    ffn = SwiGLU(64, 128)
    x = torch.randn(2, 5, 64)
    y = ffn(x)
    ref = ffn.down(F.silu(ffn.gate(x)) * ffn.up(x))
    assert torch.allclose(y, ref, atol=1e-5)


def test_gradient_flow():
    from src.model.ffn import SwiGLU
    ffn = SwiGLU(64, 128)
    x = torch.randn(2, 5, 64, requires_grad=True)
    ffn(x).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


if __name__ == "__main__":
    test_shape()
    test_math()
    test_gradient_flow()
    print("SwiGLU: all tests passed")
