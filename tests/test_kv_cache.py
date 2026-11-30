"""Unit tests for the dynamic KV cache."""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from src.kv_cache import KVCache


def test_update_and_shape():
    c = KVCache(2, 4, 8, 32, "cpu")
    assert c.shape == (2, 4, 0, 8)
    k = torch.randn(2, 4, 5, 8)
    v = torch.randn(2, 4, 5, 8)
    k_full, v_full = c.update(k, v)
    assert c.shape == (2, 4, 5, 8)
    assert k_full.shape == (2, 4, 5, 8)
    assert torch.allclose(k_full, k)
    assert torch.allclose(v_full, v)


def test_incremental_append():
    c = KVCache(1, 2, 4, 16, "cpu")
    k1 = torch.randn(1, 2, 3, 4)
    v1 = torch.randn(1, 2, 3, 4)
    c.update(k1, v1)
    k2 = torch.randn(1, 2, 2, 4)
    v2 = torch.randn(1, 2, 2, 4)
    k_full, v_full = c.update(k2, v2)
    assert c.pos == 5
    assert torch.allclose(k_full[:, :, :3], k1)
    assert torch.allclose(k_full[:, :, 3:], k2)
    assert torch.allclose(v_full[:, :, :3], v1)
    assert torch.allclose(v_full[:, :, 3:], v2)


def test_overflow_raises():
    c = KVCache(1, 2, 4, 4, "cpu")
    k = torch.randn(1, 2, 3, 4)
    c.update(k, k)
    try:
        c.update(torch.randn(1, 2, 2, 4), torch.randn(1, 2, 2, 4))
        raise AssertionError("expected overflow error")
    except RuntimeError as e:
        assert "overflow" in str(e)


def test_reset():
    c = KVCache(1, 2, 4, 16, "cpu")
    c.update(torch.randn(1, 2, 5, 4), torch.randn(1, 2, 5, 4))
    c.reset()
    assert c.pos == 0
    k = torch.randn(1, 2, 3, 4)
    k_full, _ = c.update(k, k)
    assert c.pos == 3
    assert torch.allclose(k_full, k)


def test_batch_handling():
    c = KVCache(4, 2, 4, 32, "cpu")
    k = torch.randn(4, 2, 7, 4)
    c.update(k, k)
    assert c.shape == (4, 2, 7, 4)


if __name__ == "__main__":
    test_update_and_shape()
    test_incremental_append()
    test_overflow_raises()
    test_reset()
    test_batch_handling()
    print("KVCache: all tests passed")
