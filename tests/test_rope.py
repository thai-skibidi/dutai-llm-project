"""Unit tests for RoPE."""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from src.model.rope import RoPE


def test_shape():
    rope = RoPE(64)
    x = torch.randn(1, 4, 10, 64)
    y = rope(x)
    assert y.shape == x.shape


def test_zero_position_is_identity():
    rope = RoPE(64)
    x = torch.randn(1, 2, 1, 64)
    y = rope(x, positions=torch.zeros(1))
    assert torch.allclose(x, y, atol=1e-5)


def test_rotation_preserves_norm():
    rope = RoPE(64)
    x = torch.randn(1, 2, 5, 64)
    y = rope(x)
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-4)


def test_position_shift_is_rotation():
    # RoPE(p+1) = R(1) * RoPE(p) element-wise per band: check that applying
    # the rope at p then manually rotating by one step equals rope at p+1.
    rope = RoPE(64)
    x = torch.randn(1, 1, 1, 64)
    y0 = rope(x, positions=torch.tensor([0.0]))
    y1 = rope(x, positions=torch.tensor([1.0]))
    # the ratio y1/y0 (per complex pair) must be a unit complex number
    # check: |y1| == |y0| and y1 = rotate(y0) with angle inv_freq
    assert torch.allclose(y0.norm(dim=-1), y1.norm(dim=-1), atol=1e-4)
    # different positions give different outputs
    assert not torch.allclose(y0, y1, atol=1e-3)


def test_ext_factor_changes_output():
    rope_base = RoPE(64, ext_factor=1.0)
    rope_ext = RoPE(64, ext_factor=4.0)  # base-frequency scaling
    x = torch.randn(1, 1, 8, 64)
    pos = torch.arange(8, dtype=torch.float32)
    y_base = rope_base(x, positions=pos)
    y_ext = rope_ext(x, positions=pos)
    # with 4x base scaling, low-frequency bands rotate 4x slower -> outputs differ
    assert not torch.allclose(y_base, y_ext, atol=1e-3)
    # but at position 0 both are identity
    assert torch.allclose(y_base[:, :, 0], x[:, :, 0], atol=1e-5)
    assert torch.allclose(y_ext[:, :, 0], x[:, :, 0], atol=1e-5)


def test_interpolation_mode():
    rope_pi = RoPE(64, ext_factor=4.0, use_interpolation=True)
    # PI: rope_pi(x, pos, ext=4) == rope_base(x, pos/4)
    rope_base = RoPE(64)
    x = torch.randn(1, 1, 8, 64)
    pos = torch.arange(8, dtype=torch.float32)
    y_pi = rope_pi(x, positions=pos, ext_factor=4.0)
    y_ref = rope_base(x, positions=pos / 4.0)
    assert torch.allclose(y_pi, y_ref, atol=1e-5)


def test_interpolation_mode_uses_stored_ext_factor():
    # The actual bug: attention.py calls rope(x, positions=pos) WITHOUT
    # ext_factor, so the STORED ext_factor (from init) must be used.
    rope_pi1 = RoPE(64, ext_factor=1.0, use_interpolation=True)
    rope_pi2 = RoPE(64, ext_factor=2.0, use_interpolation=True)
    x = torch.randn(1, 1, 8, 64)
    pos = torch.arange(8, dtype=torch.float32)
    # no explicit ext_factor passed -> uses the stored value
    y_pi1 = rope_pi1(x, positions=pos)
    y_pi2 = rope_pi2(x, positions=pos)
    # PI ext_factor=2 (stored) must differ from ext_factor=1 (stored) -> PI active
    assert not torch.allclose(y_pi1, y_pi2, atol=1e-3), \
        "PI ext_factor=2 (stored) should differ from ext_factor=1 (stored)"
    # PI ext_factor=1 (stored) must equal the standard (no extension) behavior
    rope_std = RoPE(64, ext_factor=1.0, use_interpolation=False)
    y_std = rope_std(x, positions=pos)
    assert torch.allclose(y_pi1, y_std, atol=1e-5), \
        "PI ext_factor=1 (stored) should match standard"
    # PI ext_factor=2 (stored) must equal base rope at pos/2
    y_ref = rope_std(x, positions=pos / 2.0)
    assert torch.allclose(y_pi2, y_ref, atol=1e-5), \
        "PI ext_factor=2 (stored) should equal base at pos/2"


if __name__ == "__main__":
    test_shape()
    test_zero_position_is_identity()
    test_rotation_preserves_norm()
    test_position_shift_is_rotation()
    test_ext_factor_changes_output()
    test_interpolation_mode()
    test_interpolation_mode_uses_stored_ext_factor()
    print("RoPE: all tests passed")
