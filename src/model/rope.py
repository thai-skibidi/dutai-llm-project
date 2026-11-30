"""RoPE — Rotary Position Embedding.

Rotates the query/key head vectors by an angle that depends on the position:
for each frequency band i, angle = position / theta^i.

Two context-extension techniques (ext_factor > 1):
  1. Base-frequency scaling (default): theta' = theta * ext_factor.
     Low-frequency bands rotate more slowly, so the same context length
     covers a larger position range.
  2. Position interpolation (PI): positions are divided by ext_factor
     before computing angles (compresses the position axis).

Shape: x (B, H, S, D) -> (B, H, S, D).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class RoPE(nn.Module):
    def __init__(
        self,
        head_dim: int,
        theta: float = 10000.0,
        ext_factor: float = 1.0,
        use_interpolation: bool = False,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.use_interpolation = use_interpolation
        self.ext_factor = ext_factor  # stored so forward() can apply PI
        if use_interpolation:
            self.theta = theta
        else:
            self.theta = theta * ext_factor
        half = head_dim // 2
        inv_freq = 1.0 / (self.theta ** (torch.arange(0, half, dtype=torch.float32) / half))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply(self, fn):
        """Apply `fn` (a device move or a dtype cast) to all buffers, keeping
        the `inv_freq` buffer in FP32 with its ORIGINAL values.

        `module.to(dtype=torch.bfloat16)` / `module.bfloat16()` cast every
        floating-point buffer, which would QUANTIZE `inv_freq` to BF16 and
        permanently lose precision (a later `.to(float32)` restores the dtype
        only — the quantized values are gone). So the original FP32 values are
        saved before `fn` is applied and restored afterwards (on the buffer's
        new device, so device moves still work).
        """
        saved = self.inv_freq.detach().clone()  # original FP32 values
        super()._apply(fn)
        self.inv_freq = saved.to(device=self.inv_freq.device, dtype=torch.float32)
        return self

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor | None = None,
        ext_factor: float | None = None,
    ) -> torch.Tensor:
        # x: (B, H, S, D); positions: absolute position indices (S,)
        B, H, S, D = x.shape
        if positions is None:
            positions = torch.arange(S, device=x.device, dtype=torch.float32)
        positions = positions.to(torch.float32)  # ensure FP32 positions
        # Use the stored ext_factor (set at init from the config) unless an
        # explicit override is passed. This makes position interpolation
        # actually take effect (previously ext_factor was not stored, so the
        # default 1.0 made PI a no-op).
        ef = self.ext_factor if ext_factor is None else ext_factor
        if self.use_interpolation and ef > 1.0:
            positions = positions / ef
        # Compute inv_freq, freqs, cos, sin in FP32 (even if the model has been
        # converted to BF16 via .to(dtype=torch.bfloat16), which would otherwise
        # cast the inv_freq buffer to BF16 and reduce RoPE precision).
        inv_freq = self.inv_freq.to(torch.float32)
        freqs = torch.outer(positions, inv_freq)  # (S, D/2), FP32
        cos = freqs.cos().view(1, 1, S, D // 2)  # FP32
        sin = freqs.sin().view(1, 1, S, D // 2)  # FP32
        x1, x2 = x[..., : D // 2], x[..., D // 2:]
        # Rotation: [x1, x2] -> [x1*cos - x2*sin, x2*cos + x1*sin]. The
        # multiplication promotes to FP32 (cos/sin are FP32); cast the result
        # back to the input dtype.
        out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
        return out.to(x.dtype)
