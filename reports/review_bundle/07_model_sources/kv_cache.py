"""Dynamic KV cache for autoregressive generation.

A KVCache stores keys and values as pre-allocated (B, H, max_len, D) tensors
and tracks the current position. Each call to update() appends the new K/V
slice and returns the full cached K/V up to the current position.

This is the "dynamic tensor" structure required by the capstone: the cache
grows along the sequence axis (up to max_len) and is reset between requests.
"""
from __future__ import annotations

import torch


class KVCache:
    def __init__(
        self,
        batch_size: int,
        n_kv_heads: int,
        head_dim: int,
        max_len: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ):
        self.k = torch.zeros(batch_size, n_kv_heads, max_len, head_dim, device=device, dtype=dtype)
        self.v = torch.zeros(batch_size, n_kv_heads, max_len, head_dim, device=device, dtype=dtype)
        self.pos = 0
        self.max_len = max_len

    def update(self, k_new: torch.Tensor, v_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Append new K/V (B, H, S, D) and return the full cached K/V (B, H, pos, D)."""
        S = k_new.shape[2]
        if self.pos + S > self.max_len:
            raise RuntimeError(f"KV cache overflow: {self.pos + S} > {self.max_len}")
        self.k[:, :, self.pos : self.pos + S] = k_new
        self.v[:, :, self.pos : self.pos + S] = v_new
        self.pos += S
        return self.k[:, :, : self.pos], self.v[:, :, : self.pos]

    def reset(self) -> None:
        self.pos = 0

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return (self.k.shape[0], self.k.shape[1], self.pos, self.k.shape[3])
