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

    def update(self, k_new: torch.Tensor, v_new: torch.Tensor,
              start_pos: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Append new K/V (B, H, S, D) and return the full cached K/V (B, H, pos, D).

        If `start_pos` is provided it must equal the current cache position;
        the check happens BEFORE any modification, so a mismatch leaves the
        cache untouched.
        """
        self._validate(k_new, v_new)
        if start_pos is not None and start_pos != self.pos:
            raise ValueError(
                f"start_pos mismatch: start_pos={start_pos} but cache.pos={self.pos}; "
                f"refusing to append (cache left unmodified)"
            )
        S = k_new.shape[2]
        if self.pos + S > self.max_len:
            raise RuntimeError(
                f"KV cache overflow: appending {S} tokens at pos {self.pos} would exceed "
                f"max_len {self.max_len} (pos + S = {self.pos + S})"
            )
        self.k[:, :, self.pos : self.pos + S] = k_new
        self.v[:, :, self.pos : self.pos + S] = v_new
        self.pos += S
        return self.k[:, :, : self.pos], self.v[:, :, : self.pos]

    def _validate(self, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        """Validate the new K/V against the cache's expected shape/device/dtype.

        Raises a clear error pointing to the exact issue (shape, batch, heads,
        head dim, device, or dtype mismatch).
        """
        if k_new.shape != v_new.shape:
            raise ValueError(
                f"K and V shape mismatch: k_new {tuple(k_new.shape)} vs v_new {tuple(v_new.shape)}"
            )
        if k_new.ndim != 4:
            raise ValueError(
                f"K/V must be 4-D (B, H, S, D), got {k_new.ndim}-D {tuple(k_new.shape)}"
            )
        B, H, S, D = k_new.shape
        if B != self.k.shape[0]:
            raise ValueError(f"Batch size mismatch: k_new {B} vs cache {self.k.shape[0]}")
        if H != self.k.shape[1]:
            raise ValueError(f"KV heads mismatch: k_new {H} vs cache {self.k.shape[1]}")
        if D != self.k.shape[3]:
            raise ValueError(f"Head dim mismatch: k_new {D} vs cache {self.k.shape[3]}")
        if k_new.device != self.k.device:
            raise ValueError(f"Device mismatch: k_new {k_new.device} vs cache {self.k.device}")
        if v_new.device != self.k.device:
            raise ValueError(f"Device mismatch: v_new {v_new.device} vs cache {self.k.device}")
        if k_new.dtype != self.k.dtype:
            raise ValueError(f"Dtype mismatch: k_new {k_new.dtype} vs cache {self.k.dtype}")
        if v_new.dtype != self.k.dtype:
            raise ValueError(f"Dtype mismatch: v_new {v_new.dtype} vs cache {self.k.dtype}")

    def reset(self) -> None:
        self.pos = 0

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return (self.k.shape[0], self.k.shape[1], self.pos, self.k.shape[3])
