"""Causal Self-Attention with GQA and optional KV cache.

GQA mapping: n_heads=12 query heads, n_kv_heads=4 KV heads.
Query head h uses KV head h // (n_heads // n_kv_heads).

Shapes (B=batch, S=seq len, D=d_model, H=n_heads, HK=n_kv_heads, HD=head_dim):
  x: (B, S, D)
  q: (B, H, S, HD)
  k, v: (B, HK, S, HD) -> repeated to (B, H, S, HK*HD) for the matmul
  output: (B, S, D)

KV cache: the attention module only *uses* a cache object; the cache
itself lives in src/kv_cache.py (dynamic tensor storage).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope import RoPE


class CausalAttention(nn.Module):
    def __init__(self, cfg, backend: str = "sdpa"):
        super().__init__()
        if backend not in ("sdpa", "manual"):
            raise ValueError(f"attention backend must be 'sdpa' or 'manual', got {backend!r}")
        self.backend = backend  # "sdpa" (default) or "manual" (reference)
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=False)
        self.rope = RoPE(
            cfg.head_dim,
            theta=cfg.rope_theta,
            ext_factor=cfg.rope_ext_factor,
            use_interpolation=cfg.rope_interpolation,
        )
        self.scale = 1.0 / (cfg.head_dim ** 0.5)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache=None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        B, S, _ = x.shape
        q = self.q_proj(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)

        pos = torch.arange(start_pos, start_pos + S, device=x.device, dtype=torch.float32)
        q = self.rope(q, positions=pos)
        k = self.rope(k, positions=pos)
        # RoPE produces float32 output (cos/sin are float32). Cast q/k back to
        # the input dtype (e.g. bfloat16) to match v (which does not go through
        # RoPE) and to satisfy the EFFICIENT backend's dtype requirement.
        if q.dtype != v.dtype:
            q = q.to(v.dtype)
            k = k.to(v.dtype)

        if kv_cache is not None:
            k, v = kv_cache.update(k, v, start_pos=start_pos)

        # GQA: expand the 4 KV heads to 12 (matching the 12 query heads) via
        # repeat_interleave. This is a physical copy, but the KV heads are small
        # (4 x S x head_dim), so the overhead is negligible.
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        Lk = k.shape[2]
        # Causal mask: query at absolute position (start_pos + i) may attend to
        # keys j <= start_pos + i. For the no-cache case (start_pos=0) this is
        # the standard causal mask (j <= i); for the cache case (start_pos>0)
        # it is the offset causal mask (j <= start_pos + i).
        qi = torch.arange(start_pos, start_pos + S, device=x.device)
        kj = torch.arange(Lk, device=x.device)
        mask = kj[None, :] > qi[:, None]  # (S, Lk), True = masked

        if self.backend == "sdpa":
            # SDPA (default) with an explicit causal attn_mask (works for both
            # the standard and offset causal masks). PyTorch selects the
            # appropriate backend (flash / mem-efficient / math) for the device
            # and dtype; we do NOT hardcode a specific sub-backend. The mask
            # convention: True = allowed to attend, so negate the masked mask.
            attn_mask = ~mask  # (S, Lk), True = allowed
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        else:
            # Manual (reference) attention: explicit matmul + causal mask +
            # softmax. Materializes the full (S x Lk) attention matrix.
            attn = torch.matmul(q, k.transpose(2, 3)) * self.scale
            attn = attn.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
            attn = attn.softmax(dim=-1)
            out = torch.matmul(attn, v)  # (B, H, S, HD)
        out = out.transpose(1, 2).reshape(B, S, self.n_heads * self.head_dim)
        return self.o_proj(out)
