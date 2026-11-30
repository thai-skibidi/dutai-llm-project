"""Pre-norm decoder block: x = x + Attn(RMSNorm(x)); x = x + FFN(RMSNorm(x)).

FFN is a dense SwiGLU or a MoE layer depending on the config.
Returns (output, aux_loss) where aux_loss is 0 for dense blocks.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .attention import CausalAttention
from .ffn import SwiGLU
from .moe import MoELayer
from .rmsnorm import RMSNorm


class DecoderBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = CausalAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model)
        if cfg.is_moe:
            self.ffn = MoELayer(cfg)
        else:
            self.ffn = SwiGLU(cfg.d_model, cfg.intermediate_size)

    def forward(self, x, kv_cache=None, start_pos: int = 0, track_stats: bool = True):
        h = self.attn(self.attn_norm(x), kv_cache=kv_cache, start_pos=start_pos)
        x = x + h
        if self.cfg.is_moe:
            ffn_out, aux = self.ffn(self.ffn_norm(x), track_stats=track_stats)
        else:
            ffn_out = self.ffn(self.ffn_norm(x))
            aux = x.new_zeros(())
        return x + ffn_out, aux
