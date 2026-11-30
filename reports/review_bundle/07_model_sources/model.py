"""MiniLLM — decoder-only Transformer built from scratch (torch.nn.Module).

Architecture (per layer): RMSNorm -> Causal GQA Attention (RoPE) -> residual;
RMSNorm -> SwiGLU FFN or MoE FFN -> residual. Final RMSNorm -> LM head.

forward(input_ids) -> (logits (B, S, V), aux_loss scalar)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.utils.checkpoint

from ..config import ModelConfig
from .block import DecoderBlock
from .rmsnorm import RMSNorm


class MiniLLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([DecoderBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.embed.weight
        self.grad_checkpointing = False
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor, kv_cache=None, start_pos: int = 0, track_stats: bool = True):
        h = self.embed(input_ids)
        aux = h.new_zeros(())
        use_ckpt = (
            self.grad_checkpointing
            and self.training
            and kv_cache is None
            and not track_stats  # stats buffers must update outside the checkpoint
        )
        for i, block in enumerate(self.blocks):
            if use_ckpt:
                # Pass track_stats explicitly so the backward recomputation does
                # NOT re-run the MoE stat-buffer update (use_ckpt is only True
                # when track_stats=False, so stats must not update here).
                h, a = torch.utils.checkpoint.checkpoint(
                    lambda b=block, h=h: b(h, track_stats=track_stats), use_reentrant=False
                )
            else:
                h, a = block(h, kv_cache=kv_cache[i] if kv_cache is not None else None,
                           start_pos=start_pos, track_stats=track_stats)
            aux = aux + a
        h = self.norm(h)
        logits = self.lm_head(h)
        return logits, aux

    @torch.no_grad()
    def compute_val_loss(self, dataloader, device: torch.device, precision: str = "fp32"):
        """Mean cross-entropy loss over a validation dataloader."""
        self.eval()
        dtype_map = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
        total, n = 0.0, 0
        with torch.no_grad():
            for input_ids, targets in dataloader:
                input_ids = input_ids.to(device)
                targets = targets.to(device)
                if precision in ("bf16", "fp16"):
                    with torch.autocast("cuda", dtype=dtype_map[precision]):
                        logits, aux = self(input_ids, track_stats=False)
                else:
                    logits, aux = self(input_ids, track_stats=False)
                # targets are already shifted by 1 -> use FULL logits
                assert logits.shape[:2] == targets.shape, (
                    f"shape mismatch: logits {tuple(logits.shape)} vs targets {tuple(targets.shape)}"
                )
                loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, self.cfg.vocab_size), targets.reshape(-1)
                )
                total += loss.item() * input_ids.shape[0]
                n += input_ids.shape[0]
        self.train()
        return total / max(1, n)
