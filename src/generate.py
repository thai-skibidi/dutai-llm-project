"""Inference engine — autoregressive generation with or without KV cache.

Two modes (required by the capstone):
  - use_cache=True : prefill the prompt once, then decode using the KV cache
    (only the new token's K/V is computed per step).
  - use_cache=False: every step recomputes attention over the full sequence.

Supports greedy, temperature, top-k and top-p sampling, and early stop on EOS.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .kv_cache import KVCache


class InferenceEngine:
    def __init__(self, model: nn.Module, device: torch.device, dtype: torch.dtype | None = None):
        self.model = model
        self.device = device
        # Default the cache dtype to the model's dtype (avoid a silent FP32 cache
        # when the model is BF16). If explicitly provided, use it as-is.
        if dtype is None:
            dtype = next(model.parameters()).dtype
        self.dtype = dtype
        self.cfg = model.cfg

    def _validate_sampling(self, temperature, top_k, top_p) -> None:
        """Validate the sampling parameters (clear errors on invalid values)."""
        if temperature is not None and (temperature <= 0 or not torch.isfinite(temperature)):
            raise ValueError(f"temperature must be > 0 and finite, got {temperature}")
        if top_k is not None and (top_k <= 0 or top_k > self.cfg.vocab_size):
            raise ValueError(f"top_k must be in (0, vocab_size={self.cfg.vocab_size}], got {top_k}")
        if top_p is not None and not (0 < top_p < 1):
            raise ValueError(f"top_p must be in (0, 1), got {top_p}")

    @torch.no_grad()
    def _sample(self, logits: torch.Tensor, temperature: float | None, top_k: int | None, top_p: float | None) -> torch.Tensor:
        logits = logits[0]  # (V,)
        if temperature is None:
            return logits.argmax().view(1)  # greedy
        logits = logits / temperature
        if top_k is not None and top_k > 0:
            k = min(top_k, logits.shape[0])
            cut = torch.topk(logits, k).values[-1]
            logits = torch.where(logits < cut, torch.full_like(logits, float("-inf")), logits)
        if top_p is not None and 0 < top_p < 1:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True)
            cum = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
            remove = cum > top_p
            remove[1:] = remove[:-1].clone()
            remove[0] = False
            logits[sorted_idx[remove]] = float("-inf")
        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1).to(self.device)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        use_cache: bool = True,
        eos_id: int | None = None,
    ) -> torch.Tensor:
        """Generate tokens. prompt_ids: (1, L). Returns (1, L + n_generated)."""
        # Validate inputs (clear errors on invalid values).
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
        if prompt_ids is None or prompt_ids.numel() == 0:
            raise ValueError("prompt_ids must be a non-empty tensor")
        if prompt_ids.ndim != 2:
            raise ValueError(f"prompt_ids must be 2-D (1, L), got {prompt_ids.ndim}-D")
        self._validate_sampling(temperature, top_k, top_p)
        # max_new_tokens=0: return the prompt immediately (no forward, no sampling).
        if max_new_tokens == 0:
            return prompt_ids
        if use_cache:
            caches = [
                KVCache(1, self.cfg.n_kv_heads, self.cfg.head_dim,
                        prompt_ids.shape[1] + max_new_tokens, self.device, self.dtype)
                for _ in range(self.cfg.n_layers)
            ]
        else:
            caches = None

        seq = prompt_ids
        logits, _ = self.model(seq, kv_cache=caches, start_pos=0)
        next_id = self._sample(logits[:, -1, :], temperature, top_k, top_p)
        generated = [next_id]

        for step in range(max_new_tokens - 1):
            if eos_id is not None and int(next_id.item()) == eos_id:
                break
            if use_cache:
                pos = prompt_ids.shape[1] + step
                logits, _ = self.model(next_id.unsqueeze(0), kv_cache=caches, start_pos=pos)
            else:
                seq = torch.cat([seq, next_id.unsqueeze(0)], dim=1)
                logits, _ = self.model(seq)
            next_id = self._sample(logits[:, -1, :], temperature, top_k, top_p)
            generated.append(next_id)

        new_ids = torch.stack(generated).view(1, -1)  # (1, n)
        return torch.cat([prompt_ids, new_ids], dim=1)
