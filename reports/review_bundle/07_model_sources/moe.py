"""Mixture of Experts FFN layer with Top-K softmax gating.

Components (all required by the capstone):
  - Router: Linear(d_model -> n_experts), predicts a score per expert.
  - Top-2 selection: each token is routed to its 2 highest-scoring experts.
  - Softmax gating: the 2 selected scores are softmax-normalized (Switch style),
    so the token's output is a convex combination of the 2 expert outputs.
  - Auxiliary load balancing loss (linear Switch-style, normalized Top-2):
        L_aux = coef * N * sum_i (f_i * P_i)
    where f_i = fraction of (token, slot) pairs routed to expert i
    (normalized to sum to 1: one_hot.sum / (T * top_k)) and
    P_i = mean router probability of expert i.
    This penalizes load imbalance and prevents routing collapse.

Shapes: x (B, S, D) -> (B, S, D); aux is a scalar.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ffn import SwiGLU


class MoELayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_experts = cfg.n_experts
        self.top_k = cfg.top_k
        self.aux_coef = cfg.aux_loss_coef
        self.experts = nn.ModuleList(
            [SwiGLU(cfg.d_model, cfg.expert_intermediate_size) for _ in range(cfg.n_experts)]
        )
        self.router = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        # Running statistics (not part of the learned state)
        self.register_buffer("expert_token_counts", torch.zeros(cfg.n_experts))
        self.register_buffer("total_routed_tokens", torch.zeros(1))
        self.register_buffer("entropy_sum", torch.zeros(1))
        self.register_buffer("entropy_count", torch.zeros(1))

    def forward(self, x: torch.Tensor, track_stats: bool = True):
        B, S, D = x.shape
        h = x.view(-1, D)  # (T, D)
        T = h.shape[0]

        logits = self.router(h)  # (T, E)
        topk_vals, topk_idx = torch.topk(logits, self.top_k, dim=-1)  # (T, k)
        gates = torch.softmax(topk_vals, dim=-1)  # renormalize over selected experts

        # Auxiliary load balancing loss (linear Switch-style, normalized Top-2):
        # f_i is the fraction of (token, slot) pairs routed to expert i,
        # normalized so that sum_i f_i == 1 (divide by T * top_k).
        probs = torch.softmax(logits, dim=-1)  # (T, E)
        one_hot = F.one_hot(topk_idx, self.n_experts).float()  # (T, k, E)
        f = one_hot.sum(1).float().sum(0) / (T * self.top_k)  # (E,), sums to 1
        P = probs.mean(0)  # (E,)
        aux = self.aux_coef * self.n_experts * (f * P).sum()

        # Expert computation: each expert sees only its assigned tokens
        out = torch.zeros_like(h)
        for e in range(self.n_experts):
            sel = (topk_idx == e)
            rows = sel.nonzero(as_tuple=True)
            if rows[0].numel() > 0:
                w = gates[rows[0], rows[1]]  # (n_e,)
                out.index_add_(0, rows[0], self.experts[e](h[rows[0]]) * w.unsqueeze(1))

        if track_stats:
            with torch.no_grad():
                self.expert_token_counts.add_(one_hot.sum(1).float().sum(0))
                self.total_routed_tokens.add_(T)
                # Mean per-token entropy of the FULL router distribution (nats).
                # Uniform routing -> log(n_experts); collapse -> ~0.
                ent = -(probs * (probs + 1e-8).log()).sum(-1).mean()
                self.entropy_sum += ent
                self.entropy_count += 1

        return out.view(B, S, D), aux

    @torch.no_grad()
    def utilization(self) -> torch.Tensor:
        """Fraction of routed tokens handled by each expert (sums to 1)."""
        return self.expert_token_counts / self.expert_token_counts.sum().clamp(min=1.0)

    @torch.no_grad()
    def routing_entropy(self) -> torch.Tensor:
        """Mean per-token entropy of the full router distribution (nats).
        Max = log(n_experts) (uniform); ~0 indicates routing collapse."""
        return self.entropy_sum / self.entropy_count.clamp(min=1.0)

    @torch.no_grad()
    def imbalance(self) -> torch.Tensor:
        """max(utilization) - min(utilization) in [0, 1]. 0 = balanced, 1 = collapsed."""
        u = self.utilization()
        return u.max() - u.min()

    @torch.no_grad()
    def reset_stats(self) -> None:
        """Reset running statistics (call after resume or between experiments)."""
        self.expert_token_counts.zero_()
        self.total_routed_tokens.zero_()
        self.entropy_sum.zero_()
        self.entropy_count.zero_()
