"""RMSNorm — root mean square layer normalization.

x_norm = x / sqrt(mean(x^2) + eps) * weight

Shape: (B, S, D) -> (B, S, D). Computed in fp32 for numerical stability,
then cast back to the input dtype.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x * norm).to(x.dtype) * self.weight.to(x.dtype)
