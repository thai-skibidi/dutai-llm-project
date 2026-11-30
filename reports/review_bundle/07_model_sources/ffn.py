"""SwiGLU feed-forward network.

FFN(x) = down( silu(gate(x)) * up(x) )

Three Linear layers (no bias), each d_model -> intermediate -> d_model.
Param count: 3 * d_model * intermediate.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, intermediate: int):
        super().__init__()
        self.gate = nn.Linear(d_model, intermediate, bias=False)
        self.up = nn.Linear(d_model, intermediate, bias=False)
        self.down = nn.Linear(intermediate, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))
