"""MoE auxiliary loss tests — CPU-only.

Covers: aux loss has a gradient path to the router, and the normalized Top-2
aux loss is lower (better balanced) when routing is spread evenly vs
concentrated on a subset of experts.
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import ModelConfig
from src.model.moe import MoELayer


def make_cfg(n_experts=4):
    return ModelConfig(
        d_model=64, n_layers=1, n_heads=4, n_kv_heads=2, head_dim=16,
        intermediate_size=128, vocab_size=100, max_context=64,
        n_experts=n_experts, expert_intermediate_size=64, top_k=2, aux_loss_coef=0.01,
    )


def test_aux_gradient_reaches_router():
    """The aux loss must backpropagate to the router weights."""
    torch.manual_seed(0)
    layer = MoELayer(make_cfg(4))
    x = torch.randn(2, 8, 64, requires_grad=True)
    y, aux = layer(x)
    assert aux.item() > 0
    (y.sum() + aux).backward()
    assert layer.router.weight.grad is not None, "no gradient to router"
    assert torch.isfinite(layer.router.weight.grad).all(), "non-finite router grad"
    # expert gradients also flow (output path)
    assert layer.experts[0].gate.weight.grad is not None
    assert torch.isfinite(layer.experts[0].gate.weight.grad).all()


def test_aux_lower_when_routing_balanced():
    """A router concentrated on 2 experts (f and P both concentrated) must
    have a HIGHER aux loss than a router with uniform P (even spread).
    Linear formula: aux = coef * E * sum(f_i P_i).
    - degenerate: P ~ [0.5,0.5,0,0], f = [0.5,0.5,0,0] -> sum fP ~ 0.5
    - balanced:   P = [0.25]*4,      f = [0.5,0.5,0,0] -> sum fP = 0.25
    ratio ~ 0.5/0.25 = 2"""
    x = torch.ones(1, 32, 64)  # positive input

    # degenerate: experts 0,1 strongly preferred
    torch.manual_seed(0)
    layer_deg = MoELayer(make_cfg(4))
    with torch.no_grad():
        layer_deg.router.weight.zero_()
        layer_deg.router.weight[0].fill_(10.0)
        layer_deg.router.weight[1].fill_(10.0)
        layer_deg.router.weight[2:].fill_(-10.0)
    _, aux_deg = layer_deg(x)

    # balanced: uniform router (zero weights)
    torch.manual_seed(0)
    layer_bal = MoELayer(make_cfg(4))
    with torch.no_grad():
        layer_bal.router.weight.zero_()
    _, aux_bal = layer_bal(x)

    assert aux_deg.item() > 1.5 * aux_bal.item(), \
        f"degenerate aux {aux_deg.item()} should be > 1.5x balanced {aux_bal.item()}"
    # sanity: values match the hand-computed LINEAR normalized formula
    assert abs(aux_deg.item() - 0.01 * 4 * 0.5) < 1e-4, aux_deg.item()
    assert abs(aux_bal.item() - 0.01 * 4 * 0.25) < 1e-4, aux_bal.item()


def test_aux_f_normalized_sums_to_one():
    """With the normalized formula, f sums to 1 (not top_k)."""
    torch.manual_seed(0)
    layer = MoELayer(make_cfg(4))
    with torch.no_grad():
        layer.router.weight.zero_()
    x = torch.randn(1, 32, 64)
    # uniform P: sum f_i P_i = sum (f_i/4) = (1/4) * sum(f_i) = 1/4 if sum f = 1
    _, aux = layer(x)
    # linear formula: aux = 0.01 * 4 * 0.25 = 0.01 exactly for uniform P
    assert abs(aux.item() - 0.01 * 4 * 0.25) < 1e-5, aux.item()


if __name__ == "__main__":
    test_aux_gradient_reaches_router()
    test_aux_lower_when_routing_balanced()
    test_aux_f_normalized_sums_to_one()
    print("moe aux: all tests passed")
