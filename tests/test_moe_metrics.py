"""MoE metrics tests — CPU-only (routing entropy, load imbalance, reset)."""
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


def test_entropy_bounds():
    torch.manual_seed(0)
    layer = MoELayer(make_cfg(4))
    x = torch.randn(2, 10, 64)
    layer(x)
    layer(x)
    ent = layer.routing_entropy().item()
    assert 0.0 <= ent <= math.log(4) + 1e-4, f"entropy {ent} out of [0, ln4]"


def test_entropy_zero_on_fresh_layer():
    layer = MoELayer(make_cfg(4))
    assert layer.routing_entropy().item() == 0.0  # no data yet


def test_imbalance_bounds():
    torch.manual_seed(0)
    layer = MoELayer(make_cfg(4))
    x = torch.randn(2, 10, 64)
    layer(x)
    imb = layer.imbalance().item()
    assert 0.0 <= imb <= 1.0 + 1e-6


def test_imbalance_high_on_degenerate_router():
    torch.manual_seed(0)
    layer = MoELayer(make_cfg(4))
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.router.weight[0].fill_(10.0)  # expert 0 always wins a slot
    x = torch.ones(1, 32, 64)
    layer(x)
    util = layer.utilization()
    assert util[0].item() > 0.4  # expert 0 dominates
    assert layer.imbalance().item() > 0.3


def test_reset_stats():
    torch.manual_seed(0)
    layer = MoELayer(make_cfg(4))
    x = torch.randn(2, 10, 64)
    layer(x)
    assert layer.total_routed_tokens.item() == 20
    layer.reset_stats()
    assert layer.total_routed_tokens.item() == 0
    assert layer.expert_token_counts.sum().item() == 0
    assert layer.routing_entropy().item() == 0.0


def test_stats_in_state_dict():
    """New running-stat buffers must be part of the module state (so they
    are saved/restored with checkpoints)."""
    torch.manual_seed(0)
    layer = MoELayer(make_cfg(4))
    x = torch.randn(2, 10, 64)
    layer(x)
    sd = layer.state_dict()
    for k in ("expert_token_counts", "total_routed_tokens",
              "entropy_sum", "entropy_count"):
        assert k in sd, f"missing buffer {k} in state_dict"
    # reload into a fresh layer
    layer2 = MoELayer(make_cfg(4))
    layer2.load_state_dict(sd)
    assert torch.equal(layer2.expert_token_counts, layer.expert_token_counts)
    assert abs(layer2.routing_entropy().item() - layer.routing_entropy().item()) < 1e-6


if __name__ == "__main__":
    test_entropy_bounds()
    test_entropy_zero_on_fresh_layer()
    test_imbalance_bounds()
    test_imbalance_high_on_degenerate_router()
    test_reset_stats()
    test_stats_in_state_dict()
    print("moe metrics: all tests passed")
