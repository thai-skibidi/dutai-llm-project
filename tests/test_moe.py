"""Unit tests for the MoE layer (router, top-2 gating, auxiliary loss)."""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F

from src.config import ModelConfig
from src.model.moe import MoELayer
from src.model.model import MiniLLM


def make_cfg(n_experts=4):
    return ModelConfig(
        d_model=64, n_layers=1, n_heads=4, n_kv_heads=2, head_dim=16,
        intermediate_size=128, vocab_size=100, max_context=64,
        n_experts=n_experts, expert_intermediate_size=64, top_k=2, aux_loss_coef=0.01,
    )


def test_shape_and_aux():
    torch.manual_seed(0)
    layer = MoELayer(make_cfg(4))
    x = torch.randn(2, 5, 64)
    y, aux = layer(x)
    assert y.shape == (2, 5, 64)
    assert aux.item() > 0
    assert torch.isfinite(aux)


def test_top2_selection():
    # Each token must use exactly 2 experts; output = weighted sum of the 2 expert outputs.
    torch.manual_seed(0)
    layer = MoELayer(make_cfg(4))
    x = torch.randn(1, 3, 64)
    y, _ = layer(x)
    h = x.view(-1, 64)
    logits = layer.router(h)
    topk_vals, topk_idx = torch.topk(logits, 2, dim=-1)
    gates = torch.softmax(topk_vals, dim=-1)
    # manual combination
    ref = torch.zeros_like(h)
    for t in range(h.shape[0]):
        for k in range(2):
            e = topk_idx[t, k].item()
            ref[t] += gates[t, k] * layer.experts[e](h[t].unsqueeze(0)).squeeze(0)
    assert torch.allclose(y.view(-1, 64), ref, atol=1e-4)


def test_gates_sum_to_one():
    torch.manual_seed(0)
    layer = MoELayer(make_cfg(4))
    x = torch.randn(2, 5, 64)
    h = x.view(-1, 64)
    logits = layer.router(h)
    topk_vals, _ = torch.topk(logits, 2, dim=-1)
    gates = torch.softmax(topk_vals, dim=-1)
    assert torch.allclose(gates.sum(-1), torch.ones(gates.shape[0]), atol=1e-5)


def test_aux_loss_matches_formula():
    # Verify L = coef * N * sum_i (f_i * P_i) (LINEAR, normalized f)
    # where f sums to 1 (divide by T * top_k).
    torch.manual_seed(0)
    layer = MoELayer(make_cfg(4))
    with torch.no_grad():
        layer.router.weight.zero_()  # uniform probabilities
    x = torch.randn(1, 64, 64)
    _, aux = layer(x)
    h = x.view(-1, 64)
    logits = layer.router(h)
    topk_vals, topk_idx = torch.topk(logits, 2, dim=-1)
    probs = torch.softmax(logits, dim=-1)
    one_hot = torch.nn.functional.one_hot(topk_idx, 4).float()
    f = one_hot.sum(1).float().sum(0) / (h.shape[0] * 2)  # normalized: sums to 1
    P = probs.mean(0)
    expected = 0.01 * 4 * (f * P).sum()
    assert abs(aux.item() - expected.item()) < 1e-5, f"{aux.item()} vs {expected.item()}"


def test_utilization_tracking():
    torch.manual_seed(0)
    layer = MoELayer(make_cfg(4))
    x = torch.randn(2, 10, 64)
    layer(x)
    layer(x)
    util = layer.utilization()
    assert util.shape == (4,)
    assert abs(util.sum().item() - 1.0) < 1e-5
    # counts should sum to 2 batches * 20 tokens * top2 = 80
    assert layer.expert_token_counts.sum().item() == 80


def test_gradient_flow():
    torch.manual_seed(0)
    layer = MoELayer(make_cfg(4))
    x = torch.randn(2, 5, 64, requires_grad=True)
    y, aux = layer(x)
    (y.sum() + aux).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert layer.router.weight.grad is not None


def test_no_collapse_detection_possible():
    # A degenerate router (one expert dominates) should show in utilization.
    torch.manual_seed(0)
    layer = MoELayer(make_cfg(4))
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.router.weight[0].fill_(10.0)  # expert 0 always wins
    x = torch.ones(1, 32, 64)  # positive input -> expert 0 logit = 10*64 = 640 > 0 = others
    layer(x)
    util = layer.utilization()
    # With top-2, a dominant expert wins at most ONE slot per token -> max 50%.
    # Collapse signal: expert 0 takes all first slots, distribution far from uniform.
    assert abs(util[0].item() - 0.5) < 1e-6, f"expected expert 0 at 50% (max for top-2), got {util.tolist()}"
    assert util.max().item() > 1.5 * (1.0 / 4), "distribution should be far from uniform (collapse signal)"


def test_stats_not_double_updated_with_checkpointing():
    """With grad_checkpointing=True, the MoE stat buffers must update at most
    ONCE per forward (the backward recomputation must not re-run the stat
    branch). track_stats=False -> 0 updates; track_stats=True -> exactly 1."""
    torch.manual_seed(0)
    mc = ModelConfig(
        d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16,
        intermediate_size=128, vocab_size=128, max_context=64,
        n_experts=4, expert_intermediate_size=64, top_k=2, aux_loss_coef=0.01,
    )
    m = MiniLLM(mc)
    m.train()
    x = torch.randint(0, 128, (2, 16))
    ffn = m.blocks[0].ffn

    # grad_checkpointing=True, track_stats=False -> stats must NOT update,
    # even with the backward recomputation
    m.grad_checkpointing = True
    m.zero_grad()
    logits, _ = m(x, track_stats=False)
    logits.sum().backward()  # forces the checkpoint recomputation
    assert ffn.expert_token_counts.sum().item() == 0.0, \
        f"stats updated during checkpointed forward (track_stats=False): {ffn.expert_token_counts.tolist()}"

    # grad_checkpointing=True, track_stats=True -> stats update exactly once
    ffn.reset_stats()
    m.zero_grad()
    logits, _ = m(x, track_stats=True)
    logits.sum().backward()
    s = ffn.expert_token_counts.sum().item()
    expected = 2 * 16 * 2  # batch 2, seq 16, top_k 2
    assert s == expected, f"stats should update once: got {s}, expected {expected}"

    # output and gradients equivalent with checkpointing on/off (track_stats=False)
    m.zero_grad()
    m.grad_checkpointing = False
    logits_off, _ = m(x, track_stats=False)
    logits_off.sum().backward()
    grad_off = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    out_off = logits_off.detach().clone()
    m.zero_grad()
    m.grad_checkpointing = True
    logits_on, _ = m(x, track_stats=False)
    logits_on.sum().backward()
    grad_on = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    out_on = logits_on.detach().clone()
    assert torch.allclose(out_off, out_on, atol=1e-4), "output mismatch with checkpointing"
    for n in grad_off:
        assert torch.allclose(grad_off[n], grad_on[n], atol=1e-4), f"grad mismatch: {n}"


if __name__ == "__main__":
    test_shape_and_aux()
    test_top2_selection()
    test_gates_sum_to_one()
    test_aux_loss_matches_formula()
    test_utilization_tracking()
    test_gradient_flow()
    test_no_collapse_detection_possible()
    test_stats_not_double_updated_with_checkpointing()
    print("MoE: all tests passed")
