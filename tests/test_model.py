"""Unit tests for the full MiniLLM model (dense + MoE)."""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from src.config import ModelConfig
from src.model.model import MiniLLM


def make_cfg(**kw):
    base = dict(
        d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16,
        intermediate_size=128, vocab_size=200, max_context=64, rope_theta=10000.0,
        n_experts=0, expert_intermediate_size=64, top_k=2, aux_loss_coef=0.01,
    )
    base.update(kw)
    return ModelConfig(**base)


def test_forward_shape():
    torch.manual_seed(0)
    model = MiniLLM(make_cfg())
    x = torch.randint(0, 200, (2, 10))
    logits, aux = model(x)
    assert logits.shape == (2, 10, 200)
    assert aux.item() == 0.0  # dense -> no aux loss


def test_param_count_matches_formula():
    cfg = make_cfg()
    model = MiniLLM(cfg)
    actual = sum(p.numel() for p in model.parameters())
    # careful: tied weights are counted once
    total, active = cfg.count_params()
    assert actual == total, f"actual {actual} vs formula {total}"


def test_moe_param_count():
    cfg = make_cfg(n_experts=4)
    model = MiniLLM(cfg)
    actual = sum(p.numel() for p in model.parameters())
    total, active = cfg.count_params()
    assert actual == total, f"actual {actual} vs formula {total}"
    # active < total for MoE
    assert active < total


def test_loss_finite_and_backward():
    torch.manual_seed(0)
    model = MiniLLM(make_cfg())
    x = torch.randint(0, 200, (2, 10))
    logits, aux = model(x)
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, 200), x[:, 1:].reshape(-1)
    )
    assert torch.isfinite(loss)
    loss.backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), "non-finite gradient"


def test_moe_aux_included():
    torch.manual_seed(0)
    model = MiniLLM(make_cfg(n_experts=4))
    x = torch.randint(0, 200, (2, 10))
    logits, aux = model(x)
    assert aux.item() > 0
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, 200), x[:, 1:].reshape(-1)
    ) + aux
    loss.backward()
    assert torch.isfinite(loss)


def test_loss_alignment_causal():
    """Verify causal next-token alignment: logits[t] must pair with token t+1.

    The dataset pattern (pre-shifted targets, FULL logits) must equal the
    manual per-position pairing of logits[t] with block[t+1] for ALL t.
    This catches off-by-one bugs like logits[:, :-1] vs full-length targets.
    """
    torch.manual_seed(0)
    model = MiniLLM(make_cfg())
    model.eval()
    S = 10
    block = torch.randint(0, 200, (2, S + 1))
    with torch.no_grad():
        logits, _ = model(block[:, :-1])  # input (2, S) -> logits (2, S, V)
    tgt = block[:, 1:]  # pre-shifted target (2, S)
    # shape check: full logits = B*S rows, targets = B*S elements
    assert logits.shape[:2] == tgt.shape, f"shape mismatch {logits.shape} vs {tgt.shape}"
    assert logits.reshape(-1, 200).shape[0] == 2 * S
    # loss with full logits + pre-shifted targets (what pilot/train use)
    loss_full = torch.nn.functional.cross_entropy(logits.reshape(-1, 200), tgt.reshape(-1))
    # manual per-position pairing: logits[b, t] vs block[b, t+1] for all t
    manual = torch.zeros(1)
    for b in range(2):
        for pos in range(S):
            manual += torch.nn.functional.cross_entropy(
                logits[b, pos].unsqueeze(0), block[b, pos + 1].unsqueeze(0)
            )
    manual /= (2 * S)
    assert torch.allclose(loss_full, manual, atol=1e-5), (
        f"alignment broken: {loss_full.item()} vs manual {manual.item()}"
    )


def test_gradient_checkpointing_matches():
    torch.manual_seed(0)
    cfg = make_cfg()
    m1 = MiniLLM(cfg)
    m2 = MiniLLM(cfg)
    m2.load_state_dict(m1.state_dict())
    m2.grad_checkpointing = True
    x = torch.randint(0, 200, (2, 8))
    m1.eval()
    m2.eval()
    with torch.no_grad():
        y1, _ = m1(x, track_stats=False)
        y2, _ = m2(x, track_stats=False)
    assert torch.allclose(y1, y2, atol=1e-4)


def test_bf16_forward():
    torch.manual_seed(0)
    model = MiniLLM(make_cfg())
    model.to("cuda", dtype=torch.bfloat16) if torch.cuda.is_available() else None
    if torch.cuda.is_available():
        x = torch.randint(0, 200, (2, 8), device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, aux = model(x)
        assert torch.isfinite(logits.float()).all()


if __name__ == "__main__":
    test_forward_shape()
    test_param_count_matches_formula()
    test_moe_param_count()
    test_loss_finite_and_backward()
    test_loss_alignment_causal()
    test_moe_aux_included()
    test_gradient_checkpointing_matches()
    test_bf16_forward()
    print("MiniLLM: all tests passed")
