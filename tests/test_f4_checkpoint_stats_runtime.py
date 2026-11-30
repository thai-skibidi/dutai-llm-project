"""F-4 runtime verification — MoE statistics and gradient checkpointing.

Proves via runtime instrumentation (not just "the code runs"):
  1. Whether the checkpoint is actually called.
  2. Whether the backward recomputation actually happens.
  3. Whether the statistics get updated more than once.
  4. Whether output and gradients are equivalent between the two modes.

CPU-only. No GPU, no training, no dataset. Does NOT modify production source
(instrumentation is done by monkey-patching at runtime, restored on exit).

Config (small MoE MiniLLM): d_model=64, n_layers=2, n_heads=4, n_kv_heads=2,
head_dim=16, intermediate_size=128, vocab_size=128, n_experts=4,
expert_intermediate_size=64, top_k=2, max_context=64. Fixed input, fixed seed,
FP32 on CPU.
"""
import atexit
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.utils.checkpoint as tuc

from src.config import ModelConfig
from src.model.model import MiniLLM
from src.model.moe import MoELayer

SEED = 42
DEVICE = torch.device("cpu")
T = 2 * 16          # batch 2 x seq 16
TOP_K = 2

# ---------------------------------------------------------------------------
# Logging (test-results/f4_runtime_verification.log)
# ---------------------------------------------------------------------------
LOG_DIR = os.path.join(os.path.dirname(__file__), "..", "test-results")
LOG_PATH = os.path.join(LOG_DIR, "f4_runtime_verification.log")
os.makedirs(LOG_DIR, exist_ok=True)
open(LOG_PATH, "w").close()  # fresh log per run
_START = time.strftime("%Y-%m-%dT%H:%M:%S")
_RESULTS = {}


def log(msg: str) -> None:
    with open(LOG_PATH, "a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}\n")


log(f"START {_START} interpreter={sys.executable} python={sys.version.split()[0]} "
    f"torch={torch.__version__} device={DEVICE} seed={SEED}")


def _finalize() -> None:
    end = time.strftime("%Y-%m-%dT%H:%M:%S")
    status = "PASS" if _RESULTS and all(v == "PASS" for v in _RESULTS.values()) else "FAIL"
    log(f"END {end} status={status} tests={_RESULTS}")


atexit.register(_finalize)


def record(name: str, ok: bool, detail: str = "") -> None:
    _RESULTS[name] = "PASS" if ok else "FAIL"
    log(f"{name} {'PASS' if ok else 'FAIL'} | {detail}")


# ---------------------------------------------------------------------------
# Runtime instrumentation (monkey-patch, restored on exit — no source change)
# ---------------------------------------------------------------------------
class CheckpointCounter:
    """Counts calls to torch.utils.checkpoint.checkpoint."""

    def __init__(self):
        self.count = 0
        self._orig = None

    def __enter__(self):
        self._orig = tuc.checkpoint

        def counting(fn, *args, **kwargs):
            self.count += 1
            return self._orig(fn, *args, **kwargs)

        tuc.checkpoint = counting
        return self

    def __exit__(self, *a):
        tuc.checkpoint = self._orig


class MoEForwardCounter:
    """Counts MoELayer.forward executions and records the track_stats value."""

    def __init__(self):
        self.calls = []  # list of track_stats values
        self._orig = None

    def __enter__(self):
        self._orig = MoELayer.forward
        counter = self  # capture the MoEForwardCounter (the param below is the MoELayer)

        def counting(moe_self, x, track_stats=True):
            counter.calls.append(track_stats)
            return counter._orig(moe_self, x, track_stats=track_stats)

        MoELayer.forward = counting
        return self

    def __exit__(self, *a):
        MoELayer.forward = self._orig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def make_model() -> MiniLLM:
    torch.manual_seed(SEED)
    mc = ModelConfig(
        d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16,
        intermediate_size=128, vocab_size=128, max_context=64,
        n_experts=4, expert_intermediate_size=64, top_k=2, aux_loss_coef=0.01,
    )
    return MiniLLM(mc).to(DEVICE)


def make_input() -> torch.Tensor:
    g = torch.Generator().manual_seed(SEED)
    return torch.randint(0, 128, (2, 16), generator=g).to(DEVICE)


def snapshot(ffn: MoELayer) -> dict:
    return {
        "expert_token_counts": ffn.expert_token_counts.sum().item(),
        "total_routed_tokens": ffn.total_routed_tokens.item(),
        "entropy_sum": ffn.entropy_sum.item(),
        "entropy_count": ffn.entropy_count.item(),
    }


def delta(before: dict, after: dict) -> dict:
    return {k: round(after[k] - before[k], 6) for k in before}


# ---------------------------------------------------------------------------
# Test 1 — track_stats=True, grad_checkpointing=True
# ---------------------------------------------------------------------------
def test_1_track_stats_true_ckpt_on():
    name = "test_1_track_stats_true_ckpt_on"
    m = make_model()
    m.train()
    m.grad_checkpointing = True
    x = make_input()
    ffn = m.blocks[0].ffn
    ffn.reset_stats()
    m.zero_grad()
    before = snapshot(ffn)
    with CheckpointCounter() as ck, MoEForwardCounter() as moec:
        logits, aux = m(x, track_stats=True)      # exactly ONE forward
        after_fwd = snapshot(ffn)
        moe_after_fwd = len(moec.calls)
        logits.sum().backward()                   # FULL backward
        after_bwd = snapshot(ffn)
        moe_after_bwd = len(moec.calls)
    ckpt_count = ck.count
    track_vals = sorted(set(moec.calls))
    d_fwd = delta(before, after_fwd)
    d_bwd = delta(after_fwd, after_bwd)
    ok = (
        ckpt_count == 0                          # checkpoint NOT called (use_ckpt needs not track_stats)
        and moe_after_fwd == 2                   # 2 MoE layers, direct call
        and moe_after_bwd == 2                  # no recompute (no checkpoint)
        and track_vals == [True]                # all MoE forwards ran with track_stats=True
        and d_fwd["expert_token_counts"] == T * TOP_K
        and d_fwd["total_routed_tokens"] == T
        and d_fwd["entropy_count"] == 1
        and d_bwd["expert_token_counts"] == 0    # backward does NOT add to stats
        and d_bwd["total_routed_tokens"] == 0
        and d_bwd["entropy_sum"] == 0
        and d_bwd["entropy_count"] == 0
    )
    record(name, ok, f"ckpt_calls={ckpt_count} moe_fwd={moe_after_fwd} moe_bwd={moe_after_bwd} "
                    f"track={track_vals} d_fwd={d_fwd} d_bwd={d_bwd}")
    assert ok, f"test_1 failed: ckpt={ckpt_count} moe_fwd={moe_after_fwd} moe_bwd={moe_after_bwd} " \
               f"track={track_vals} d_fwd={d_fwd} d_bwd={d_bwd}"


# ---------------------------------------------------------------------------
# Test 2 — track_stats=False, grad_checkpointing=True
# ---------------------------------------------------------------------------
def test_2_track_stats_false_ckpt_on():
    name = "test_2_track_stats_false_ckpt_on"
    m = make_model()
    m.train()
    m.grad_checkpointing = True
    x = make_input()
    ffn = m.blocks[0].ffn
    ffn.reset_stats()
    m.zero_grad()
    before = snapshot(ffn)
    with CheckpointCounter() as ck, MoEForwardCounter() as moec:
        logits, aux = m(x, track_stats=False)     # exactly ONE forward
        after_fwd = snapshot(ffn)
        moe_after_fwd = len(moec.calls)
        logits.sum().backward()                   # FULL backward (triggers recompute)
        after_bwd = snapshot(ffn)
        moe_after_bwd = len(moec.calls)
    ckpt_count = ck.count
    track_vals = sorted(set(moec.calls))
    d_fwd = delta(before, after_fwd)
    d_bwd = delta(after_fwd, after_bwd)
    # Direct evidence of recompute: MoE forward count rises by 2 (the 2 layers)
    # DURING the backward — not inferred from the backward merely completing.
    recompute_evidence = (moe_after_bwd - moe_after_fwd) == 2
    ok = (
        ckpt_count == 2                          # checkpoint called (once per block, 2 blocks)
        and moe_after_fwd == 2                   # 2 MoE layers in the forward
        and recompute_evidence                   # backward re-executes the 2 MoE layers
        and track_vals == [False]               # all MoE forwards ran with track_stats=False
        and d_fwd["expert_token_counts"] == 0    # no stat update in the forward
        and d_fwd["total_routed_tokens"] == 0
        and d_fwd["entropy_sum"] == 0
        and d_fwd["entropy_count"] == 0
        and d_bwd["expert_token_counts"] == 0    # no stat update in the backward (recompute)
        and d_bwd["total_routed_tokens"] == 0
        and d_bwd["entropy_sum"] == 0
        and d_bwd["entropy_count"] == 0
    )
    record(name, ok, f"ckpt_calls={ckpt_count} moe_fwd={moe_after_fwd} moe_bwd={moe_after_bwd} "
                    f"recompute_evidence={recompute_evidence} track={track_vals} "
                    f"d_fwd={d_fwd} d_bwd={d_bwd}")
    assert ok, f"test_2 failed: ckpt={ckpt_count} moe_fwd={moe_after_fwd} moe_bwd={moe_after_bwd} " \
               f"recompute={recompute_evidence} track={track_vals} d_fwd={d_fwd} d_bwd={d_bwd}"


# ---------------------------------------------------------------------------
# Test 3 — checkpoint ON/OFF equivalence (same state_dict, same input)
# ---------------------------------------------------------------------------
def test_3_ckpt_on_off_equivalence():
    name = "test_3_ckpt_on_off_equivalence"
    m_ref = make_model()
    state = m_ref.state_dict()
    m_off = make_model(); m_off.load_state_dict(state)   # A: ckpt OFF
    m_on = make_model();  m_on.load_state_dict(state)    # B: ckpt ON
    x = make_input()
    # A: grad_checkpointing=False, track_stats=False
    m_off.train(); m_off.grad_checkpointing = False; m_off.zero_grad()
    logits_off, aux_off = m_off(x, track_stats=False)
    logits_off.sum().backward()
    # B: grad_checkpointing=True, track_stats=False
    m_on.train(); m_on.grad_checkpointing = True; m_on.zero_grad()
    logits_on, aux_on = m_on(x, track_stats=False)
    logits_on.sum().backward()
    out_diff = (logits_off - logits_on).abs().max().item()
    aux_diff = abs(aux_off.item() - aux_on.item())
    g_off = {n: p.grad for n, p in m_off.named_parameters() if p.grad is not None}
    g_on = {n: p.grad for n, p in m_on.named_parameters() if p.grad is not None}
    max_grad_diff = max((g_off[n] - g_on[n]).abs().max().item() for n in g_off) if g_off else 0.0
    ok = True
    err = ""
    try:
        assert set(g_off) == set(g_on), "gradient parameter set mismatch"
        torch.testing.assert_close(logits_off, logits_on, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(aux_off, aux_on, rtol=1e-4, atol=1e-5)
        for n in g_off:
            torch.testing.assert_close(g_off[n], g_on[n], rtol=1e-4, atol=1e-5)
    except AssertionError as e:
        ok = False
        err = str(e).split("\n")[0]
    record(name, ok, f"out_max_abs_diff={out_diff:.2e} aux_diff={aux_diff:.2e} "
                    f"grad_max_abs_diff={max_grad_diff:.2e} n_params={len(g_off)} {err}")
    assert ok, f"test_3 failed: {err}"


# ---------------------------------------------------------------------------
# Test 4 — regression protection: no checkpoint when track_stats=True
# ---------------------------------------------------------------------------
def test_4_regression_no_ckpt_when_tracking():
    name = "test_4_regression_no_ckpt_when_tracking"
    m = make_model()
    m.train()
    m.grad_checkpointing = True
    x = make_input()
    m.zero_grad()
    with CheckpointCounter() as ck:
        logits, aux = m(x, track_stats=True)      # tracking ON
        logits.sum().backward()
    ckpt_count = ck.count
    # If the use_ckpt logic were changed to allow the checkpoint while
    # track_stats=True, ckpt_count would be > 0 and this test would FAIL.
    ok = ckpt_count == 0
    record(name, ok, f"ckpt_calls={ckpt_count} (must be 0 while track_stats=True)")
    assert ok, f"test_4 failed: checkpoint called {ckpt_count} times while track_stats=True"


# ---------------------------------------------------------------------------
# Test 5 — ISOLATED experiment (NOT the MiniLLM production path)
# ---------------------------------------------------------------------------
def test_5_isolated_experiment_recompute_side_effect():
    """ISOLATED experiment — clearly distinct from the MiniLLM production path
    (Tests 1-4). Directly investigates whether a checkpoint recomputation can
    re-run the MoE stat side effect: a STANDALONE MoELayer is wrapped in a
    checkpoint with track_stats=True (the pre-fix lambda) and the counters are
    measured. If the recompute re-applied the side effect, expert_token_counts
    would be 2*T*TOP_K (double); one forward's worth is T*TOP_K.
    """
    name = "test_5_isolated_experiment_recompute_side_effect"
    torch.manual_seed(SEED)
    mc = ModelConfig(
        d_model=64, n_layers=1, n_heads=4, n_kv_heads=2, head_dim=16,
        intermediate_size=128, vocab_size=128, max_context=64,
        n_experts=4, expert_intermediate_size=64, top_k=2, aux_loss_coef=0.01,
    )
    layer = MoELayer(mc).to(DEVICE)
    g = torch.Generator().manual_seed(SEED)
    x = torch.randn(2, 16, 64, generator=g).to(DEVICE)  # (B, S, D) input to MoELayer
    layer.reset_stats()
    # pre-fix simulation: checkpoint the standalone layer with track_stats=True
    h, a = tuc.checkpoint(lambda: layer(x, track_stats=True), use_reentrant=False)
    h.sum().backward()
    e = layer.expert_token_counts.sum().item()
    t = layer.total_routed_tokens.item()
    ec = layer.entropy_count.item()
    one = (T * TOP_K, T, 1)
    double = (2 * T * TOP_K, 2 * T, 2)
    ok = (e, t, ec) == one
    record(name, ok, f"[ISOLATED, not MiniLLM production] expert_counts=+{e:.0f} "
                    f"total_routed=+{t:.0f} entropy_count=+{ec:.0f} | "
                    f"one-forward={one} double={double} -> "
                    f"{'side effect NOT re-applied' if ok else 'side effect RE-APPLIED (double)'}")
    assert ok, f"test_5 failed: isolated experiment shows double-update (e={e}, t={t}, ec={ec})"


if __name__ == "__main__":
    test_1_track_stats_true_ckpt_on()
    test_2_track_stats_false_ckpt_on()
    test_3_ckpt_on_off_equivalence()
    test_4_regression_no_ckpt_when_tracking()
    test_5_isolated_experiment_recompute_side_effect()
    print("F-4 runtime verification: all tests passed")
