"""Early stopping tests — CPU-only (per approved design: min_delta, patience,
min_tokens; default min 1B tokens, here 0 to trigger in a small run).
"""
import json
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import ModelConfig, TrainConfig, validate_train_config
from src.train import run_training


def make_data(tmp: str, name: str, n_tokens: int, seed: int) -> str:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 100, size=n_tokens, dtype=np.uint32)
    path = os.path.join(tmp, name)
    arr.tofile(path)
    with open(path + ".meta.json", "w") as f:
        json.dump({"tokens": int(n_tokens), "source": f"test:{name}"}, f)
    return path


def make_cfg(tmp: str, name: str, **train_overrides):
    mc = ModelConfig(
        d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16,
        intermediate_size=128, vocab_size=128, max_context=64,
        n_experts=0, expert_intermediate_size=64, top_k=2, aux_loss_coef=0.01,
    )
    base = dict(
        seq_len=16, batch_size=4, grad_accum_steps=1,
        lr=1e-3, min_lr=1e-4, warmup_steps=5, total_steps=100,
        weight_decay=0.1, beta1=0.9, beta2=0.95, grad_clip=1.0,
        precision="fp32", grad_checkpointing=False,
        log_interval=1, val_interval=10, ckpt_interval=100,
        ckpt_dir=os.path.join(tmp, "ckpts"), log_dir=os.path.join(tmp, "logs"),
        resume=None, early_stopping=True, es_min_delta=0.01,
        es_patience=2, es_min_tokens=0,
    )
    base.update(train_overrides)
    tc = TrainConfig(**base)
    tc._config_name = name
    return mc, tc


def test_early_stopping_triggers():
    """lr=0 -> constant val loss -> no improvement -> patience exhausted.
    Val at steps 10,20,30: step10 sets best, step20 patience=1, step30
    patience=2 -> stop at step 30 (well before total_steps=100)."""
    tmp = tempfile.mkdtemp()
    train_bin = make_data(tmp, "train.bin", 4096, seed=1)
    val_bin = make_data(tmp, "val.bin", 512, seed=2)
    mc, tc = make_cfg(tmp, "es", train_bin=train_bin, val_bin=val_bin,
                     lr=0.0, min_lr=0.0)
    res = run_training(mc, tc, torch.device("cpu"))
    assert res["stop_reason"] == "early_stopping", res
    assert res["step"] == 30, f"expected stop at step 30, got {res['step']}"
    assert res["best_val_loss"] is not None
    # best checkpoint saved
    assert os.path.exists(os.path.join(tc.ckpt_dir, "es_best.pt"))
    # final checkpoint saved
    assert os.path.exists(os.path.join(tc.ckpt_dir, "es_final.pt"))


def test_no_early_stopping_when_improving():
    """lr=1e-3 (learning) with a tiny dataset: the run must complete
    (patience=100 > number of validations) AND the validation loss must
    actually improve — the test verifies its own premise instead of
    relying on patience alone."""
    tmp = tempfile.mkdtemp()
    train_bin = make_data(tmp, "train.bin", 4096, seed=1)
    val_bin = make_data(tmp, "val.bin", 512, seed=2)
    mc, tc = make_cfg(tmp, "noi", train_bin=train_bin, val_bin=val_bin,
                     total_steps=30, es_patience=100)
    res = run_training(mc, tc, torch.device("cpu"))
    assert res["stop_reason"] == "completed", res
    assert res["step"] == 30
    # verify the premise: val loss (from the JSONL log) actually improved
    vals = []
    with open(os.path.join(tc.log_dir, "noi.jsonl")) as f:
        for line in f:
            e = json.loads(line)
            if "val_loss" in e:
                vals.append(e["val_loss"])
    assert len(vals) == 3, f"expected 3 validations, got {len(vals)}: {vals}"
    assert min(vals[1:]) < vals[0], \
        f"val loss did not improve ({vals}) — the test premise is broken; " \
        f"adjust the test setup (lr/steps) before trusting this test"


def test_min_tokens_gate():
    """es_min_tokens above tokens_seen -> patience never counts -> no early
    stop even with constant val loss."""
    tmp = tempfile.mkdtemp()
    train_bin = make_data(tmp, "train.bin", 4096, seed=1)
    val_bin = make_data(tmp, "val.bin", 512, seed=2)
    mc, tc = make_cfg(tmp, "gate", train_bin=train_bin, val_bin=val_bin,
                     lr=0.0, min_lr=0.0, total_steps=30, es_min_tokens=10**12)
    res = run_training(mc, tc, torch.device("cpu"))
    assert res["stop_reason"] == "completed", res
    assert res["step"] == 30


def test_es_min_tokens_above_horizon_warns():
    """es_min_tokens > max achievable tokens -> validate_train_config warns
    (early stopping cannot trigger for the configured run)."""
    import io
    from contextlib import redirect_stdout
    tc = TrainConfig(total_steps=100, batch_size=8, grad_accum_steps=1,
                    seq_len=1024, early_stopping=True, es_min_tokens=1_000_000_000)
    # max tokens = 100 * 8 * 1024 = 819,200 < 1B -> must warn
    buf = io.StringIO()
    with redirect_stdout(buf):
        validate_train_config(tc)
    out = buf.getvalue()
    assert "WARNING" in out, f"expected a warning, got: {out!r}"
    assert "early stopping cannot trigger" in out, f"missing message: {out!r}"


def test_es_min_tokens_can_trigger_no_warn():
    """es_min_tokens <= max achievable tokens -> no warning (early stopping
    can trigger)."""
    import io
    from contextlib import redirect_stdout
    tc = TrainConfig(total_steps=100_000, batch_size=8, grad_accum_steps=1,
                    seq_len=1024, early_stopping=True, es_min_tokens=100_000_000)
    # max tokens = 100_000 * 8 * 1024 = 819,200,000 > 100M -> no warning
    buf = io.StringIO()
    with redirect_stdout(buf):
        validate_train_config(tc)
    assert "WARNING" not in buf.getvalue(), f"unexpected warning: {buf.getvalue()!r}"


def test_es_disabled_no_warn():
    """early_stopping=False -> no warning regardless of es_min_tokens."""
    import io
    from contextlib import redirect_stdout
    tc = TrainConfig(total_steps=100, batch_size=8, grad_accum_steps=1,
                    seq_len=1024, early_stopping=False, es_min_tokens=1_000_000_000)
    buf = io.StringIO()
    with redirect_stdout(buf):
        validate_train_config(tc)
    assert "WARNING" not in buf.getvalue(), f"unexpected warning: {buf.getvalue()!r}"


if __name__ == "__main__":
    test_early_stopping_triggers()
    test_no_early_stopping_when_improving()
    test_min_tokens_gate()
    test_es_min_tokens_above_horizon_warns()
    test_es_min_tokens_can_trigger_no_warn()
    test_es_disabled_no_warn()
    print("early stopping: all tests passed")
