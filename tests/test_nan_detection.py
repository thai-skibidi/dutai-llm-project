"""NaN/Inf detection tests — CPU-only, deterministic.

Covers: NaN loss and Inf loss stop the run BEFORE the optimizer step, so the
parameters are NOT updated with a non-finite gradient; the saved checkpoint
contains the last VALID model state and passes validation.
"""
import io
import json
import os
import sys
import tempfile
from contextlib import redirect_stdout

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import src.train as train_mod
from src.config import ModelConfig, TrainConfig
from src.train import run_training, validate_checkpoint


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
        log_interval=1, val_interval=100, ckpt_interval=100,
        ckpt_dir=os.path.join(tmp, "ckpts"), log_dir=os.path.join(tmp, "logs"),
        resume=None, early_stopping=False,
    )
    base.update(train_overrides)
    tc = TrainConfig(**base)
    tc._config_name = name
    return mc, tc


def run_clean_1step(tmp: str, name: str, train_bin: str, val_bin: str) -> dict:
    """Reference: 1 clean step from the same seed/data -> final model state."""
    torch.manual_seed(0)
    mc, tc = make_cfg(tmp, name, train_bin=train_bin, val_bin=val_bin, total_steps=1)
    run_training(mc, tc, torch.device("cpu"))
    ck = torch.load(os.path.join(tc.ckpt_dir, f"{name}_final.pt"),
                    map_location="cpu", weights_only=False)
    return ck["model"]


def test_nan_loss_detection():
    """Force a NaN loss on step 2: the run must stop (nan_inf), the
    parameters must NOT be updated with the NaN gradient (checkpoint state ==
    clean 1-step state), and the checkpoint must be valid."""
    tmp = tempfile.mkdtemp()
    train_bin = make_data(tmp, "train.bin", 4096, seed=1)
    val_bin = make_data(tmp, "val.bin", 256, seed=2)
    mc, tc = make_cfg(tmp, "nan", train_bin=train_bin, val_bin=val_bin, total_steps=100)

    orig_ce = F.cross_entropy
    state = {"calls": 0}

    def fake_ce(*a, **k):
        state["calls"] += 1
        real = orig_ce(*a, **k)
        if state["calls"] >= 2:  # first step normal, second step NaN
            return real * float("nan")  # NaN, still connected to the graph
        return real

    buf = io.StringIO()
    torch.manual_seed(0)  # same init as the clean reference run
    try:
        train_mod.F.cross_entropy = fake_ce
        with redirect_stdout(buf):
            res = run_training(mc, tc, torch.device("cpu"))
    finally:
        train_mod.F.cross_entropy = orig_ce

    out = buf.getvalue()
    assert res["stop_reason"] == "nan_inf", res
    # the NaN happened DURING step 2 (0-indexed counter = 1); step 1 completed
    assert res["step"] == 1, f"expected last completed step 1, got {res['step']}"
    assert "NaN/Inf detected" in out, "no clear NaN message printed"
    # checkpoint saved with the last VALID state
    ck_path = os.path.join(tc.ckpt_dir, "nan_step1.pt")
    assert os.path.exists(ck_path), f"no checkpoint saved; dir has {os.listdir(tc.ckpt_dir)}"
    validate_checkpoint(ck_path)  # valid (no NaN state)
    # parameters NOT updated by the NaN gradient: state == clean 1-step state
    ref = run_clean_1step(tmp, "ref", train_bin, val_bin)
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)["model"]
    assert set(ref.keys()) == set(ck.keys())
    for k in ref:
        assert torch.equal(ref[k], ck[k]), \
            f"model state changed by a NaN gradient at {k}"


def test_inf_loss_detection():
    """Force a REAL Inf gradient on step 2 (deterministic): multiplying the
    loss by inf makes the gradient inf (unlike adding a constant inf, whose
    gradient is finite). The run must stop with nan_inf (NOT 'completed'),
    parameters unchanged, checkpoint valid."""
    tmp = tempfile.mkdtemp()
    train_bin = make_data(tmp, "train.bin", 4096, seed=1)
    val_bin = make_data(tmp, "val.bin", 256, seed=2)
    mc, tc = make_cfg(tmp, "inf", train_bin=train_bin, val_bin=val_bin, total_steps=100)

    orig_ce = F.cross_entropy
    state = {"calls": 0}

    def fake_ce(*a, **k):
        state["calls"] += 1
        real = orig_ce(*a, **k)
        if state["calls"] >= 2:
            return real * float("inf")  # Inf loss AND Inf gradient
        return real

    buf = io.StringIO()
    torch.manual_seed(0)
    try:
        train_mod.F.cross_entropy = fake_ce
        with redirect_stdout(buf):
            res = run_training(mc, tc, torch.device("cpu"))
    finally:
        train_mod.F.cross_entropy = orig_ce

    assert res["stop_reason"] == "nan_inf", \
        f"expected deterministic nan_inf stop, got {res['stop_reason']}"
    assert res["step"] == 1, res["step"]
    assert "NaN/Inf detected" in buf.getvalue()
    ck_path = os.path.join(tc.ckpt_dir, "inf_step1.pt")
    assert os.path.exists(ck_path)
    validate_checkpoint(ck_path)
    ref = run_clean_1step(tmp, "ref2", train_bin, val_bin)
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)["model"]
    for k in ref:
        assert torch.equal(ref[k], ck[k]), \
            f"model state changed by an Inf gradient at {k}"


if __name__ == "__main__":
    test_nan_loss_detection()
    test_inf_loss_detection()
    print("nan/inf: all tests passed")
