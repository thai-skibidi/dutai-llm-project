"""LR schedule tests — CPU-only. Verifies the LR is set BEFORE the optimizer
step: warmup applies from step 0 (step 1 uses lr*1/warmup, not raw lr).
"""
import json
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import ModelConfig, TrainConfig, lr_at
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
        lr=1e-3, min_lr=1e-4, warmup_steps=10, total_steps=25,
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


def read_lrs(log_dir: str, name: str) -> dict:
    out = {}
    with open(os.path.join(log_dir, name + ".jsonl")) as f:
        for line in f:
            e = json.loads(line)
            if "lr" in e:
                out[e["step"]] = e["lr"]
    return out


def test_lr_first_step_is_warmup_value():
    """The FIRST optimizer step must use lr*1/warmup (warmup active from
    step 0), not the raw lr."""
    tmp = tempfile.mkdtemp()
    train_bin = make_data(tmp, "train.bin", 4096, seed=1)
    val_bin = make_data(tmp, "val.bin", 256, seed=2)
    mc, tc = make_cfg(tmp, "lr", train_bin=train_bin, val_bin=val_bin,
                     total_steps=3)
    run_training(mc, tc, torch.device("cpu"))
    lrs = read_lrs(tc.log_dir, "lr")
    # step 1: lr_at(0) = lr * 1/10
    assert abs(lrs[1] - 1e-3 * 1 / 10) < 1e-9, f"step1 lr={lrs[1]}"
    # step 2: lr_at(1) = lr * 2/10
    assert abs(lrs[2] - 1e-3 * 2 / 10) < 1e-9, f"step2 lr={lrs[2]}"


def test_lr_mid_and_after_warmup():
    tmp = tempfile.mkdtemp()
    train_bin = make_data(tmp, "train.bin", 8192, seed=1)
    val_bin = make_data(tmp, "val.bin", 256, seed=2)
    mc, tc = make_cfg(tmp, "lr2", train_bin=train_bin, val_bin=val_bin)
    run_training(mc, tc, torch.device("cpu"))
    lrs = read_lrs(tc.log_dir, "lr2")
    # end of warmup (step 10): lr_at(9) = lr * 10/10 = lr
    assert abs(lrs[10] - 1e-3) < 1e-9, f"step10 lr={lrs[10]}"
    # first step after warmup (step 11): continuous with the peak
    assert abs(lrs[11] - 1e-3) < 1e-9, f"step11 lr={lrs[11]}"
    # last step (25): decayed close to min_lr (progress 14/15)
    expected_last = lr_at(24, tc)
    assert abs(lrs[25] - expected_last) < 1e-9
    assert lrs[25] < 2e-4, f"final lr {lrs[25]} not near min_lr"


if __name__ == "__main__":
    test_lr_first_step_is_warmup_value()
    test_lr_mid_and_after_warmup()
    print("lr schedule: all tests passed")
