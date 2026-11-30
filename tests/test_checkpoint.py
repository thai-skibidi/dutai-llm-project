"""Checkpoint system tests — CPU-only, synthetic data.

Covers: atomic save, validation (reload into fresh model+opt), retention,
checkpoint contents, no .tmp leftovers.
"""
import glob
import json
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import ModelConfig, TrainConfig
from src.train import run_training, validate_checkpoint, apply_retention


def make_data(tmp: str, name: str, n_tokens: int, seed: int) -> str:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 100, size=n_tokens, dtype=np.uint32)
    path = os.path.join(tmp, name)
    arr.tofile(path)
    with open(path + ".meta.json", "w") as f:
        json.dump({"tokens": int(n_tokens), "source": f"test:{name}"}, f)
    return path


def make_cfg(tmp: str, **train_overrides):
    mc = ModelConfig(
        d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16,
        intermediate_size=128, vocab_size=128, max_context=64,
        n_experts=0, expert_intermediate_size=64, top_k=2, aux_loss_coef=0.01,
    )
    base = dict(
        seq_len=16, batch_size=4, grad_accum_steps=1,
        lr=1e-3, min_lr=1e-4, warmup_steps=5, total_steps=10,
        weight_decay=0.1, beta1=0.9, beta2=0.95, grad_clip=1.0,
        precision="fp32", grad_checkpointing=False,
        log_interval=1, val_interval=100, ckpt_interval=3,
        ckpt_dir=os.path.join(tmp, "ckpts"), log_dir=os.path.join(tmp, "logs"),
        resume=None, early_stopping=False,
    )
    base.update(train_overrides)
    tc = TrainConfig(**base)
    tc._config_name = "testrun"
    return mc, tc


def test_atomic_save_and_validate():
    tmp = tempfile.mkdtemp()
    train_bin = make_data(tmp, "train.bin", 1024, seed=1)
    val_bin = make_data(tmp, "val.bin", 256, seed=2)
    mc, tc = make_cfg(tmp, train_bin=train_bin, val_bin=val_bin, total_steps=6, ckpt_interval=3)
    res = run_training(mc, tc, torch.device("cpu"))
    assert res["stop_reason"] == "completed"
    c3 = os.path.join(tc.ckpt_dir, "testrun_step3.pt")
    c6 = os.path.join(tc.ckpt_dir, "testrun_step6.pt")
    assert os.path.exists(c3), "step-3 checkpoint missing"
    assert os.path.exists(c6), "step-6 checkpoint missing"
    assert not glob.glob(os.path.join(tc.ckpt_dir, "*.tmp")), "tmp file left behind"
    validate_checkpoint(c3)
    validate_checkpoint(c6)
    fin = os.path.join(tc.ckpt_dir, "testrun_final.pt")
    assert os.path.exists(fin)
    validate_checkpoint(fin)


def test_checkpoint_contents():
    tmp = tempfile.mkdtemp()
    train_bin = make_data(tmp, "train.bin", 1024, seed=1)
    val_bin = make_data(tmp, "val.bin", 256, seed=2)
    mc, tc = make_cfg(tmp, train_bin=train_bin, val_bin=val_bin, total_steps=3, ckpt_interval=3)
    run_training(mc, tc, torch.device("cpu"))
    ck = torch.load(os.path.join(tc.ckpt_dir, "testrun_step3.pt"),
                    map_location="cpu", weights_only=False)
    for key in ("model", "optimizer", "step", "tokens_processed", "lr",
                "model_cfg", "train_cfg", "rng", "sampler", "data_gen_state",
                "val_state", "saved_at"):
        assert key in ck, f"missing key {key}"
    assert ck["step"] == 3
    assert ck["tokens_processed"] == 3 * tc.global_batch_size * 1 * tc.seq_len
    assert 0 in ck["rng"]
    for k in ("python", "numpy", "torch_cpu"):
        assert k in ck["rng"][0], f"rng missing {k}"
    assert ck["data_gen_state"] is not None


def test_retention():
    tmp = tempfile.mkdtemp()
    train_bin = make_data(tmp, "train.bin", 2048, seed=1)
    val_bin = make_data(tmp, "val.bin", 256, seed=2)
    mc, tc = make_cfg(tmp, train_bin=train_bin, val_bin=val_bin,
                     total_steps=12, ckpt_interval=2, ckpt_keep=3)
    run_training(mc, tc, torch.device("cpu"))
    steps = sorted(int(os.path.basename(f).split("_step")[1].split(".pt")[0])
                  for f in glob.glob(os.path.join(tc.ckpt_dir, "testrun_step*.pt")))
    # saves happen at 2,4,6,8,10,12; keep 3 latest -> 10,12 and one of 8
    assert steps == [8, 10, 12], f"retention failed: {steps}"
    assert os.path.exists(os.path.join(tc.ckpt_dir, "testrun_final.pt"))


def test_apply_retention_direct():
    tmp = tempfile.mkdtemp()
    d = os.path.join(tmp, "ck")
    os.makedirs(d)
    for s in (1, 2, 3, 4, 5):
        open(os.path.join(d, f"p_step{s}.pt"), "w").close()
    open(os.path.join(d, "p_final.pt"), "w").close()
    open(os.path.join(d, "p_best.pt"), "w").close()
    removed = apply_retention(d, "p", keep=2)
    remaining = sorted(os.path.basename(f) for f in glob.glob(os.path.join(d, "*.pt")))
    assert remaining == ["p_best.pt", "p_final.pt", "p_step4.pt", "p_step5.pt"], remaining
    assert len(removed) == 3


if __name__ == "__main__":
    test_atomic_save_and_validate()
    test_checkpoint_contents()
    test_retention()
    test_apply_retention_direct()
    print("checkpoint: all tests passed")
