"""Resume system tests — CPU-only, synthetic data, fp32 (deterministic).

Covers: state restoration (step, tokens, best_val), RNG restoration,
data-position restoration (generator state), and full determinism of a
resumed run vs an uninterrupted run.

NOTE: resume is documented as NOT bit-exact in general (DDP allreduce
ordering, data order within an epoch). These tests verify the DETERMINISTIC
single-GPU fp32 case: given the same data order, a resumed run must produce
identical losses and model states.
"""
import json
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import ModelConfig, TrainConfig
from src.train import run_training, restore_rng_states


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
        lr=1e-3, min_lr=1e-4, warmup_steps=5, total_steps=6,
        weight_decay=0.1, beta1=0.9, beta2=0.95, grad_clip=1.0,
        precision="fp32", grad_checkpointing=False,
        log_interval=1, val_interval=100, ckpt_interval=3,
        ckpt_dir=os.path.join(tmp, "ckpts"), log_dir=os.path.join(tmp, "logs"),
        resume=None, early_stopping=False,
    )
    base.update(train_overrides)
    tc = TrainConfig(**base)
    tc._config_name = name
    return mc, tc


def read_losses(log_dir: str, name: str) -> dict:
    path = os.path.join(log_dir, name + ".jsonl")
    out = {}
    with open(path) as f:
        for line in f:
            e = json.loads(line)
            if "loss" in e:
                out[e["step"]] = e["loss"]
    return out


def test_resume_restores_state():
    tmp = tempfile.mkdtemp()
    train_bin = make_data(tmp, "train.bin", 2048, seed=1)
    val_bin = make_data(tmp, "val.bin", 256, seed=2)
    mc, tc = make_cfg(tmp, "runA", train_bin=train_bin, val_bin=val_bin)
    run_training(mc, tc, torch.device("cpu"))
    # resume
    mc2, tc2 = make_cfg(tmp, "runB", train_bin=train_bin, val_bin=val_bin,
                       resume=os.path.join(tc.ckpt_dir, "runA_step3.pt"))
    res = run_training(mc2, tc2, torch.device("cpu"))
    assert res["stop_reason"] == "completed"
    assert res["step"] == 6
    # tokens: 3 (restored) + 3 (new) steps worth
    assert res["tokens_seen"] == 6 * tc.global_batch_size * 1 * tc.seq_len


def test_resume_deterministic_loss():
    """Run A: 6 steps uninterrupted. Run B: resume from step 3 -> steps 4-6.
    fp32 CPU + restored data order + restored RNG => losses at steps 4,5,6
    and the final model state must be IDENTICAL."""
    tmp = tempfile.mkdtemp()
    train_bin = make_data(tmp, "train.bin", 2048, seed=1)
    val_bin = make_data(tmp, "val.bin", 256, seed=2)

    mc, tcA = make_cfg(tmp, "runA", train_bin=train_bin, val_bin=val_bin)
    run_training(mc, tcA, torch.device("cpu"))
    lossesA = read_losses(tcA.log_dir, "runA")

    mc2, tcB = make_cfg(tmp, "runB", train_bin=train_bin, val_bin=val_bin,
                       resume=os.path.join(tcA.ckpt_dir, "runA_step3.pt"))
    run_training(mc2, tcB, torch.device("cpu"))
    lossesB = read_losses(tcB.log_dir, "runB")

    for s in (4, 5, 6):
        assert s in lossesA and s in lossesB, f"missing loss at step {s}"
        assert abs(lossesA[s] - lossesB[s]) < 1e-6, \
            f"loss mismatch at step {s}: {lossesA[s]} vs {lossesB[s]}"

    # final model states identical
    a = torch.load(os.path.join(tcA.ckpt_dir, "runA_final.pt"),
                  map_location="cpu", weights_only=False)["model"]
    b = torch.load(os.path.join(tcB.ckpt_dir, "runB_final.pt"),
                  map_location="cpu", weights_only=False)["model"]
    assert set(a.keys()) == set(b.keys())
    for k in a:
        assert torch.equal(a[k], b[k]), f"model state mismatch at {k}"


def test_rng_restoration():
    """Restoring a saved RNG state must be reproducible: same state -> same stream."""
    tmp = tempfile.mkdtemp()
    train_bin = make_data(tmp, "train.bin", 2048, seed=1)
    val_bin = make_data(tmp, "val.bin", 256, seed=2)
    mc, tc = make_cfg(tmp, "runA", train_bin=train_bin, val_bin=val_bin)
    run_training(mc, tc, torch.device("cpu"))
    ck = torch.load(os.path.join(tc.ckpt_dir, "runA_step3.pt"),
                    map_location="cpu", weights_only=False)

    # draw a stream from the saved state
    torch.manual_seed(12345)  # pollute current state first
    restore_rng_states(ck["rng"][0], torch.device("cpu"))
    stream1 = [torch.rand(4).tolist() for _ in range(3)]

    # pollute again, restore again -> identical stream
    torch.manual_seed(777)
    restore_rng_states(ck["rng"][0], torch.device("cpu"))
    stream2 = [torch.rand(4).tolist() for _ in range(3)]
    assert stream1 == stream2, "RNG restoration is not reproducible"


def test_resume_missing_file_raises():
    tmp = tempfile.mkdtemp()
    train_bin = make_data(tmp, "train.bin", 1024, seed=1)
    val_bin = make_data(tmp, "val.bin", 256, seed=2)
    mc, tc = make_cfg(tmp, "runA", train_bin=train_bin, val_bin=val_bin,
                     resume=os.path.join(tmp, "does_not_exist.pt"))
    try:
        run_training(mc, tc, torch.device("cpu"))
        assert False, "should have raised FileNotFoundError"
    except FileNotFoundError:
        pass


if __name__ == "__main__":
    test_resume_restores_state()
    test_resume_deterministic_loss()
    test_rng_restoration()
    test_resume_missing_file_raises()
    print("resume: all tests passed")
