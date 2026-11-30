"""Gradient accumulation tests — CPU-only, synthetic data, fp32.

Covers: each micro-step uses a DISTINCT batch (not the same batch repeated),
effective batch size / tokens_seen accounting, and resume data position with
grad_accum > 1.
"""
import json
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import src.train as train_mod
from src.config import ModelConfig, TrainConfig
from src.data.dataset import MMapTextDataset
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
        lr=1e-3, min_lr=1e-4, warmup_steps=5, total_steps=10,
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


def make_dataloader_single_worker(dataset, batch_size, shuffle, seed=0, generator=None):
    """num_workers=0 so __getitem__ tracking is exact (with workers, items are
    prefetched ahead of consumption and the count is inflated)."""
    gen = generator if generator is not None else torch.Generator().manual_seed(seed)
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
        pin_memory=False, generator=gen if shuffle else None, drop_last=True,
    )


def track_getitem(track_file: str):
    """Monkey-patch MMapTextDataset.__getitem__ to append each idx to a file."""
    orig = MMapTextDataset.__getitem__

    def tracking(self, idx):
        with open(track_file, "a") as f:
            f.write(f"{idx}\n")
        return orig(self, idx)

    MMapTextDataset.__getitem__ = tracking
    return orig


def untrack_getitem(orig):
    MMapTextDataset.__getitem__ = orig


def read_track(path: str):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [int(line) for line in f if line.strip()]


def test_each_micro_step_uses_distinct_batch():
    """grad_accum=2, batch=4, 2 steps -> 16 item fetches in 4 groups of 4.
    Each group (micro-step) must be a DISTINCT batch: no index repeated
    within or across the 4 groups of a step, and step 2 differs from step 1."""
    tmp = tempfile.mkdtemp()
    train_bin = make_data(tmp, "train.bin", 4096, seed=1)
    val_bin = make_data(tmp, "val.bin", 256, seed=2)
    mc, tc = make_cfg(tmp, "ga", train_bin=train_bin, val_bin=val_bin,
                     grad_accum_steps=2, total_steps=2)
    track_file = os.path.join(tmp, "track.txt")
    orig_dl = train_mod.make_dataloader
    train_mod.make_dataloader = make_dataloader_single_worker
    orig = track_getitem(track_file)
    try:
        res = run_training(mc, tc, torch.device("cpu"))
    finally:
        untrack_getitem(orig)
        train_mod.make_dataloader = orig_dl
    calls = read_track(track_file)
    assert res["stop_reason"] == "completed"
    assert len(calls) == 2 * 2 * 4, f"expected 16 item fetches, got {len(calls)}"
    groups = [calls[0:4], calls[4:8], calls[8:12], calls[12:16]]
    # no batch repeated within a step (micro 1 vs micro 2)
    assert not (set(groups[0]) & set(groups[1])), "micro-steps reused the same batch"
    assert not (set(groups[2]) & set(groups[3])), "micro-steps reused the same batch"
    # step 2 uses different batches than step 1
    assert not (set(groups[0] + groups[1]) & set(groups[2] + groups[3])), \
        "step 2 repeated step 1's batches"
    # effective batch accounting: 2 steps x (batch 4 x accum 2) x seq 16
    assert res["tokens_seen"] == 2 * 4 * 2 * 16, res["tokens_seen"]


def test_resume_data_position_with_grad_accum():
    """Run A: 6 steps (grad_accum=2) -> 48 item fetches. Resume from step 3
    (6 batches = 24 fetches consumed): the resumed run's first batch must be
    run A's 7th batch, and losses must match the uninterrupted run."""
    tmp = tempfile.mkdtemp()
    train_bin = make_data(tmp, "train.bin", 8192, seed=1)
    val_bin = make_data(tmp, "val.bin", 256, seed=2)
    track_a = os.path.join(tmp, "track_a.txt")
    track_b = os.path.join(tmp, "track_b.txt")

    mc, tcA = make_cfg(tmp, "runA", train_bin=train_bin, val_bin=val_bin,
                      grad_accum_steps=2, total_steps=6, ckpt_interval=3)
    orig_dl = train_mod.make_dataloader
    train_mod.make_dataloader = make_dataloader_single_worker
    orig = track_getitem(track_a)
    try:
        run_training(mc, tcA, torch.device("cpu"))
    finally:
        untrack_getitem(orig)
        train_mod.make_dataloader = orig_dl
    calls_a = read_track(track_a)
    assert len(calls_a) == 6 * 2 * 4, len(calls_a)

    mc2, tcB = make_cfg(tmp, "runB", train_bin=train_bin, val_bin=val_bin,
                       grad_accum_steps=2, total_steps=6,
                       resume=os.path.join(tcA.ckpt_dir, "runA_step3.pt"))
    train_mod.make_dataloader = make_dataloader_single_worker
    orig = track_getitem(track_b)
    try:
        run_training(mc2, tcB, torch.device("cpu"))
    finally:
        untrack_getitem(orig)
        train_mod.make_dataloader = orig_dl
    calls_b = read_track(track_b)
    # the resume fast-forward skips 6 batches (24 items) before step 4, so
    # the file contains 24 (skip) + 24 (steps 4-6) = 48 entries
    assert len(calls_b) == 6 * 4 + 3 * 2 * 4, len(calls_b)
    # resumed run's first REAL batch (after the skip) == run A's 7th batch
    assert calls_b[24:28] == calls_a[24:28], \
        f"resume data position wrong: {calls_b[24:28]} vs {calls_a[24:28]}"
    # and the full sequence continues exactly where A left off
    assert calls_b[24:36] == calls_a[24:36], "resume data sequence mismatch"

    # losses identical (fp32 CPU, restored data order + RNG)
    def read_losses(d, name):
        out = {}
        with open(os.path.join(d, name + ".jsonl")) as f:
            for line in f:
                e = json.loads(line)
                if "loss" in e:
                    out[e["step"]] = e["loss"]
        return out
    la, lb = read_losses(tcA.log_dir, "runA"), read_losses(tcB.log_dir, "runB")
    for s in (4, 5, 6):
        assert abs(la[s] - lb[s]) < 1e-6, f"loss mismatch at step {s}"


def test_resume_epoch_boundary_straddle():
    """Epoch has 2 batches; grad_accum=3 -> step 1 straddles the boundary
    (2 batches of epoch 0 + 1 batch of epoch 1). Checkpoint at step 1 must
    store batches_in_epoch=1 DIRECTLY; resume must land on epoch 1's 2nd
    batch (run A's 4th batch) and losses must match the uninterrupted run."""
    tmp = tempfile.mkdtemp()
    # 170 tokens / 17 = 10 blocks -> 2 batches per epoch (drop_last)
    train_bin = make_data(tmp, "train.bin", 170, seed=1)
    val_bin = make_data(tmp, "val.bin", 256, seed=2)
    track_a = os.path.join(tmp, "track_a.txt")
    track_b = os.path.join(tmp, "track_b.txt")

    mc, tcA = make_cfg(tmp, "runA", train_bin=train_bin, val_bin=val_bin,
                      grad_accum_steps=3, total_steps=3, ckpt_interval=1)
    orig_dl = train_mod.make_dataloader
    train_mod.make_dataloader = make_dataloader_single_worker
    orig = track_getitem(track_a)
    try:
        run_training(mc, tcA, torch.device("cpu"))
    finally:
        untrack_getitem(orig)
        train_mod.make_dataloader = orig_dl
    calls_a = read_track(track_a)
    assert len(calls_a) == 3 * 3 * 4, len(calls_a)

    # checkpoint at step 1: verify the stored position is the DIRECT count
    ck = torch.load(os.path.join(tcA.ckpt_dir, "runA_step1.pt"),
                    map_location="cpu", weights_only=False)
    assert ck["sampler"]["batches_in_epoch"] == 1, ck["sampler"]
    assert ck["sampler"]["epoch"] == 1, ck["sampler"]

    mc2, tcB = make_cfg(tmp, "runB", train_bin=train_bin, val_bin=val_bin,
                       grad_accum_steps=3, total_steps=3,
                       resume=os.path.join(tcA.ckpt_dir, "runA_step1.pt"))
    train_mod.make_dataloader = make_dataloader_single_worker
    orig = track_getitem(track_b)
    try:
        run_training(mc2, tcB, torch.device("cpu"))
    finally:
        untrack_getitem(orig)
        train_mod.make_dataloader = orig_dl
    calls_b = read_track(track_b)
    # 1 (skip) + 2 steps x 3 micro x 4 = 25 entries... (1 + 24 = 25)
    assert len(calls_b) == 4 + 2 * 3 * 4, len(calls_b)
    # first REAL batch after the skip == run A's 4th batch (E1#1 = items 12:16)
    assert calls_b[4:8] == calls_a[12:16], \
        f"resume after straddle wrong: {calls_b[4:8]} vs {calls_a[12:16]}"
    # full continuation matches (E1#1 .. E4#0)
    assert calls_b[4:28] == calls_a[12:36], "resume data sequence mismatch"

    # losses identical (deterministic fp32 CPU)
    def read_losses(d, name):
        out = {}
        with open(os.path.join(d, name + ".jsonl")) as f:
            for line in f:
                e = json.loads(line)
                if "loss" in e:
                    out[e["step"]] = e["loss"]
        return out
    la, lb = read_losses(tcA.log_dir, "runA"), read_losses(tcB.log_dir, "runB")
    for s in (2, 3):
        assert abs(la[s] - lb[s]) < 1e-6, f"loss mismatch at step {s}"


if __name__ == "__main__":
    test_each_micro_step_uses_distinct_batch()
    test_resume_data_position_with_grad_accum()
    test_resume_epoch_boundary_straddle()
    print("grad accum: all tests passed")
