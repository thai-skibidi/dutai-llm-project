"""step_offset / global_step / finetune_step tests — CPU-only, synthetic data,
fp32 (deterministic).

Covers the fine-tune support:
  1. LR scheduler uses finetune_step (a FRESH warmup + cosine over the
     fine-tune budget), NOT the global step.
  2. The loop limit (total_steps) counts finetune steps.
  3. Checkpoints store BOTH global step and finetune step.
  4. Resume restores BOTH global step and finetune step (LR continues the
     fine-tune schedule, tokens continue).
  5. Backward compatibility: step_offset=0 -> finetune_step == global_step
     (original behavior).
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
        lr=1e-3, min_lr=1e-4, warmup_steps=3, total_steps=10,
        weight_decay=0.1, beta1=0.9, beta2=0.95, grad_clip=1.0,
        precision="fp32", grad_checkpointing=False,
        log_interval=1, val_interval=100, ckpt_interval=5,
        ckpt_dir=os.path.join(tmp, "ckpts"), log_dir=os.path.join(tmp, "logs"),
        resume=None, early_stopping=False, step_offset=0,
    )
    base.update(train_overrides)
    tc = TrainConfig(**base)
    tc._config_name = name
    return mc, tc


def read_entries(log_dir: str, name: str) -> list:
    path = os.path.join(log_dir, name + ".jsonl")
    out = []
    with open(path) as f:
        for line in f:
            e = json.loads(line)
            if "loss" in e:
                out.append(e)
    return out


def make_base_ckpt(tmp: str, train_bin: str, val_bin: str) -> str:
    """Run a base training (step_offset=0) to global step 100 and return the
    checkpoint path at step 100. A fine-tune must RESUME from this checkpoint
    (so start_step == step_offset -> finetune_step starts at 0)."""
    mc, tc = make_cfg(tmp, "base", train_bin=train_bin, val_bin=val_bin,
                     step_offset=0, total_steps=100, ckpt_interval=100)
    run_training(mc, tc, torch.device("cpu"))
    return os.path.join(tc.ckpt_dir, "base_step100.pt")


def test_lr_uses_finetune_step():
    """With step_offset=100 (resumed from the step-100 base checkpoint), the LR
    must follow a FRESH warmup+cosine over the 10-step fine-tune budget
    (lr_at(finetune_step)), NOT the global step (which would be deep in the
    cosine decay, near min_lr)."""
    tmp = tempfile.mkdtemp()
    train_bin = make_data(tmp, "train.bin", 2048, seed=1)
    val_bin = make_data(tmp, "val.bin", 256, seed=2)
    base_ckpt = make_base_ckpt(tmp, train_bin, val_bin)
    mc, tc = make_cfg(tmp, "ft", train_bin=train_bin, val_bin=val_bin,
                     step_offset=100, resume=base_ckpt)
    run_training(mc, tc, torch.device("cpu"))
    entries = read_entries(tc.log_dir, "ft")
    assert len(entries) == 10, f"expected 10 fine-tune steps, got {len(entries)}"
    for e in entries:
        ft = e["finetune_step"]  # post-increment (logged)
        g = e["step"]
        assert g == 100 + ft, f"global step {g} != 100 + finetune {ft}"
        # The LR is set BEFORE step+=1 (pre-increment), so the logged LR at
        # logged finetune_step N is lr_at(N-1) — the same pre-existing
        # convention as the original code (logged "lr" at step N = lr_at(N-1)).
        expected = lr_at(ft - 1, tc)
        assert abs(e["lr"] - expected) < 1e-9, \
            f"LR {e['lr']} != lr_at(finetune_step-1={ft - 1})={expected}"
        # must NOT be lr_at(global_step - 1) (near min_lr for global 100+)
        wrong = lr_at(g - 1, tc)
        assert abs(e["lr"] - wrong) > 1e-5, \
            f"LR {e['lr']} unexpectedly equals lr_at(global_step-1={g - 1})={wrong}"
    # warmup: first logged entry (finetune_step 1) -> LR = lr_at(0) = 1e-3 * 1/3
    assert abs(entries[0]["lr"] - 1e-3 / 3) < 1e-9, \
        f"first LR {entries[0]['lr']} != 1e-3/3"
    print(f"  LR uses finetune_step (10 steps, global 100-109)  PASS")


def test_loop_limit_counts_finetune_steps():
    """total_steps=10 with step_offset=100 (resumed from step 100) -> exactly 10
    fine-tune steps, stopping at global step 109."""
    tmp = tempfile.mkdtemp()
    train_bin = make_data(tmp, "train.bin", 2048, seed=1)
    val_bin = make_data(tmp, "val.bin", 256, seed=2)
    base_ckpt = make_base_ckpt(tmp, train_bin, val_bin)
    mc, tc = make_cfg(tmp, "ft", train_bin=train_bin, val_bin=val_bin,
                     step_offset=100, resume=base_ckpt)
    res = run_training(mc, tc, torch.device("cpu"))
    assert res["stop_reason"] == "completed"
    # 10 fine-tune steps from global 100 -> step counter at 110 (same convention
    # as the original: total_steps=10 from 0 -> final step 10).
    assert res["step"] == 110, f"expected final global step 110, got {res['step']}"
    print(f"  loop limit counts finetune steps (final global {res['step']})  PASS")


def test_checkpoint_stores_both_steps():
    """The checkpoint payload must store BOTH 'step' (global) and
    'finetune_step'."""
    tmp = tempfile.mkdtemp()
    train_bin = make_data(tmp, "train.bin", 2048, seed=1)
    val_bin = make_data(tmp, "val.bin", 256, seed=2)
    base_ckpt = make_base_ckpt(tmp, train_bin, val_bin)
    mc, tc = make_cfg(tmp, "ft", train_bin=train_bin, val_bin=val_bin,
                     step_offset=100, resume=base_ckpt, ckpt_interval=5)
    run_training(mc, tc, torch.device("cpu"))
    ck = torch.load(os.path.join(tc.ckpt_dir, "ft_step105.pt"),
                   map_location="cpu", weights_only=False)
    assert ck["step"] == 105, f"global step {ck['step']} != 105"
    assert ck["finetune_step"] == 5, f"finetune step {ck['finetune_step']} != 5"
    print("  checkpoint stores both steps (global 105, finetune 5)  PASS")


def test_resume_restores_both_steps():
    """Resume from a fine-tune checkpoint (global 105, finetune 5) -> the run
    continues the fine-tune schedule: LR = lr_at(finetune_step), tokens
    continue, and it stops at global step 109 (10 fine-tune steps total)."""
    tmp = tempfile.mkdtemp()
    train_bin = make_data(tmp, "train.bin", 2048, seed=1)
    val_bin = make_data(tmp, "val.bin", 256, seed=2)
    base_ckpt = make_base_ckpt(tmp, train_bin, val_bin)
    mc, tc = make_cfg(tmp, "ft", train_bin=train_bin, val_bin=val_bin,
                     step_offset=100, resume=base_ckpt, ckpt_interval=5)
    run_training(mc, tc, torch.device("cpu"))
    # resume from the step-105 fine-tune checkpoint (finetune step 5)
    mc2, tc2 = make_cfg(tmp, "ft2", train_bin=train_bin, val_bin=val_bin,
                       step_offset=100,
                       resume=os.path.join(tc.ckpt_dir, "ft_step105.pt"))
    res = run_training(mc2, tc2, torch.device("cpu"))
    assert res["stop_reason"] == "completed"
    # resumed from global 105, runs 5 more fine-tune steps -> step counter at 110
    assert res["step"] == 110, f"expected final global step 110, got {res['step']}"
    # tokens: 110 steps worth total (105 restored + 5 new)
    assert res["tokens_seen"] == 110 * tc.global_batch_size * 1 * tc.seq_len, \
        f"tokens_seen {res['tokens_seen']} != 110 steps worth"
    # the resumed run's LR must follow the fine-tune schedule (logged LR at
    # finetune_step N = lr_at(N-1), the pre-existing convention)
    entries = read_entries(tc2.log_dir, "ft2")
    assert len(entries) == 5, f"expected 5 resumed steps (106-110), got {len(entries)}"
    for e in entries:
        expected = lr_at(e["finetune_step"] - 1, tc2)
        assert abs(e["lr"] - expected) < 1e-9, \
            f"resumed LR {e['lr']} != lr_at(finetune_step-1={e['finetune_step'] - 1})"
    print(f"  resume restores both steps (final global {res['step']})  PASS")


def test_backward_compat_step_offset_zero():
    """step_offset=0 (default) -> finetune_step == global_step for every step
    (original behavior preserved)."""
    tmp = tempfile.mkdtemp()
    train_bin = make_data(tmp, "train.bin", 2048, seed=1)
    val_bin = make_data(tmp, "val.bin", 256, seed=2)
    mc, tc = make_cfg(tmp, "orig", train_bin=train_bin, val_bin=val_bin)
    run_training(mc, tc, torch.device("cpu"))
    entries = read_entries(tc.log_dir, "orig")
    assert len(entries) == 10
    for e in entries:
        assert e["finetune_step"] == e["step"], \
            f"step_offset=0: finetune_step {e['finetune_step']} != step {e['step']}"
    print("  backward compat step_offset=0 (finetune_step == step)  PASS")


if __name__ == "__main__":
    test_lr_uses_finetune_step()
    test_loop_limit_counts_finetune_steps()
    test_checkpoint_stores_both_steps()
    test_resume_restores_both_steps()
    test_backward_compat_step_offset_zero()
    print("step_offset: all tests passed")
