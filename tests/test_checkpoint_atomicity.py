"""Checkpoint atomicity tests — CPU-only.

Covers: a failed validation must NOT clobber the previous checkpoint and must
not leave a .tmp file behind.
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
from src.train import run_training, atomic_save, validate_checkpoint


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
        lr=1e-3, min_lr=1e-4, warmup_steps=5, total_steps=3,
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


def test_validation_failure_preserves_old_checkpoint():
    """A corrupt save attempt to an existing checkpoint path must raise,
    leave the old checkpoint intact (still valid), and leave no .tmp file."""
    tmp = tempfile.mkdtemp()
    train_bin = make_data(tmp, "train.bin", 1024, seed=1)
    val_bin = make_data(tmp, "val.bin", 256, seed=2)
    mc, tc = make_cfg(tmp, "atom", train_bin=train_bin, val_bin=val_bin)
    run_training(mc, tc, torch.device("cpu"))
    old = os.path.join(tc.ckpt_dir, "atom_step3.pt")
    assert os.path.exists(old)
    validate_checkpoint(old)  # valid before the attack
    before = open(old, "rb").read()

    # corrupt payload: right keys, wrong model shape
    bad = {
        "model": {"embed.weight": torch.zeros(3, 3)},
        "optimizer": {},
        "step": 99,
        "tokens_processed": 0,
        "lr": 1e-3,
        "model_cfg": mc,
        "train_cfg": tc,
        "rng": {0: {}},
    }
    raised = False
    try:
        atomic_save(bad, old)
    except Exception:
        raised = True
    assert raised, "atomic_save with a corrupt payload must raise"

    # old checkpoint intact (byte-identical) and still valid
    after = open(old, "rb").read()
    assert before == after, "old checkpoint was clobbered by a failed save"
    validate_checkpoint(old)
    # no .tmp left behind
    assert not glob.glob(os.path.join(tc.ckpt_dir, "*.tmp")), "tmp file left behind"


def test_torch_save_write_failure_cleans_tmp():
    """If torch.save itself fails mid-write (e.g. disk full), the partial
    .tmp file must be removed, the old checkpoint must stay intact
    (byte-identical), and the error must propagate."""
    tmp = tempfile.mkdtemp()
    train_bin = make_data(tmp, "train.bin", 1024, seed=1)
    val_bin = make_data(tmp, "val.bin", 256, seed=2)
    mc, tc = make_cfg(tmp, "atom2", train_bin=train_bin, val_bin=val_bin)
    run_training(mc, tc, torch.device("cpu"))
    old = os.path.join(tc.ckpt_dir, "atom2_step3.pt")
    assert os.path.exists(old)
    before = open(old, "rb").read()

    payload = {
        "model": {"embed.weight": torch.zeros(3, 3)},
        "optimizer": {},
        "step": 99,
        "tokens_processed": 0,
        "lr": 1e-3,
        "model_cfg": mc,
        "train_cfg": tc,
        "rng": {0: {}},
    }
    orig_save = torch.save

    def failing_save(payload_, path_, **kw):
        if isinstance(path_, str):
            with open(path_, "wb") as f:
                f.write(b"partial garbage")  # simulate a mid-write failure
            raise OSError("simulated mid-write failure (disk full)")
        return orig_save(payload_, path_, **kw)

    torch.save = failing_save
    raised = False
    try:
        atomic_save(payload, old)
    except OSError:
        raised = True
    finally:
        torch.save = orig_save
    assert raised, "atomic_save with a failing torch.save must raise"

    # old checkpoint intact (byte-identical)
    assert open(old, "rb").read() == before, "old checkpoint was clobbered"
    # no .tmp left behind (partial file cleaned up)
    assert not glob.glob(os.path.join(tc.ckpt_dir, "*.tmp")), "partial tmp left behind"


if __name__ == "__main__":
    test_validation_failure_preserves_old_checkpoint()
    test_torch_save_write_failure_cleans_tmp()
    print("checkpoint atomicity: all tests passed")
