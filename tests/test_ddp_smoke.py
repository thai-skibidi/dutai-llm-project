"""DDP 2-rank smoke test — GPU (NCCL).

Verifies: no deadlock at periodic/best/final checkpoints (all ranks
participate in the collectives), and the checkpoint contains the RNG state
of BOTH ranks.

SKIP policy (per approval constraints): the test skips itself when the GPUs
are busy (e.g. the LLM server is running) so it never contends for GPU
resources. GPU usage is checked via rocm-smi (no CUDA context is created by
this check).
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from src.config import ModelConfig, TrainConfig, save_config
from src.train import validate_checkpoint


def gpu_busy() -> bool:
    """True if either training GPU (0 or 1) has > 50% VRAM allocated
    (checked via rocm-smi without creating a CUDA context)."""
    try:
        out = subprocess.run(
            ["rocm-smi", "--showmemuse"], capture_output=True, text=True, timeout=60
        ).stdout
        busy = False
        for line in out.splitlines():
            for gpu in ("GPU[0]", "GPU[1]"):
                if line.startswith(gpu) and "VRAM%" in line:
                    pct = int(line.split("VRAM%):")[1].strip().split()[0])
                    if pct > 50:
                        busy = True
        return busy
    except Exception:
        return True  # cannot verify -> do not touch the GPUs


def test_ddp_2rank_smoke():
    if not torch.cuda.is_available():
        pytest.skip("no GPU available")
    if gpu_busy():
        pytest.skip("GPUs busy (LLM server or other workload) — not contending for GPU")

    tmp = tempfile.mkdtemp()
    # small synthetic data
    for name, n, seed in (("train.bin", 2048, 1), ("val.bin", 256, 2)):
        rng = np.random.default_rng(seed)
        p = os.path.join(tmp, name)
        rng.integers(0, 100, size=n, dtype=np.uint32).tofile(p)
        with open(p + ".meta.json", "w") as f:
            json.dump({"tokens": n, "source": f"test:{name}"}, f)

    mc = ModelConfig(
        d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16,
        intermediate_size=128, vocab_size=128, max_context=64,
        n_experts=0, expert_intermediate_size=64, top_k=2, aux_loss_coef=0.01,
    )
    tc = TrainConfig(
        train_bin=os.path.join(tmp, "train.bin"), val_bin=os.path.join(tmp, "val.bin"),
        seq_len=16, batch_size=4, grad_accum_steps=1,
        lr=1e-3, min_lr=1e-4, warmup_steps=2, total_steps=4,
        weight_decay=0.1, beta1=0.9, beta2=0.95, grad_clip=1.0,
        precision="bf16", grad_checkpointing=False,
        log_interval=1, val_interval=100, ckpt_interval=2,
        ckpt_dir=os.path.join(tmp, "ckpts"), log_dir=os.path.join(tmp, "logs"),
        resume=None, early_stopping=False,
    )
    cfg_path = os.path.join(tmp, "cfg.yaml")
    save_config(mc, tc, cfg_path)

    repo = os.path.join(os.path.dirname(__file__), "..")
    try:
        proc = subprocess.run(
            ["torchrun", "--nproc_per_node=2", "--master_port=29541",
             "src/train.py", "--config", cfg_path],
            cwd=repo, capture_output=True, text=True, timeout=300,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("DDP smoke test DEADLOCKED (timeout 300s) — checkpoint "
                   "collectives are not deadlock-free")
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, f"DDP run failed (rc={proc.returncode}): {out[-3000:]}"
    assert "FINAL checkpoint" in out, f"no final checkpoint; tail: {out[-2000:]}"

    fin = os.path.join(tc.ckpt_dir, "cfg_final.pt")
    assert os.path.exists(fin), "final checkpoint file missing"
    validate_checkpoint(fin)
    ck = torch.load(fin, map_location="cpu", weights_only=False)
    # RNG state of BOTH ranks must be present
    assert set(ck["rng"].keys()) == {0, 1}, f"rng keys: {set(ck['rng'].keys())}"
    for r in (0, 1):
        for k in ("python", "numpy", "torch_cpu", "torch_cuda"):
            assert k in ck["rng"][r], f"rank {r} rng missing {k}"
    # periodic checkpoint (step 2) also present and valid
    c2 = os.path.join(tc.ckpt_dir, "cfg_step2.pt")
    assert os.path.exists(c2), "periodic checkpoint missing"
    validate_checkpoint(c2)
    assert set(torch.load(c2, map_location="cpu", weights_only=False)["rng"].keys()) == {0, 1}


if __name__ == "__main__":
    test_ddp_2rank_smoke()
    print("ddp smoke: passed")
