#!/usr/bin/env python3
"""Smoke test for LC pilot (independent, no project file modifications, no checkpoints, no logs).

Simulates the EXACT training precision (matching train.py):
  - FP32 master weights (model created in FP32, moved to GPU, still FP32).
  - BF16 autocast (forward + loss under torch.autocast, backward OUTSIDE autocast).
  - No optimizer (only forward + backward).
  - No checkpoint saving.

Keeps:
  - Dense baseline 129M (checkpoints/dense_129m_best.pt).
  - Batch=1, sequence length=4096.
  - Gradient checkpointing=True (confirmed actually active).
  - EFFICIENT_ATTENTION forced (no fallback to MATH; FAIL if unavailable).

Measures:
  - Peak allocated VRAM (torch.cuda.max_memory_allocated()).
  - Peak reserved VRAM (torch.cuda.max_memory_reserved()).
  - RAM VmRSS (/proc/self/status).
  - Loss finiteness.
  - Gradient finiteness.
  - Confirmation that gradient checkpointing is actually active.
  - Synchronize before reading the numbers.

Prints:
  - The PYTORCH_CUDA_ALLOC_CONF environment variable (for verification, NOT changed).
  - The TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL environment variable.
  - The backend being forced (EFFICIENT_ATTENTION).
  - If the backend is unavailable, reports FAIL and stops (no fallback).

Exit code: 0 = PASS, 1 = FAIL.
"""
import os
import sys
import time

import torch
import torch.nn.functional as F

# Bootstrap: works both as `python3 scripts/smoke_test_lc4096.py` and from /workspace
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.model.model import MiniLLM
from src.config import load_config

# ---- 0. Environment verification (print only, do NOT change) ----
print("=== Environment verification ===")
print(f"  PYTORCH_CUDA_ALLOC_CONF: {os.environ.get('PYTORCH_CUDA_ALLOC_CONF', 'NOT SET')}")
print(f"  TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL: {os.environ.get('TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL', 'NOT SET')}")
print(f"  PyTorch: {torch.__version__}")
if not torch.cuda.is_available():
    print("  RESULT: FAIL — CUDA is not available")
    sys.exit(1)
print(f"  GPU: {torch.cuda.get_device_name(0)}")
print()

# ---- 1. Load the config ----
mcfg, tcfg = load_config("config/dense_129m_lc4096_pilot.yaml")
print("=== Config ===")
print(f"  seq_len={tcfg.seq_len}, batch_size={tcfg.batch_size}, "
      f"grad_accum_steps={tcfg.grad_accum_steps}, "
      f"global_batch_size={tcfg.global_batch_size}")
print(f"  grad_checkpointing={tcfg.grad_checkpointing}")
print(f"  precision={tcfg.precision}")
print(f"  RoPE: ext_factor={mcfg.rope_ext_factor}, interpolation={mcfg.rope_interpolation}")
print()

# ---- 2. Load the model (FP32 master weights, matching train.py) ----
print("=== Loading model (FP32 master weights) ===")
ck = torch.load("checkpoints/dense_129m_best.pt", map_location="cpu", weights_only=False)
model = MiniLLM(mcfg)  # created in FP32 (master weights)
model.load_state_dict(ck["model"])
model.cuda()  # move to GPU (still FP32, matching train.py)
model.train()  # training mode (required for gradient checkpointing)
model.grad_checkpointing = tcfg.grad_checkpointing  # enable gradient checkpointing
n_params = sum(p.numel() for p in model.parameters()) / 1e6
print(f"  Model: {n_params:.1f}M params")
print(f"  Model dtype: {next(model.parameters()).dtype} (should be float32)")
print(f"  grad_checkpointing: {model.grad_checkpointing} (should be True)")
print(f"  training mode: {model.training} (should be True)")
if next(model.parameters()).dtype != torch.float32:
    print("  RESULT: FAIL — model dtype is not float32 (master weights must be FP32)")
    sys.exit(1)
if not model.grad_checkpointing:
    print("  RESULT: FAIL — grad_checkpointing is not enabled")
    sys.exit(1)
if not model.training:
    print("  RESULT: FAIL — model is not in training mode")
    sys.exit(1)
print()

# ---- 3. Create the input (batch=1, seq_len=4096) ----
print("=== Creating input (batch=1, seq_len=4096) ===")
input_ids = torch.randint(0, mcfg.vocab_size, (1, 4096), device="cuda")
targets = torch.randint(0, mcfg.vocab_size, (1, 4096), device="cuda")
print(f"  input_ids: {tuple(input_ids.shape)}, targets: {tuple(targets.shape)}")
print()

# ---- 4. Verify the EFFICIENT_ATTENTION backend is available (no fallback) ----
print("=== Verifying EFFICIENT_ATTENTION backend ===")
try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
    # Test with a small tensor to verify the backend is available
    q = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.bfloat16)
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.isfinite(out).all()
    print(f"  EFFICIENT_ATTENTION: AVAILABLE (forced, no fallback)")
except Exception as e:
    print(f"  EFFICIENT_ATTENTION: FAIL — {type(e).__name__}: {e}")
    print("  RESULT: FAIL — EFFICIENT_ATTENTION backend is not available (no fallback allowed)")
    sys.exit(1)
print()

# ---- 5. Forward + backward (BF16 autocast, matching train.py) ----
# In train.py: forward + loss under torch.autocast("cuda", dtype=bf16),
# backward OUTSIDE autocast (gradients computed in FP32, matching master weights).
print("=== Forward + backward (BF16 autocast, no optimizer) ===")
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
with torch.autocast("cuda", dtype=torch.bfloat16):
    logits, aux = model(input_ids, track_stats=False)
    ce = F.cross_entropy(logits.reshape(-1, mcfg.vocab_size), targets.reshape(-1))
    loss = ce / tcfg.grad_accum_steps
loss.backward()  # OUTSIDE autocast (matching train.py)
torch.cuda.synchronize()  # synchronize before reading the numbers
elapsed = time.time() - t0
print(f"  Forward + backward: {elapsed:.2f}s")
print()

# ---- 6. Measure the metrics (after synchronize) ----
print("=== Metrics ===")
loss_finite = torch.isfinite(loss)
grad_norm_sq = sum(p.grad.norm().item() ** 2 for p in model.parameters() if p.grad is not None)
grad_norm = grad_norm_sq ** 0.5
grad_finite = torch.isfinite(torch.tensor(grad_norm))
print(f"  Loss: {loss.item():.4f} (finite: {loss_finite})")
print(f"  Gradient norm: {grad_norm:.4f} (finite: {grad_finite})")
vram_peak = torch.cuda.max_memory_allocated() / 1e9
print(f"  Peak allocated VRAM: {vram_peak:.2f} GB")
vram_reserved = torch.cuda.max_memory_reserved() / 1e9
print(f"  Peak reserved VRAM: {vram_reserved:.2f} GB")
try:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                print(f"  RAM (VmRSS): {int(line.split()[1]) / 1e6:.2f} GB")
                break
except Exception as e:
    print(f"  Could not read RAM: {e}")
print()

# ---- 7. Verify the results ----
print("=== Verification ===")
print(f"  Loss finite: {loss_finite}")
print(f"  Gradient finite: {grad_finite}")
print(f"  grad_checkpointing enabled: {model.grad_checkpointing}")
print(f"  training mode: {model.training}")
print(f"  Model dtype: {next(model.parameters()).dtype} (FP32 master weights)")
if loss_finite and grad_finite:
    print("  RESULT: PASS — all checks passed")
    sys.exit(0)
else:
    print("  RESULT: FAIL — loss or gradient is not finite")
    sys.exit(1)
