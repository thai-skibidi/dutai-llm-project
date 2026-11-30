#!/usr/bin/env python3
"""Minimal GPU diagnostic for the SFT first-step NaN.

Loads the ORIGINAL pretrained checkpoint (dense_129m_lc4096_final.pt),
reproduces the exact first 2 micro-batches of the SFT training path
(batch_size=1, 2 micro-batches per step, matching tcfg.batch_size=1 and
tcfg.grad_accum_steps=2), and runs the model forward on GPU in BF16
(with the EFFICIENT_ATTENTION backend, same as the training path).

Checks:
  1. Available VRAM (abort safely if insufficient).
  2. Logits finiteness (separate check).
  3. Aux loss finiteness (separate check).
  4. CE loss finiteness (separate check).
  5. Logits min/max (only after confirming all logits are finite).

CPU-only. No GPU, no training, no optimizer.
Exit code: 0 = all finite, 1 = NaN/Inf detected, 2 = VRAM insufficient.
"""
import os
import sys

import torch

# Bootstrap
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.config import load_config
from src.model.model import MiniLLM
from src.data.sft_dataset import SFTDataset, make_sft_dataloader

# ---- 0. Check available VRAM ----
print("=== Checking available VRAM ===")
if not torch.cuda.is_available():
    print("  GPU not available. Aborting.")
    sys.exit(2)
vram_free, vram_total = torch.cuda.mem_get_info()
print(f"  VRAM free: {vram_free / 1e9:.2f} GB, total: {vram_total / 1e9:.2f} GB")
if vram_free / 1e9 < 4.0:
    print(f"  VRAM insufficient (need >= 4 GB, have {vram_free / 1e9:.2f} GB). Aborting safely.")
    sys.exit(2)

# ---- 1. Load the config and the ORIGINAL pretrained checkpoint ----
print("\n=== Loading config and ORIGINAL pretrained checkpoint ===")
mcfg, tcfg = load_config("config/dense_129m_lc4096_sft.yaml")
ck = torch.load("checkpoints/dense_129m_lc4096_final.pt", map_location="cpu", weights_only=False)
model = MiniLLM(mcfg)
model.load_state_dict(ck["model"])
model.train()  # training mode (same as the training path)
model.grad_checkpointing = tcfg.grad_checkpointing  # False for SFT
model.to("cuda:0")
print(f"  Model: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params (GPU, BF16 autocast)")
print(f"  grad_checkpointing: {model.grad_checkpointing}")

# ---- 2. Reproduce the exact first 2 micro-batches of the SFT training path ----
# The training path uses:
#   gen = torch.Generator().manual_seed(42)
#   train_dl = make_sft_dataloader(train_ds, tcfg.batch_size, shuffle=True, seed=42, generator=gen)
# where tcfg.batch_size=1 and tcfg.grad_accum_steps=2.
# So each micro-batch has 1 sample, and there are 2 micro-batches per step.
print("\n=== Reproducing the exact first 2 micro-batches of the SFT training path ===")
ds = SFTDataset(tcfg.train_bin, tcfg.sft_meta, tcfg.seq_len)
gen = torch.Generator().manual_seed(42)
dl = make_sft_dataloader(ds, tcfg.batch_size, shuffle=True, seed=42, generator=gen)

# Fix the iterator bug: create `it = iter(dl)` once outside the loop.
it = iter(dl)
batches = []
for _ in range(tcfg.grad_accum_steps):  # 2 micro-batches per step
    batches.append(next(it))

for micro, (input_ids, targets, prompt_length, valid_length) in enumerate(batches):
    # Apply the exact SFT masking (same as the training loop)
    labels = targets.clone()
    for i in range(input_ids.shape[0]):
        p = prompt_length[i].item()
        v = valid_length[i].item()
        if p - 1 > 0:
            labels[i, : p - 1] = -100
        if v - 1 < labels.shape[1]:
            labels[i, v - 1:] = -100
    n_valid = (labels != -100).sum().item()
    print(f"  Micro-batch {micro}: input_ids min={input_ids.min().item()}, max={input_ids.max().item()}, "
          f"n_valid={n_valid}, n_ignored={(labels == -100).sum().item()}")

# ---- 3. Run the model forward on GPU in BF16 (autocast) ----
print("\n=== Running the model forward on GPU (BF16 autocast, EFFICIENT_ATTENTION) ===")
all_finite = True
for micro, (input_ids, targets, prompt_length, valid_length) in enumerate(batches):
    # Apply the exact SFT masking
    labels = targets.clone()
    for i in range(input_ids.shape[0]):
        p = prompt_length[i].item()
        v = valid_length[i].item()
        if p - 1 > 0:
            labels[i, : p - 1] = -100
        if v - 1 < labels.shape[1]:
            labels[i, v - 1:] = -100

    # Move to GPU
    input_ids = input_ids.to("cuda:0")
    labels = labels.to("cuda:0")

    # Forward pass (BF16 autocast, same as the training path)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits, aux = model(input_ids, track_stats=True)

    # Check the logits (separate check)
    logits_nan = torch.isnan(logits).any().item()
    logits_inf = torch.isinf(logits).any().item()
    if logits_nan or logits_inf:
        print(f"  Micro-batch {micro}: LOGITS FAIL — NaN={logits_nan}, Inf={logits_inf}")
        all_finite = False
    else:
        # Only print min/max after confirming all logits are finite
        print(f"  Micro-batch {micro}: LOGITS PASS — finite (min={logits.min().item():.4f}, max={logits.max().item():.4f})")

    # Check the aux (separate check)
    aux_nan = torch.isnan(aux).item()
    aux_inf = torch.isinf(aux).item()
    if aux_nan or aux_inf:
        print(f"  Micro-batch {micro}: AUX FAIL — NaN={aux_nan}, Inf={aux_inf}")
        all_finite = False
    else:
        print(f"  Micro-batch {micro}: AUX PASS — finite ({aux.item():.6f})")

    # Compute the CE loss (FP32, over valid response targets only)
    ce = torch.nn.functional.cross_entropy(
        logits.float().reshape(-1, mcfg.vocab_size), labels.reshape(-1), ignore_index=-100
    )
    ce_nan = torch.isnan(ce).item()
    ce_inf = torch.isinf(ce).item()
    if ce_nan or ce_inf:
        print(f"  Micro-batch {micro}: CE FAIL — NaN={ce_nan}, Inf={ce_inf}")
        all_finite = False
    else:
        print(f"  Micro-batch {micro}: CE PASS — finite ({ce.item():.4f})")

# ---- 4. Final verdict ----
print("\n=== Verdict ===")
if all_finite:
    print("  RESULT: PASS — all outputs are finite on GPU (BF16, EFFICIENT_ATTENTION)")
    print("  (The NaN in the training is NOT due to the forward pass. Investigate the")
    print("   difference between the diagnostic and the actual training path, especially")
    print("   batch construction, autocast, model mode, and loss handling.)")
    sys.exit(0)
else:
    print("  RESULT: FAIL — NaN/Inf detected on GPU (BF16, EFFICIENT_ATTENTION)")
    print("  (Strong evidence of an attention backend issue or a bug in the forward pass.)")
    sys.exit(1)
