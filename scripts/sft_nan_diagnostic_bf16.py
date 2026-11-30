#!/usr/bin/env python3
"""CPU BF16 diagnostic for the SFT first-step NaN.

Loads the ORIGINAL pretrained checkpoint (dense_129m_lc4096_final.pt),
reproduces the exact first 4 SFT samples with the exact SFT label masking,
and runs the model forward on CPU in BF16 (with a monkey-patched attention
that uses the MATH backend, since EFFICIENT_ATTENTION is GPU-only).

Checks:
  1. Model parameters and buffers are finite.
  2. Each layer's output is finite (in BF16).
  3. Logits are finite (in BF16).
  4. CE loss (in FP32) is finite.

CPU-only. No GPU, no training, no optimizer.
Exit code: 0 = all finite, 1 = NaN/Inf detected.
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

# ---- 0. Monkey-patch the attention to use the MATH backend on CPU ----
import contextlib
import src.model.attention as attn_module

if hasattr(attn_module, "sdpa_kernel"):
    attn_module.sdpa_kernel = lambda *a, **kw: contextlib.nullcontext()
    print("  Monkey-patched sdpa_kernel (MATH backend on CPU)")

# ---- 1. Load the config and the ORIGINAL pretrained checkpoint ----
print("=== Loading config and ORIGINAL pretrained checkpoint ===")
mcfg, tcfg = load_config("config/dense_129m_lc4096_sft.yaml")
ck = torch.load("checkpoints/dense_129m_lc4096_final.pt", map_location="cpu", weights_only=False)
model = MiniLLM(mcfg)
model.load_state_dict(ck["model"])
model.train()  # training mode (same as the training path)
model.grad_checkpointing = tcfg.grad_checkpointing  # False for SFT
print(f"  Model: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params (CPU, BF16 autocast)")
print(f"  grad_checkpointing: {model.grad_checkpointing}")

# ---- 2. Check the model parameters and buffers for NaN/Inf ----
print("\n=== Checking model parameters and buffers for NaN/Inf ===")
n_nan_params = 0
n_inf_params = 0
for name, p in model.named_parameters():
    if torch.isnan(p).any():
        n_nan_params += 1
        print(f"  NaN in {name}")
    if torch.isinf(p).any():
        n_inf_params += 1
        print(f"  Inf in {name}")
for name, b in model.named_buffers():
    if torch.isnan(b).any():
        n_nan_params += 1
        print(f"  NaN in buffer {name}")
    if torch.isinf(b).any():
        n_inf_params += 1
        print(f"  Inf in buffer {name}")
if n_nan_params == 0 and n_inf_params == 0:
    print("  All parameters and buffers are finite: PASS")
else:
    print(f"  FAIL: {n_nan_params} NaN, {n_inf_params} Inf in params/buffers")
    sys.exit(1)

# ---- 3. Reproduce the exact first 4 SFT samples with the exact masking ----
print("\n=== Reproducing the exact first 4 SFT samples ===")
ds = SFTDataset(tcfg.train_bin, tcfg.sft_meta, tcfg.seq_len)
gen = torch.Generator().manual_seed(42)
dl = make_sft_dataloader(ds, batch_size=2, shuffle=True, seed=42, generator=gen)

batches = []
for _ in range(2):  # 2 micro-batches x 2 samples = 4 samples
    batches.append(next(iter(dl)))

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

# ---- 4. Run the model forward on CPU in BF16 (autocast) ----
print("\n=== Running the model forward on CPU (BF16 autocast) ===")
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

    # Forward pass (BF16 autocast, same as the training path)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits, aux = model(input_ids, track_stats=True)

    # Check the logits
    logits_nan = torch.isnan(logits).any().item()
    logits_inf = torch.isinf(logits).any().item()
    if logits_nan or logits_inf:
        print(f"  Micro-batch {micro}: FAIL — logits are not finite (NaN={logits_nan}, Inf={logits_inf})")
        all_finite = False
    else:
        print(f"  Micro-batch {micro}: logits min={logits.min().item():.4f}, max={logits.max().item():.4f}, "
              f"NaN=False, Inf=False")

    # Check the aux
    aux_nan = torch.isnan(aux).item()
    aux_inf = torch.isinf(aux).item()
    if aux_nan or aux_inf:
        print(f"  Micro-batch {micro}: FAIL — aux is not finite (NaN={aux_nan}, Inf={aux_inf})")
        all_finite = False
    else:
        print(f"  Micro-batch {micro}: aux={aux.item():.6f}, NaN=False, Inf=False")

    # Compute the CE loss (FP32, over valid response targets only)
    ce = torch.nn.functional.cross_entropy(
        logits.float().reshape(-1, mcfg.vocab_size), labels.reshape(-1), ignore_index=-100
    )
    ce_nan = torch.isnan(ce).item()
    ce_inf = torch.isinf(ce).item()
    if ce_nan or ce_inf:
        print(f"  Micro-batch {micro}: FAIL — CE loss is not finite (NaN={ce_nan}, Inf={ce_inf})")
        all_finite = False
    else:
        print(f"  Micro-batch {micro}: CE loss={ce.item():.4f}, NaN=False, Inf=False")

    # Simulate the training loss accumulation: loss = (ce + aux) / grad_accum_steps
    loss = (ce + aux) / tcfg.grad_accum_steps
    loss_nan = torch.isnan(loss).item()
    loss_inf = torch.isinf(loss).item()
    if loss_nan or loss_inf:
        print(f"  Micro-batch {micro}: FAIL — loss is not finite (NaN={loss_nan}, Inf={loss_inf})")
        all_finite = False
    else:
        print(f"  Micro-batch {micro}: loss={loss.item():.4f}, NaN=False, Inf=False")

# ---- 5. Check the per-layer outputs for NaN/Inf (BF16) ----
print("\n=== Checking per-layer outputs for NaN/Inf (BF16) ===")
input_ids, targets, prompt_length, valid_length = batches[0]
with torch.autocast("cpu", dtype=torch.bfloat16):
    with torch.no_grad():
        h = model.embed(input_ids)
        h_nan = torch.isnan(h).any().item()
        h_inf = torch.isinf(h).any().item()
        if h_nan or h_inf:
            print(f"  Embedding: FAIL (NaN={h_nan}, Inf={h_inf})")
            all_finite = False
        else:
            print(f"  Embedding: finite (min={h.min().item():.4f}, max={h.max().item():.4f})")
        for i, block in enumerate(model.blocks):
            h, a = block(h, track_stats=True)
            h_nan = torch.isnan(h).any().item()
            h_inf = torch.isinf(h).any().item()
            if h_nan or h_inf:
                print(f"  Block {i}: FAIL (NaN={h_nan}, Inf={h_inf})")
                all_finite = False
                break
            else:
                print(f"  Block {i}: finite (min={h.min().item():.4f}, max={h.max().item():.4f})")
        if all_finite:
            h = model.norm(h)
            logits = model.lm_head(h)
            logits_nan = torch.isnan(logits).any().item()
            logits_inf = torch.isinf(logits).any().item()
            if logits_nan or logits_inf:
                print(f"  Logits: FAIL (NaN={logits_nan}, Inf={logits_inf})")
                all_finite = False
            else:
                print(f"  Logits: finite (min={logits.min().item():.4f}, max={logits.max().item():.4f})")

# ---- 6. Final verdict ----
print("\n=== Verdict ===")
if all_finite:
    print("  RESULT: PASS — all outputs are finite on CPU (BF16)")
    print("  (The NaN in the training is likely due to the EFFICIENT_ATTENTION backend")
    print("   on GPU, not the BF16 computation itself.)")
    sys.exit(0)
else:
    print("  RESULT: FAIL — NaN/Inf detected on CPU (BF16)")
    print("  (This indicates a bug in the BF16 computation, not just the GPU backend.)")
    sys.exit(1)
