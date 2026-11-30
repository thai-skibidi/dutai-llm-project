#!/usr/bin/env python3
"""CPU-only diagnostic for the SFT first-step NaN.

Loads the ORIGINAL pretrained checkpoint (dense_129m_lc4096_final.pt),
reproduces the exact first 4 SFT samples with the exact SFT label masking,
and runs the model forward on CPU in FP32 (with a monkey-patched attention
that uses the MATH backend, since EFFICIENT_ATTENTION is GPU-only).

Checks:
  1. Model weights are finite (no NaN/Inf).
  2. Each layer's output is finite.
  3. Logits are finite.
  4. Loss (CE over valid response targets) is finite.
  5. Compares the result against the current training loss implementation.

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
# The model's attention forces sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION),
# which is GPU-only. On CPU, we replace it with a no-op context manager so
# SDPA falls back to the MATH backend (which works on CPU).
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
model.eval()
print(f"  Model: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params (CPU, FP32)")

# ---- 2. Check the model weights for NaN/Inf ----
print("\n=== Checking model weights for NaN/Inf ===")
n_nan_weights = 0
n_inf_weights = 0
for name, p in model.named_parameters():
    if torch.isnan(p).any():
        n_nan_weights += 1
        print(f"  NaN in {name}")
    if torch.isinf(p).any():
        n_inf_weights += 1
        print(f"  Inf in {name}")
for name, b in model.named_buffers():
    if torch.isnan(b).any():
        n_nan_weights += 1
        print(f"  NaN in buffer {name}")
    if torch.isinf(b).any():
        n_inf_weights += 1
        print(f"  Inf in buffer {name}")
if n_nan_weights == 0 and n_inf_weights == 0:
    print("  All weights and buffers are finite: PASS")
else:
    print(f"  FAIL: {n_nan_weights} NaN, {n_inf_weights} Inf in weights/buffers")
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
    print(f"  Micro-batch {micro}: n_valid={n_valid}, n_ignored={(labels == -100).sum().item()}")

# ---- 4. Run the model forward on CPU in FP32 ----
print("\n=== Running the model forward on CPU (FP32) ===")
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

    # Forward pass (FP32, no autocast)
    with torch.no_grad():
        logits, aux = model(input_ids, track_stats=False)

    # Check the logits
    logits_nan = torch.isnan(logits).any().item()
    logits_inf = torch.isinf(logits).any().item()
    print(f"  Micro-batch {micro}: logits min={logits.min().item():.4f}, max={logits.max().item():.4f}, "
          f"NaN={logits_nan}, Inf={logits_inf}")
    if logits_nan or logits_inf:
        all_finite = False
        print(f"    FAIL: logits are not finite")

    # Check the aux
    aux_nan = torch.isnan(aux).item()
    aux_inf = torch.isinf(aux).item()
    print(f"  Micro-batch {micro}: aux={aux.item():.6f}, NaN={aux_nan}, Inf={aux_inf}")
    if aux_nan or aux_inf:
        all_finite = False
        print(f"    FAIL: aux is not finite")

    # Compute the CE loss (FP32, over valid response targets only)
    ce = torch.nn.functional.cross_entropy(
        logits.reshape(-1, mcfg.vocab_size), labels.reshape(-1), ignore_index=-100
    )
    ce_nan = torch.isnan(ce).item()
    ce_inf = torch.isinf(ce).item()
    print(f"  Micro-batch {micro}: CE loss={ce.item():.4f}, NaN={ce_nan}, Inf={ce_inf}")
    if ce_nan or ce_inf:
        all_finite = False
        print(f"    FAIL: CE loss is not finite")

    # Simulate the training loss accumulation: loss = (ce + aux) / grad_accum_steps
    loss = (ce + aux) / tcfg.grad_accum_steps
    loss_nan = torch.isnan(loss).item()
    loss_inf = torch.isinf(loss).item()
    print(f"  Micro-batch {micro}: loss={loss.item():.4f}, NaN={loss_nan}, Inf={loss_inf}")
    if loss_nan or loss_inf:
        all_finite = False
        print(f"    FAIL: loss is not finite")

# ---- 5. Check the per-layer outputs for NaN/Inf ----
print("\n=== Checking per-layer outputs for NaN/Inf ===")
input_ids, targets, prompt_length, valid_length = batches[0]
with torch.no_grad():
    # Manually run the forward pass layer by layer
    h = model.embed(input_ids)
    for i, block in enumerate(model.blocks):
        h, a = block(h, track_stats=False)
        h_nan = torch.isnan(h).any().item()
        h_inf = torch.isinf(h).any().item()
        if h_nan or h_inf:
            print(f"  Block {i}: FAIL (NaN={h_nan}, Inf={h_inf})")
            all_finite = False
        else:
            print(f"  Block {i}: finite (min={h.min().item():.4f}, max={h.max().item():.4f})")

# ---- 6. Final verdict ----
print("\n=== Verdict ===")
if all_finite:
    print("  RESULT: PASS — all outputs are finite on CPU (FP32)")
    print("  (The NaN in the training is likely due to BF16 overflow in the forward pass")
    print("   or in the CE computation under autocast, not a bug in the data or masking.)")
    sys.exit(0)
else:
    print("  RESULT: FAIL — NaN/Inf detected on CPU (FP32)")
    print("  (This indicates a bug in the data, masking, or model weights.)")
    sys.exit(1)
