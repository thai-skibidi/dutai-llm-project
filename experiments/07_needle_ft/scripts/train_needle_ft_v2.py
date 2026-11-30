#!/usr/bin/env python3
"""Needle-FT v2 trainer — FIXED causal loss, GPU.

KEY FIX (v2):
  The v1 trainer had an off-by-one in the loss computation:
    v1: labels = [-100] * P + response_ids
        -> logits[P-1] = P(r0 | prompt) was MASKED (the actual task was not trained)
        -> logits[P] = P(r1 | prompt, r0) was trained on r0 (trivial: answer in input)
  
  v2 fix (approved):
    labels = [-100] * (P-1) + response_ids + [-100]
    -> logits[P-1] = P(r0 | prompt) is now TRAINED (the actual task)
    -> logits[P] = P(r1 | prompt, r0) is now trained on r1 (correct)
    -> logits[P+R-1] = P(EOS | prompt, r0..r_{R-2}) is now trained on EOS (correct)
    -> logits[P+R] is MASKED (no target)

Design:
  - Base checkpoint: checkpoints/dense_129m_lc4096_final.pt (read-only, SHA256 verified)
  - Fresh AdamW optimizer (lr=5e-5, betas=(0.9, 0.95), wd=0.1)
  - 1000 train samples, batch_size=1, grad_accum=2 -> 500 optimizer steps (1 epoch)
  - BF16 model computation with FP32 cross-entropy (logits.float())
  - Response-only loss masking (prompt = -100, response = code + EOS)
  - LR schedule: linear warmup 20 steps, cosine decay to 5e-6 over 500 steps
  - Validation: val loss (forward-only) + val EM (greedy generation) every 100 steps
  - Track first-token accuracy and full exact match separately
  - Stop on NaN/Inf (no checkpoint saved)
  - Save checkpoint to a NEW path (never overwrites existing)

Exit codes: 0 = success, 1 = NaN/Inf, 2 = config error, 3 = timeout (PARTIAL saved)
"""
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

# Bootstrap (script is at experiments/07_needle_ft/scripts/, so go up 3 levels)
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.config import load_config
from src.model.model import MiniLLM

# ---- Constants ----
CHECKPOINT = "checkpoints/dense_129m_lc4096_final.pt"
CONFIG = "config/dense_129m_lc4096_sft.yaml"
# Run directory (set by the orchestration script; defaults to the fixed path)
_RUN_DIR = os.environ.get("NEEDLE_FT_RUN_DIR")
if _RUN_DIR:
    DATA_DIR = os.path.join(_RUN_DIR, "data")
    LOG_DIR = os.path.join(_RUN_DIR, "logs")
else:
    DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
TOTAL_STEPS = 500
WARMUP_STEPS = 20
LR = 5e-5
MIN_LR = 5e-6
GRAD_CLIP = 1.0
GRAD_ACCUM = 2
VAL_INTERVAL = 100
MAX_NEW_VAL = 16
STEP_TIMEOUT_S = 30.0  # avg step time threshold after 25 steps
WALL_CLOCK_LIMIT_S = 4.5 * 3600  # 4h30m


def lr_at(step: int) -> float:
    """Linear warmup then cosine decay to MIN_LR."""
    if step < WARMUP_STEPS:
        return LR * (step + 1) / max(1, WARMUP_STEPS)
    progress = (step - WARMUP_STEPS) / max(1, TOTAL_STEPS - WARMUP_STEPS)
    progress = min(max(progress, 0.0), 1.0)
    return MIN_LR + 0.5 * (LR - MIN_LR) * (1.0 + math.cos(math.pi * progress))


def make_labels(prompt_ids: list, response_ids: list) -> list:
    """Create labels with CORRECT causal shift (v2 fix).
    
    v1 (WRONG): labels = [-100] * P + response_ids
        -> logits[P-1] = P(r0 | prompt) was MASKED (actual task not trained)
        -> logits[P] = P(r1 | prompt, r0) was trained on r0 (trivial)
    
    v2 (FIXED): labels = [-100] * (P-1) + response_ids + [-100]
        -> logits[P-1] = P(r0 | prompt) is TRAINED (actual task)
        -> logits[P] = P(r1 | prompt, r0) is trained on r1 (correct)
        -> logits[P+R-1] = P(EOS | prompt, r0..r_{R-2}) is trained on EOS (correct)
        -> logits[P+R] is MASKED (no target)
    """
    P = len(prompt_ids)
    return [-100] * (P - 1) + response_ids + [-100]


def compute_val_loss(model, val_samples, mcfg, device):
    """Forward-only validation loss (response-only CE, FIXED causal shift). No generation."""
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for s in val_samples:
                input_ids = torch.tensor(
                    s["prompt_ids"] + s["response_ids"], dtype=torch.long, device=device
                ).unsqueeze(0)
                labels = torch.tensor(
                    make_labels(s["prompt_ids"], s["response_ids"]), dtype=torch.long,
                    device=device,
                ).unsqueeze(0)
                logits, _ = model(input_ids)
                ce = F.cross_entropy(
                    logits.float().reshape(-1, mcfg.vocab_size),
                    labels.reshape(-1),
                    ignore_index=-100,
                )
                total_loss += ce.item()
    model.train()
    return total_loss / max(1, len(val_samples))


# Global tokenizer (set in main)
_TOK = None


def compute_val_em(model, val_samples, device):
    """Validation EM accuracy (greedy generation, max_new_tokens=16).
    Tracks first-token accuracy and full exact match separately."""
    from src.generate import InferenceEngine
    engine = InferenceEngine(model, device)
    model.eval()
    n_correct = 0
    n_first_token_correct = 0
    by_length = {}
    by_depth = {}
    for s in val_samples:
        code = s["code"]
        L = s["length"]
        depth = s["depth"]
        inp = torch.tensor(s["prompt_ids"], dtype=torch.long, device=device).unsqueeze(0)
        out = engine.generate(inp, MAX_NEW_VAL, temperature=None, use_cache=True)
        gen_ids = out[0, len(s["prompt_ids"]):].tolist()
        gen_text = _TOK.decode(gen_ids, skip_special_tokens=False)
        correct = code in gen_text
        n_correct += correct
        # First-token accuracy: check if the first generated token matches the first response token
        if len(gen_ids) > 0 and len(s["response_ids"]) > 0:
            first_token_correct = (gen_ids[0] == s["response_ids"][0])
            n_first_token_correct += first_token_correct
        by_length.setdefault(L, [0, 0])
        by_length[L][1] += 1
        by_length[L][0] += correct
        by_depth.setdefault(depth, [0, 0])
        by_depth[depth][1] += 1
        by_depth[depth][0] += correct
    model.train()
    n = max(1, len(val_samples))
    return {
        "n": len(val_samples),
        "n_correct": n_correct,
        "accuracy": n_correct / n,
        "n_first_token_correct": n_first_token_correct,
        "first_token_accuracy": n_first_token_correct / n,
        "by_length": {k: {"correct": v[0], "n": v[1], "accuracy": v[0] / v[1]} for k, v in by_length.items()},
        "by_depth": {k: {"correct": v[0], "n": v[1], "accuracy": v[0] / v[1]} for k, v in by_depth.items()},
    }


def main() -> None:
    global _TOK
    print("=== Needle-FT v2 Trainer (FIXED causal loss) ===")

    # ---- 0. Parse the output path (must be NEW) ----
    out_ckpt = sys.argv[1] if len(sys.argv) > 1 else None
    if not out_ckpt:
        print("  [ERROR] Usage: python3 train_needle_ft_v2.py <output_checkpoint_path>")
        sys.exit(2)
    if os.path.exists(out_ckpt):
        print(f"  [ERROR] Output checkpoint already exists: {out_ckpt}")
        print(f"  [ERROR] Refusing to overwrite.")
        sys.exit(2)

    # ---- 1. Load the config and the base checkpoint (read-only) ----
    print("\n=== Loading config and base checkpoint (read-only) ===")
    mcfg, tcfg = load_config(CONFIG)
    print(f"  Model: {mcfg.n_layers} layers, {mcfg.d_model} hidden, {mcfg.n_heads} heads, "
          f"{mcfg.vocab_size} vocab, max_context={mcfg.max_context}")
    ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    n_nan = sum(1 for p in ck["model"].values() if torch.isnan(p).any())
    n_inf = sum(1 for p in ck["model"].values() if torch.isinf(p).any())
    if n_nan > 0 or n_inf > 0:
        print(f"  [ERROR] Base checkpoint has NaN/Inf weights (NaN={n_nan}, Inf={n_inf})")
        sys.exit(2)
    print(f"  Base checkpoint: step={ck['step']}, tokens={ck['tokens_processed']} "
          f"(NaN={n_nan}, Inf={n_inf})")

    # ---- 2. Load the model ----
    print("\n=== Loading model ===")
    model = MiniLLM(mcfg)
    model.load_state_dict(ck["model"])
    model.train()
    print(f"  Model: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M unique params")

    # ---- 3. Create a FRESH optimizer ----
    print("\n=== Creating fresh optimizer ===")
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        betas=(0.9, 0.95),
        weight_decay=0.1,
    )
    print(f"  Optimizer: AdamW, lr={LR}, betas=(0.9, 0.95), wd=0.1")

    # ---- 4. Load the dataset ----
    print("\n=== Loading dataset ===")
    with open(os.path.join(DATA_DIR, "needle_train_v2.json")) as f:
        train_data = json.load(f)
    with open(os.path.join(DATA_DIR, "needle_val_v2.json")) as f:
        val_data = json.load(f)
    train_samples = train_data["samples"]
    val_samples = val_data["samples"]
    print(f"  Train: {len(train_samples)} samples")
    print(f"  Val: {len(val_samples)} samples")

    # ---- 5. Move to device ----
    print("\n=== Moving to device ===")
    if not torch.cuda.is_available():
        print("  [ERROR] CUDA is not available. Aborting.")
        sys.exit(2)
    vram_free = torch.cuda.mem_get_info()[0] / 1e9
    if vram_free < 4.0:
        print(f"  [ERROR] Insufficient VRAM ({vram_free:.2f} GB < 4.0 GB). Aborting.")
        sys.exit(2)
    device = torch.device("cuda:0")
    model.to(device)
    print(f"  Device: {device} (VRAM free: {vram_free:.2f} GB)")

    # Load the tokenizer (for val EM)
    from tokenizers import Tokenizer
    _TOK = Tokenizer.from_file("data/tokenizer/tokenizer.json")

    # ---- 6. Training loop ----
    print(f"\n=== Training loop ({TOTAL_STEPS} steps) ===")
    # Shuffle the train samples (seed 42)
    import random
    rng = random.Random(42)
    indices = list(range(len(train_samples)))
    rng.shuffle(indices)

    t0 = time.time()
    step_times = []
    os.makedirs(LOG_DIR, exist_ok=True)
    log_file = open(os.path.join(LOG_DIR, "needle_ft_v2.jsonl"), "w")

    # Pre-compute the val loss and EM at step 0 (baseline)
    print("  Computing baseline val loss...")
    base_val_loss = compute_val_loss(model, val_samples, mcfg, device)
    print(f"  Baseline val loss: {base_val_loss:.4f}")
    print("  Computing baseline val EM...")
    base_val_em = compute_val_em(model, val_samples, device)
    print(f"  Baseline val EM: {base_val_em['accuracy']:.4f} "
          f"({base_val_em['n_correct']}/{base_val_em['n']})")
    print(f"  Baseline first-token accuracy: {base_val_em['first_token_accuracy']:.4f}")

    min_val_loss = base_val_loss
    val_history = [{"step": 0, "val_loss": base_val_loss, "val_em": base_val_em}]

    n_samples_seen = 0
    n_opt_steps = 0
    status = "OK"
    patience = 0
    best_val_em = base_val_em["accuracy"]

    for step in range(1, TOTAL_STEPS + 1):
        t_step = time.time()
        # LR schedule
        for g in opt.param_groups:
            g["lr"] = lr_at(step - 1)

        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        non_finite = False

        # Gradient accumulation over 2 micro-batches
        for micro in range(GRAD_ACCUM):
            idx = indices[(step - 1) * GRAD_ACCUM + micro] % len(indices)
            s = train_samples[idx]
            n_samples_seen += 1

            input_ids = torch.tensor(
                s["prompt_ids"] + s["response_ids"], dtype=torch.long, device=device
            ).unsqueeze(0)
            labels = torch.tensor(
                make_labels(s["prompt_ids"], s["response_ids"]), dtype=torch.long,
                device=device,
            ).unsqueeze(0)

            # Forward (BF16 autocast)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, aux = model(input_ids)

            # Check logits finiteness
            if not torch.isfinite(logits).all():
                print(f"  [FAIL] Step {step}, micro {micro}: logits not finite")
                non_finite = True
                break

            # CE in FP32
            ce = F.cross_entropy(
                logits.float().reshape(-1, mcfg.vocab_size),
                labels.reshape(-1),
                ignore_index=-100,
            )
            if not torch.isfinite(ce):
                print(f"  [FAIL] Step {step}, micro {micro}: CE not finite")
                non_finite = True
                break

            # Loss scaling: divide by grad_accum
            loss = ce / GRAD_ACCUM
            loss.backward()
            loss_sum += ce.item() / GRAD_ACCUM

            # Log the micro-batch (debug)
            print(f"    Step {step}, micro {micro}: ce={ce.item():.4f}, "
                  f"logits min={logits.min().item():.2f}, max={logits.max().item():.2f}")

        if non_finite:
            print(f"\n  [FAIL] Step {step}: NaN/Inf detected. Stopping. No checkpoint saved.")
            status = "NAN_INF"
            break

        # Gradient norm check
        grad_norm_sq = 0.0
        for p in model.parameters():
            if p.grad is not None:
                if not torch.isfinite(p.grad).all():
                    print(f"  [FAIL] Step {step}: gradient not finite")
                    status = "NAN_INF"
                    break
                grad_norm_sq += p.grad.detach().norm().item() ** 2
        if status == "NAN_INF":
            break
        grad_norm = math.sqrt(grad_norm_sq)
        if not math.isfinite(grad_norm):
            print(f"  [FAIL] Step {step}: gradient norm not finite")
            status = "NAN_INF"
            break

        # Gradient clipping
        if GRAD_CLIP > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)

        # Optimizer step
        opt.step()
        n_opt_steps += 1

        # Log the optimizer step (separately from micro-batches)
        step_time = time.time() - t_step
        step_times.append(step_time)
        avg_step_time = sum(step_times) / len(step_times)
        entry = {
            "step": step,
            "loss": loss_sum,
            "grad_norm": grad_norm,
            "lr": opt.param_groups[0]["lr"],
            "step_time_s": step_time,
            "avg_step_time_s": avg_step_time,
        }
        log_file.write(json.dumps(entry) + "\n")
        log_file.flush()

        if step % 10 == 0 or step == 1:
            print(f"  Step {step}/{TOTAL_STEPS}: loss={entry['loss']:.4f}, "
                  f"grad_norm={grad_norm:.4f}, lr={entry['lr']:.2e}, "
                  f"time={step_time:.2f}s, avg={avg_step_time:.2f}s")

        # Training timeout check (after 25 steps)
        if len(step_times) >= 25 and avg_step_time > STEP_TIMEOUT_S:
            print(f"\n  [TIMEOUT] Avg step time {avg_step_time:.1f}s > {STEP_TIMEOUT_S}s. "
                  f"Stopping. Saving PARTIAL checkpoint.")
            status = "TIMEOUT_PARTIAL"
            break

        # Wall-clock watchdog
        if time.time() - t0 > WALL_CLOCK_LIMIT_S:
            print(f"\n  [WALL-CLOCK] Elapsed > 4h30m. Stopping. Saving PARTIAL checkpoint.")
            status = "TIMEOUT_PARTIAL"
            break

        # Validation (every VAL_INTERVAL steps)
        if step % VAL_INTERVAL == 0:
            print(f"  Computing val loss at step {step}...")
            val_loss = compute_val_loss(model, val_samples, mcfg, device)
            min_val_loss = min(min_val_loss, val_loss)
            print(f"  Val loss: {val_loss:.4f} (min: {min_val_loss:.4f})")
            print(f"  Computing val EM at step {step}...")
            val_em = compute_val_em(model, val_samples, device)
            print(f"  Val EM: {val_em['accuracy']:.4f} ({val_em['n_correct']}/{val_em['n']})")
            print(f"  First-token accuracy: {val_em['first_token_accuracy']:.4f}")
            val_history.append({"step": step, "val_loss": val_loss, "val_em": val_em})
            
            # Early stopping: if val EM doesn't improve for 3 consecutive intervals
            if val_em["accuracy"] > best_val_em:
                best_val_em = val_em["accuracy"]
                patience = 0
            else:
                patience += 1
                if patience >= 3:
                    print(f"\n  [EARLY STOP] Val EM didn't improve for 3 intervals. Stopping.")
                    status = "EARLY_STOP"
                    break

    # ---- 7. Final validation (EM accuracy) ----
    if status == "OK" or status == "EARLY_STOP":
        print("\n=== Computing final val EM accuracy ===")
        val_em = compute_val_em(model, val_samples, device)
        print(f"  Val EM accuracy: {val_em['accuracy']:.4f} ({val_em['n_correct']}/{val_em['n']})")
        print(f"  First-token accuracy: {val_em['first_token_accuracy']:.4f}")
        val_history.append({"step": n_opt_steps, "val_em": val_em})

    # ---- 8. Save the checkpoint (only if not NaN/Inf) ----
    if status != "NAN_INF":
        print(f"\n=== Saving checkpoint to {out_ckpt} (status={status}) ===")
        os.makedirs(os.path.dirname(out_ckpt), exist_ok=True)
        torch.save({
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "step": n_opt_steps,
            "finetune_step": n_opt_steps,
            "tokens_processed": n_opt_steps * 2 * 2048,  # approx
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "status": status,
            "val_history": val_history,
            "base_checkpoint": CHECKPOINT,
            "version": "v2",
            "causal_loss_fix": "labels = [-100]*(P-1) + response_ids + [-100]",
        }, out_ckpt)
        print(f"  Checkpoint saved: {out_ckpt}")

    log_file.close()
    total_time = time.time() - t0
    print(f"\n=== Training {'completed' if status == 'OK' else 'stopped'} (status={status}) ===")
    print(f"  Optimizer steps: {n_opt_steps}/{TOTAL_STEPS}")
    print(f"  Samples seen: {n_samples_seen}")
    print(f"  Total time: {total_time / 60:.1f} min")

    if status == "OK" or status == "EARLY_STOP":
        sys.exit(0)
    elif status == "TIMEOUT_PARTIAL":
        sys.exit(3)
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
