#!/usr/bin/env python3
"""Package 02 — INT8 Quantization evaluation.
Measures model size, VRAM, throughput, PPL, and output error for INT8-quantized models.
Keeps the original checkpoint intact (read-only).

Outputs: experiment_results/int8/result.json + result.csv
Exit code: 0 = PASS, 1 = FAIL.
"""
import json
import os
import sys
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.model.model import MiniLLM
from src.config import load_config
from src.quant.quantize import dequantize_state_dict, load_quantized


def load_int8_model(int8_ckpt_path, bf16_ckpt_path):
    """Load an INT8 checkpoint (dequantize to BF16) and return (model, model_cfg, dequantize_time_s).
    The INT8 checkpoint has: quant, scales, passthrough, metadata (no model_cfg).
    The model config is loaded from the corresponding BF16 checkpoint.
    NOTE: This is STORAGE-ONLY dequantized inference (not INT8 compute).
    The dequantize time is measured separately (NOT included in inference throughput).
    """
    t0 = time.time()
    # Load the INT8 checkpoint (quant, scales, passthrough, metadata)
    quant, scales, passthrough, metadata = load_quantized(int8_ckpt_path)
    # Dequantize the INT8 weights to get the model weights (float32)
    model_sd = dequantize_state_dict(quant, scales, passthrough)
    dequantize_time = time.time() - t0
    # Load the model config from the corresponding BF16 checkpoint
    ck_bf16 = torch.load(bf16_ckpt_path, map_location="cpu", weights_only=False)
    model_cfg = ck_bf16["model_cfg"]
    # Create the model and load the dequantized weights
    model = MiniLLM(model_cfg)
    model.load_state_dict(model_sd)
    return model, model_cfg, dequantize_time


def evaluate_model(model, model_cfg, device, input_ids, targets, label):
    """Evaluate a single model: PPL, throughput, VRAM.
    Includes a warmup iteration (not timed) and GPU synchronization
    before/after the timed forward to ensure accurate timing.
    """
    model.bfloat16()
    model.to(device)
    model.eval()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    # Warmup (CUDA context init, kernel compilation) — NOT timed
    with torch.no_grad():
        _ = model(input_ids, track_stats=False)
    torch.cuda.synchronize()
    # Timed forward (with GPU sync before and after)
    t0 = time.time()
    with torch.no_grad():
        logits, _ = model(input_ids, track_stats=False)
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    loss = F.cross_entropy(logits.float().view(-1, model_cfg.vocab_size), targets.view(-1))
    ppl = loss.exp().item()
    vram_peak = torch.cuda.max_memory_allocated() / 1e9
    throughput = input_ids.numel() / elapsed
    return {"label": label, "ppl": ppl, "loss": loss.item(), "throughput_tok_s": throughput, "vram_peak_gb": vram_peak}


def main():
    device = torch.device("cuda:0")
    results = []

    # Load eval data (using MMapTextDataset, the actual data loading mechanism)
    from src.data.dataset import MMapTextDataset
    ds = MMapTextDataset("data/tokenized/val.bin", seq_len=512)
    input_ids, targets = ds[0]
    input_ids = input_ids.unsqueeze(0).to(device)
    targets = targets.unsqueeze(0).to(device)

    # BF16 baseline (Dense 129M)
    dense_cfg = load_config("config/dense_129m.yaml")[0]
    ck = torch.load("checkpoints/dense_129m_best.pt", map_location="cpu", weights_only=False)
    model_bf16 = MiniLLM(ck["model_cfg"])
    model_bf16.load_state_dict(ck["model"])
    bf16 = evaluate_model(model_bf16, dense_cfg, device, input_ids, targets, "dense_129m_bf16")
    results.append(bf16)
    print(f"  BF16: PPL={bf16['ppl']:.4f}, throughput={bf16['throughput_tok_s']:.0f} tok/s, VRAM={bf16['vram_peak_gb']:.2f} GB")
    del model_bf16
    torch.cuda.empty_cache()

    # INT8 (Dense 129M) — dequantize to BF16, load model config from BF16 checkpoint
    # NOTE: This is STORAGE-ONLY dequantized inference (not INT8 compute).
    model_int8, dense_cfg, dequantize_time = load_int8_model("checkpoints/dense_129m_best_int8.pt", "checkpoints/dense_129m_best.pt")
    int8 = evaluate_model(model_int8, dense_cfg, device, input_ids, targets, "dense_129m_int8_dequant")
    int8["dequantize_time_s"] = dequantize_time
    results.append(int8)
    print(f"  INT8 (dequantized): PPL={int8['ppl']:.4f}, throughput={int8['throughput_tok_s']:.0f} tok/s, VRAM={int8['vram_peak_gb']:.2f} GB, dequantize={dequantize_time:.2f}s")
    del model_int8
    torch.cuda.empty_cache()

    # INT8 (MoE4) — dequantize to BF16, load model config from BF16 checkpoint
    # NOTE: This is STORAGE-ONLY dequantized inference (not INT8 compute).
    model_moe4_int8, moe4_cfg, dequantize_time_moe4 = load_int8_model("checkpoints/moe4_best_int8.pt", "checkpoints/moe4_best.pt")
    moe4_int8 = evaluate_model(model_moe4_int8, moe4_cfg, device, input_ids, targets, "moe4_int8_dequant")
    moe4_int8["dequantize_time_s"] = dequantize_time_moe4
    results.append(moe4_int8)
    print(f"  MoE4 INT8 (dequantized): PPL={moe4_int8['ppl']:.4f}, throughput={moe4_int8['throughput_tok_s']:.0f} tok/s, VRAM={moe4_int8['vram_peak_gb']:.2f} GB, dequantize={dequantize_time_moe4:.2f}s")
    del model_moe4_int8
    torch.cuda.empty_cache()

    # INT8 (LC 4096) — dequantize to BF16, load model config from LC checkpoint
    # NOTE: This is STORAGE-ONLY dequantized inference (not INT8 compute).
    if os.path.exists("checkpoints/dense_129m_lc4096_final_int8.pt"):
        model_lc_int8, lc_cfg, dequantize_time_lc = load_int8_model("checkpoints/dense_129m_lc4096_final_int8.pt", "checkpoints/dense_129m_lc4096_final.pt")
        lc_int8 = evaluate_model(model_lc_int8, lc_cfg, device, input_ids, targets, "lc4096_int8_dequant")
        lc_int8["dequantize_time_s"] = dequantize_time_lc
        results.append(lc_int8)
        print(f"  LC4096 INT8 (dequantized): PPL={lc_int8['ppl']:.4f}, throughput={lc_int8['throughput_tok_s']:.0f} tok/s, VRAM={lc_int8['vram_peak_gb']:.2f} GB, dequantize={dequantize_time_lc:.2f}s")
        del model_lc_int8
        torch.cuda.empty_cache()
    else:
        print("  LC4096 INT8: SKIPPED (checkpoints/dense_129m_lc4096_final_int8.pt not found)")

    # Output error (BF16 vs INT8 dequantized)
    ck = torch.load("checkpoints/dense_129m_best.pt", map_location="cpu", weights_only=False)
    model_bf16 = MiniLLM(ck["model_cfg"])
    model_bf16.load_state_dict(ck["model"])
    model_bf16.bfloat16()
    model_bf16.to(device)
    model_bf16.eval()
    with torch.no_grad():
        logits_bf16, _ = model_bf16(input_ids, track_stats=False)
    del model_bf16
    torch.cuda.empty_cache()

    model_int8, _, _ = load_int8_model("checkpoints/dense_129m_best_int8.pt", "checkpoints/dense_129m_best.pt")
    model_int8.bfloat16()
    model_int8.to(device)
    model_int8.eval()
    with torch.no_grad():
        logits_int8, _ = model_int8(input_ids, track_stats=False)
    output_error = (logits_bf16.float() - logits_int8.float()).abs().mean().item()
    del model_int8
    torch.cuda.empty_cache()
    print(f"  Output error (BF16 vs INT8 dequantized): {output_error:.6f}")

    # Write results
    out_dir = "experiment_results/int8"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump({"results": results, "output_error": output_error}, f, indent=2)
    with open(os.path.join(out_dir, "result.csv"), "w") as f:
        f.write("label,ppl,loss,throughput_tok_s,vram_peak_gb\n")
        for r in results:
            f.write(f"{r['label']},{r['ppl']:.4f},{r['loss']:.4f},{r['throughput_tok_s']:.0f},{r['vram_peak_gb']:.2f}\n")
        f.write(f"output_error,,{output_error:.6f},,\n")
    print(f"Results written to {out_dir}/")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"RESULT: FAIL — {type(e).__name__}: {e}")
        sys.exit(1)
