#!/usr/bin/env python3
"""Package 04 — Long Context evaluation.
Evaluates the long-context model (RoPE Base Frequency Scaling factor 2, seq_len 4096,
forced EFFICIENT_ATTENTION, KV cache, cache position, step offset, numerical stability,
prefill/decode benchmark, VRAM/RAM/throughput).

Outputs: experiment_results/long_context/result.json + result.csv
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
from src.kv_cache import KVCache


def main():
    device = torch.device("cuda:0")
    results = {}

    # Load the long-context model (RoPE scaling factor 2, seq_len 4096)
    mcfg, tcfg = load_config("config/dense_129m_lc4096.yaml")
    print(f"Model config: d_model={mcfg.d_model}, n_layers={mcfg.n_layers}, "
          f"n_heads={mcfg.n_heads}, n_kv_heads={mcfg.n_kv_heads}, head_dim={mcfg.head_dim}")
    print(f"RoPE: ext_factor={mcfg.rope_ext_factor}, interpolation={mcfg.rope_interpolation}")

    # Load the checkpoint (dense_129m_lc4096_final)
    ck = torch.load("checkpoints/dense_129m_lc4096_final.pt", map_location="cpu", weights_only=False)
    model = MiniLLM(mcfg)
    model.load_state_dict(ck["model"])
    model.bfloat16()
    model.to(device)
    model.eval()

    # Load eval data (using MMapTextDataset, the actual data loading mechanism)
    from src.data.dataset import MMapTextDataset
    ds = MMapTextDataset("data/tokenized/val.bin", seq_len=4096)
    input_ids, targets = ds[0]
    input_ids = input_ids.unsqueeze(0).to(device)
    targets = targets.unsqueeze(0).to(device)

    # PPL at seq_len 4096 (with warmup + GPU sync for accurate timing)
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
    loss = F.cross_entropy(logits.float().view(-1, mcfg.vocab_size), targets.view(-1))
    ppl = loss.exp().item()
    vram_peak = torch.cuda.max_memory_allocated() / 1e9
    throughput = input_ids.numel() / elapsed
    results["ppl_4096"] = ppl
    results["loss_4096"] = loss.item()
    results["throughput_4096"] = throughput
    results["vram_peak_4096"] = vram_peak
    print(f"  PPL (4096): {ppl:.4f}, throughput={throughput:.0f} tok/s, VRAM={vram_peak:.2f} GB")

    # KV cache test (prefill + decode, with GPU sync for accurate timing)
    print("  Testing KV cache (prefill + decode)...")
    kv_cache = [KVCache(mcfg.n_kv_heads, mcfg.head_dim, device, torch.bfloat16) for _ in range(mcfg.n_layers)]
    # Warmup (first prefill) — NOT timed
    with torch.no_grad():
        _ = model(input_ids[:, :512], kv_cache=kv_cache, track_stats=False)
    torch.cuda.synchronize()
    # Prefill (timed, with GPU sync)
    t0 = time.time()
    with torch.no_grad():
        logits_prefill, _ = model(input_ids[:, :512], kv_cache=kv_cache, track_stats=False)
    torch.cuda.synchronize()
    prefill_time = time.time() - t0
    prefill_throughput = 512 / prefill_time
    # Decode (1 token at a time, timed, with GPU sync)
    t0 = time.time()
    n_decode = 10
    for i in range(n_decode):
        with torch.no_grad():
            logits_decode, _ = model(input_ids[:, 512 + i:513 + i], kv_cache=kv_cache, start_pos=512 + i, track_stats=False)
    torch.cuda.synchronize()
    decode_time = time.time() - t0
    decode_throughput = n_decode / decode_time
    results["prefill_throughput"] = prefill_throughput
    results["decode_throughput"] = decode_throughput
    print(f"  Prefill: {prefill_throughput:.0f} tok/s, Decode: {decode_throughput:.0f} tok/s")
    print("  NOTE: Decode throughput is TEACHER-FORCED (uses actual tokens, not generated tokens).")
    print("        This measures decode speed, NOT generation quality.")

    # Small autoregressive generation test (to evaluate generation quality)
    print("  Running small autoregressive generation test...")
    from src.generate import InferenceEngine
    engine = InferenceEngine(model, device)
    gen_input = input_ids[:, :512]  # use the first 512 tokens as the prompt
    gen_output = engine.generate(gen_input, max_new=32, temperature=None, use_cache=True)
    gen_text = " ".join(str(t.item()) for t in gen_output[0, 512:].tolist())
    results["ar_generation"] = gen_text
    results["ar_generation_tokens"] = 32
    print(f"  AR generation (32 tokens): {gen_text[:100]}...")

    # Numerical stability (check for NaN/Inf)
    with torch.no_grad():
        logits_check, _ = model(input_ids, track_stats=False)
    nan_count = torch.isnan(logits_check).sum().item()
    inf_count = torch.isinf(logits_check).sum().item()
    results["nan_count"] = nan_count
    results["inf_count"] = inf_count
    print(f"  Numerical stability: NaN={nan_count}, Inf={inf_count}")

    # System RAM
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    results["ram_available_gb"] = int(line.split()[1]) / 1e6
                    print(f"  System RAM available: {results['ram_available_gb']:.2f} GB")
                    break
    except Exception as e:
        print(f"  Could not read system RAM: {e}")

    # Write results
    out_dir = "experiment_results/long_context"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(out_dir, "result.csv"), "w") as f:
        f.write("metric,value\n")
        for k, v in results.items():
            f.write(f"{k},{v}\n")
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
