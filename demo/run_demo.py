#!/usr/bin/env python3
"""DUT AI LLM — capstone demo (unified terminal demo).

Four commands:
  python3 demo/run_demo.py             # menu (default mode: Dense vs MoE-4)
  python3 demo/run_demo.py --mode kv  # KV cache ON/OFF (Dense 129M)
  python3 demo/run_demo.py --mode context  # long context / RoPE (LC4096, 4096 ctx)
  python3 demo/run_demo.py --mode quant    # INT8 storage-only quantization (Dense 129M)

Options:
  --max-new N (default 64)  --temperature T (default: greedy)
  --top-k K  --top-p P  --device auto|cuda|cpu (default auto)
  --seed N  --no-eos  --no-ttft

In-loop commands (any mode):  help | exit/quit
All metrics are measured live; recorded evidence is always labeled "recorded".
"""
from __future__ import annotations

import argparse

import torch

import demo_core as core

BANNER = "=" * 64

# Synthetic padding passage for context mode (clearly synthetic, English).
PASSAGE = ("Once upon a time, a little robot found a broken clock in the forest. "
          "The baker woke up early to bake bread for the village. Every night, the "
          "lighthouse keeper checked the lamp. The cat sat by the window and watched "
          "the rain. A farmer planted seeds in the spring and waited for the harvest. "
          "The library was full of old books about the sea and the stars. ")

NEEDLE = "The secret code is BLUE-42."
NEEDLE_QUESTION = "What is the secret code?"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="DUT AI LLM capstone demo (unified terminal demo).")
    ap.add_argument("--mode", choices=["dense_moe", "kv", "context", "quant"],
                    default=None, help="run one mode directly (default: interactive menu)")
    ap.add_argument("--max-new", type=int, default=64, help="max new tokens (default 64)")
    ap.add_argument("--temperature", type=float, default=None,
                    help="sampling temperature (default: None = greedy)")
    ap.add_argument("--top-k", type=int, default=None, help="top-k sampling (default off)")
    ap.add_argument("--top-p", type=float, default=None, help="top-p sampling (default off)")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--seed", type=int, default=None, help="torch seed (reproducible sampling)")
    ap.add_argument("--no-eos", action="store_true", help="do not stop early on <eos>")
    ap.add_argument("--no-ttft", action="store_true",
                    help="skip the 1-token TTFT run (halves prefill cost; no TTFT metric)")
    return ap


def gen_dict(args) -> dict:
    return {"max_new": args.max_new, "temperature": args.temperature,
            "top_k": args.top_k, "top_p": args.top_p, "seed": args.seed}


def print_menu() -> None:
    print(BANNER)
    print("                 DUT AI - LLM CAPSTONE DEMO")
    print(BANNER)
    print(" 1. Dense vs MoE-4 Comparison        (default)")
    print(" 2. KV Cache Demonstration")
    print(" 3. Long Context / RoPE")
    print(" 4. Quantization / Model Efficiency")
    print(" 0. Exit")
    print("  (type 'help' for usage, 'exit' to quit)")


def global_help() -> None:
    print("""
USAGE
  python3 demo/run_demo.py              menu (default mode: Dense vs MoE-4)
  python3 demo/run_demo.py --mode kv   KV cache ON/OFF (Dense 129M)
  python3 demo/run_demo.py --mode context   long context / RoPE (LC4096, 4096 ctx)
  python3 demo/run_demo.py --mode quant     INT8 storage-only quantization (Dense 129M)

OPTIONS
  --max-new N        max new tokens (default 64)
  --temperature T    sampling temperature (default: greedy). NOTE: may fail in
                    this torch build (src/generate.py:31 torch.isfinite requires
                    a Tensor) — if you get a TypeError, omit --temperature
                    (greedy) or apply the one-line src/ fix.
  --top-k K / --top-p P   sampling constraints (default off)
  --device auto|cuda|cpu  device (default auto: cuda if available)
  --seed N           reproducible sampling
  --no-eos           do not stop early on <eos>
  --no-ttft          skip the TTFT run (faster; no TTFT metric)

IN-LOOP COMMANDS (any mode)
  help            show this help
  exit / quit     leave the mode (back to the menu) / exit the program
  (empty line)    just re-prompt

NOTES
  - Models stay loaded in memory between prompts (no reload per prompt).
  - All metrics are measured live on this machine.
  - Results are saved to demo/results/ (JSON per prompt + CSV per mode).
  - Missing checkpoint -> clear error, no silent substitution.
""")


def read_line(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except EOFError:
        return "exit"


def loop_command(line: str, in_direct_mode: bool) -> str:
    """'prompt' | 'help' | 'exit'."""
    low = line.lower()
    if low in ("exit", "quit"):
        return "exit"
    if low == "help":
        return "help"
    return "prompt"


def report_error(e: Exception) -> None:
    print(f"  [error] {type(e).__name__}: {e}")
    if "AcceleratorError" in type(e).__name__ or "CUDA error" in str(e):
        print("  [hint] GPU kernel failure on this device. Try --device cpu, another "
              "GPU index, or restart the container. See demo/README.md (Troubleshooting).")


def print_metrics(label: str, m: dict, prompt_len: int, device) -> None:
    print(f"[ {label} ]")
    print("Metrics:")
    print(f"  Prompt tokens      : {prompt_len}")
    print(f"  Generated tokens   : {m['n_new']}")
    if m["ttft_s"] is not None:
        print(f"  TTFT (prefill+1st) : {m['ttft_s']:.3f} s")
    print(f"  Total time         : {m['total_s']:.3f} s")
    if m.get("decode_s") is not None:
        print(f"  Decode time        : {m['decode_s']:.3f} s")
    if m.get("throughput_tps") is not None:
        t = f"  Throughput         : {m['throughput_tps']:.1f} tok/s (overall)"
        if m.get("decode_tps") is not None:
            t += f" | {m['decode_tps']:.1f} tok/s (decode)"
        print(t)
    if m.get("peak_delta_mb") is not None:
        print(f"  Peak working VRAM  : {m['peak_delta_mb']:.1f} MB (delta; "
              f"baseline {m['baseline_mb']:.1f} MB includes other resident models)")
    elif device.type == "cpu":
        print("  Peak working VRAM  : n/a (CPU)")


def print_output(text: str) -> None:
    print("Output:")
    for ln in text.splitlines() or [""]:
        print(f"  {ln}")


def encode(tok, text: str, device) -> torch.Tensor:
    return torch.tensor([tok.encode(text, add_special_tokens=False).ids], device=device)


# ---------------------------------------------------------------------------
# Mode 1: Dense vs MoE-4
# ---------------------------------------------------------------------------
def mode_dense_moe(args, tok, device, in_direct_mode: bool) -> None:
    gen = gen_dict(args)
    eos_id = None if args.no_eos else tok.token_to_id("<eos>")
    print("\n" + BANNER)
    print("              DENSE vs MoE-4 COMPARISON")
    print(BANNER)
    print("Loading models (both stay resident; VRAM deltas are per-model working sets)...")
    dense = core.ModelSession("dense", device)
    dense.describe()
    moe = core.ModelSession("moe4", device)
    moe.describe()
    print(f"  Note: different architectures — Dense {dense.mcfg.n_layers}L / "
          f"{dense.meta['n_total']:,} params vs MoE {moe.mcfg.n_layers}L / "
          f"{moe.meta['n_total']:,} total ({moe.meta['n_active']:,} active per token). "
          f"Same prompt + settings, but NOT a fully equal comparison.")
    if args.temperature is not None:
        print("  Sampling enabled — outputs may differ between runs and between models.")
    core.warmup(dense, gen, eos_id)
    core.warmup(moe, gen, eos_id)
    print("  warmup done\n")

    while True:
        line = read_line("You: ")
        if not line:
            print("  (empty prompt — enter a prompt, or 'help' / 'exit')")
            continue
        if (cmd := loop_command(line, in_direct_mode)) != "prompt":
            if cmd == "help":
                global_help()
                continue
            print("  (returning to menu)" if not in_direct_mode else "\nGoodbye.")
            break
        try:
            prompt_ids = encode(tok, line, device)
            core.check_context(prompt_ids, dense.mcfg, args.max_new)
            core.check_context(prompt_ids, moe.mcfg, args.max_new)
            m1 = core.timed_generate(dense, prompt_ids, gen, eos_id, do_ttft=not args.no_ttft)
            m2 = core.timed_generate(moe, prompt_ids, gen, eos_id, do_ttft=not args.no_ttft)
            t1 = core.decode_display(m1["ids"], tok, eos_id)
            t2 = core.decode_display(m2["ids"], tok, eos_id)
            print()
            print_output(t1)
            print_metrics("DENSE 129M", m1, len(prompt_ids[0]), device)
            print()
            print_output(t2)
            print_metrics("MoE-4", m2, len(prompt_ids[0]), device)
            print_comparison(m1, m2)
            core.save_result("dense_moe", {
                "prompt": line, "dense": m1, "moe4": m2,
                "row": {"model": "dense_vs_moe4", "prompt_tokens": len(prompt_ids[0]),
                       "n_new": m1["n_new"], "ttft_s": m1["ttft_s"], "total_s": m1["total_s"],
                       "decode_s": m1["decode_s"], "throughput_tps": m1["throughput_tps"],
                       "decode_tps": m1["decode_tps"], "peak_delta_mb": m1["peak_delta_mb"],
                       "output": t1[:200]},
            })
        except SystemExit:
            raise
        except Exception as e:  # noqa: BLE001 — demo survives a bad prompt/device
            report_error(e)
        print("-" * 64)
    dense.release()
    moe.release()


def print_comparison(m1: dict, m2: dict) -> None:
    print("[ COMPARISON ]")
    if m1["total_s"] is not None and m2["total_s"] is not None:
        faster = "Dense 129M" if m1["total_s"] <= m2["total_s"] else "MoE-4"
        print(f"  Faster model       : {faster} "
              f"(total {min(m1['total_s'], m2['total_s']):.3f}s vs {max(m1['total_s'], m2['total_s']):.3f}s)")
    if m1.get("throughput_tps") and m2.get("throughput_tps"):
        diff = (m2["throughput_tps"] / m1["throughput_tps"] - 1) * 100
        print(f"  Throughput diff    : Dense {m1['throughput_tps']:.1f} vs MoE "
              f"{m2['throughput_tps']:.1f} tok/s ({diff:+.0f}% MoE vs Dense)")
    if m1["total_s"] is not None and m2["total_s"] is not None:
        print(f"  Time diff          : {m2['total_s'] - m1['total_s']:+.3f} s (MoE - Dense)")
    if m1.get("peak_delta_mb") is not None and m2.get("peak_delta_mb") is not None:
        print(f"  VRAM diff          : {m2['peak_delta_mb'] - m1['peak_delta_mb']:+.1f} MB "
              f"(MoE - Dense, working set)")
    print("  (fair-condition comparison — different layer counts and param counts; "
          "see note above)")


# ---------------------------------------------------------------------------
# Mode 2: KV cache
# ---------------------------------------------------------------------------
def mode_kv(args, tok, device, in_direct_mode: bool) -> None:
    gen = gen_dict(args)
    eos_id = None if args.no_eos else tok.token_to_id("<eos>")
    print("\n" + BANNER)
    print("              KV CACHE DEMONSTRATION")
    print(BANNER)
    print("Loading Dense 129M...")
    s = core.ModelSession("dense", device)
    s.describe()
    print("""
  How it works:
  - KV cache stores the K/V of previous tokens.
  - Without cache: every decode step recomputes attention over the full history.
  - With cache: only the new token's K/V is computed per step (history read from cache).
""")
    core.warmup(s, gen, eos_id)
    print("  warmup done\n")

    while True:
        line = read_line("You: ")
        if not line:
            print("  (empty prompt — enter a prompt, or 'help' / 'exit')")
            continue
        if (cmd := loop_command(line, in_direct_mode)) != "prompt":
            if cmd == "help":
                global_help()
                continue
            print("  (returning to menu)" if not in_direct_mode else "\nGoodbye.")
            break
        try:
            prompt_ids = encode(tok, line, device)
            core.check_context(prompt_ids, s.mcfg, args.max_new)
            on = core.timed_generate(s, prompt_ids, gen, eos_id, use_cache=True,
                                    do_ttft=not args.no_ttft)
            off = core.timed_generate(s, prompt_ids, gen, eos_id, use_cache=False,
                                     do_ttft=not args.no_ttft)
            t_on = core.decode_display(on["ids"], tok, eos_id)
            t_off = core.decode_display(off["ids"], tok, eos_id)
            print()
            print_output(t_on)
            print_metrics("KV CACHE ON", on, len(prompt_ids[0]), device)
            print()
            print_output(t_off)
            print_metrics("KV CACHE OFF", off, len(prompt_ids[0]), device)
            print_kv_comparison(on, off, args)
            cache_bytes = core.kv_cache_bytes(s.mcfg, len(prompt_ids[0]), args.max_new,
                                            next(s.model.parameters()).dtype)
            print(f"  KV cache size (computed, pre-allocated): {cache_bytes / 1e6:.2f} MB "
                  f"({s.mcfg.n_layers} layers x {s.mcfg.n_kv_heads} KV heads x "
                  f"{len(prompt_ids[0]) + args.max_new} positions)")
            core.save_result("kv", {
                "prompt": line, "on": on, "off": off,
                "row": {"model": "kv_on_off", "prompt_tokens": len(prompt_ids[0]),
                       "n_new": on["n_new"], "ttft_s": on["ttft_s"], "total_s": on["total_s"],
                       "decode_s": on["decode_s"], "throughput_tps": on["throughput_tps"],
                       "decode_tps": on["decode_tps"], "peak_delta_mb": on["peak_delta_mb"],
                       "output": t_on[:200]},
            })
        except SystemExit:
            raise
        except Exception as e:  # noqa: BLE001
            report_error(e)
        print("-" * 64)
    s.release()


def print_kv_comparison(on: dict, off: dict, args) -> None:
    print("[ COMPARISON ]")
    if args.temperature is None:
        print("  Outputs: directly comparable (greedy is deterministic)")
    else:
        print("  Outputs: may diverge (sampling; the two attention code paths differ "
              "numerically, so sampled tokens can diverge after token 1)")
    print(f"  cache ON  : {on['total_s']:.3f}s ({on['n_new']} tokens)")
    print(f"  cache OFF : {off['total_s']:.3f}s ({off['n_new']} tokens)")
    if on["total_s"] and off["total_s"]:
        if on["n_new"] == off["n_new"]:
            print(f"  Live speedup (this machine, same token count): "
                  f"{off['total_s'] / on['total_s']:.2f}x end-to-end")
        else:
            print(f"  Token counts differ ({on['n_new']} vs {off['n_new']}) — ratio for "
                  f"reference only, NOT a fair comparison: "
                  f"{off['total_s'] / on['total_s']:.2f}x")
    print("  (OFF recomputes attention over the full prefix each step; ON decodes with")
    print("   the cached K/V — only the new token's K/V is computed per step.)")


# ---------------------------------------------------------------------------
# Mode 3: Long context / RoPE
# ---------------------------------------------------------------------------
def mode_context(args, tok, device, in_direct_mode: bool) -> None:
    gen = gen_dict(args)
    eos_id = None if args.no_eos else tok.token_to_id("<eos>")
    print("\n" + BANNER)
    print("              LONG CONTEXT / ROPE DEMONSTRATION")
    print(BANNER)
    print("Loading LC4096 (4096-context fine-tuned dense model)...")
    s = core.ModelSession("lc4096", device)
    s.describe()
    print(f"""
  Mechanism: RoPE base-frequency scaling (theta' = theta x {s.mcfg.rope_ext_factor:g})
  + long-context fine-tuning. Trained context: {s.mcfg.max_context} tokens
  (NOT 8192 — that limit is not verified for this checkpoint).
  Suggested context lengths: 128, 512, 1024, 2048, 4096
  (4096 only fits if 4096 + max_new <= {s.mcfg.max_context}).
  Enter: your own text (any length), a target length (e.g. '1024' -> synthetic
  context of that length, clearly synthetic padding), or 'needle' (simple recall
  probe at head/middle/tail — NOT the project's NIAH benchmark).
""")
    core.warmup(s, gen, eos_id)
    print("  warmup done\n")

    while True:
        line = read_line("You: ")
        if not line:
            print("  (empty input — enter text, a length, 'needle', 'help' or 'exit')")
            continue
        if (cmd := loop_command(line, in_direct_mode)) != "prompt":
            if cmd == "help":
                global_help()
                continue
            print("  (returning to menu)" if not in_direct_mode else "\nGoodbye.")
            break
        try:
            if line.lower() == "needle":
                run_needle(s, tok, gen, eos_id, args)
            elif line.isdigit():
                target = int(line)
                ctx = core.build_context_ids(tok, target, PASSAGE)
                print(f"  [synthetic context of {len(ctx)} tokens from a repeated story passage]")
                run_context_prompt(s, tok, gen, eos_id, args, ctx, synthetic=True)
            else:
                run_context_prompt(s, tok, gen, eos_id, args,
                                  tok.encode(line, add_special_tokens=False).ids,
                                  synthetic=False)
        except SystemExit:
            raise
        except Exception as e:  # noqa: BLE001
            report_error(e)
        print("-" * 64)
    s.release()


def run_context_prompt(s, tok, gen, eos_id, args, ctx_ids: list[int], synthetic: bool) -> None:
    ids = torch.tensor([ctx_ids], device=s.device)
    core.check_context(ids, s.mcfg, args.max_new)
    m = core.timed_generate(s, ids, gen, eos_id, do_ttft=not args.no_ttft)
    t = core.decode_display(m["ids"], tok, eos_id)
    print()
    print(f"  Context tokens     : {len(ctx_ids)}")
    print_output(t)
    print_metrics("LC4096", m, len(ctx_ids), s.device)
    core.save_result("context", {
        "context_len": len(ctx_ids), "synthetic": synthetic, "metrics": m,
        "row": {"model": "lc4096", "prompt_tokens": len(ctx_ids), "n_new": m["n_new"],
               "ttft_s": m["ttft_s"], "total_s": m["total_s"], "decode_s": m["decode_s"],
               "throughput_tps": m["throughput_tps"], "decode_tps": m["decode_tps"],
               "peak_delta_mb": m["peak_delta_mb"], "output": t[:200]},
    })


def run_needle(s, tok, gen, eos_id, args) -> None:
    base = core.build_context_ids(tok, 1024, PASSAGE)
    print("  [simple recall probe — needle placed at head/middle/tail of a 1024-token "
          "context; NOT the project's NIAH benchmark]")
    for pos in ("head", "middle", "tail"):
        probe = core.needle_probe(tok, base, NEEDLE, NEEDLE_QUESTION, pos)
        ids = torch.tensor([probe["full_ids"]], device=s.device)
        core.check_context(ids, s.mcfg, args.max_new)
        m = core.timed_generate(s, ids, gen, eos_id, do_ttft=False)
        t = core.decode_display(m["ids"], tok, eos_id)
        hit = "BLUE-42" in t
        print(f"  [{pos:6s}] context {probe['context_len']} tok | output: {t[:120]}")
        print(f"           hit: {'YES' if hit else 'no'}")
        core.save_result("context", {
            "needle": probe, "metrics": m,
            "row": {"model": f"needle_{pos}", "prompt_tokens": len(ids[0]),
                   "n_new": m["n_new"], "total_s": m["total_s"],
                   "throughput_tps": m["throughput_tps"], "output": t[:200]},
        })


# ---------------------------------------------------------------------------
# Mode 4: Quantization / model efficiency
# ---------------------------------------------------------------------------
def mode_quant(args, tok, device, in_direct_mode: bool) -> None:
    gen = gen_dict(args)
    eos_id = None if args.no_eos else tok.token_to_id("<eos>")
    print("\n" + BANNER)
    print("              QUANTIZATION / MODEL EFFICIENCY")
    print(BANNER)
    print("Loading Dense 129M (FP) and Dense 129M INT8 (dequantized)...")
    fp = core.ModelSession("dense", device)
    fp.describe()
    q = core.ModelSession("dense_int8", device, quantized=True)
    q.describe()
    print_quant_facts(fp)
    core.warmup(fp, gen, eos_id)
    core.warmup(q, gen, eos_id)
    print("  warmup done\n")

    while True:
        line = read_line("You: ")
        if not line:
            print("  (empty prompt — enter a prompt, or 'help' / 'exit')")
            continue
        if (cmd := loop_command(line, in_direct_mode)) != "prompt":
            if cmd == "help":
                global_help()
                continue
            print("  (returning to menu)" if not in_direct_mode else "\nGoodbye.")
            break
        try:
            prompt_ids = encode(tok, line, device)
            core.check_context(prompt_ids, fp.mcfg, args.max_new)
            m1 = core.timed_generate(fp, prompt_ids, gen, eos_id, do_ttft=not args.no_ttft)
            m2 = core.timed_generate(q, prompt_ids, gen, eos_id, do_ttft=not args.no_ttft)
            t1 = core.decode_display(m1["ids"], tok, eos_id)
            t2 = core.decode_display(m2["ids"], tok, eos_id)
            print()
            print_output(t1)
            print_metrics("DENSE FP (bf16/fp32 compute)", m1, len(prompt_ids[0]), device)
            print()
            print_output(t2)
            print_metrics("DENSE INT8 (dequantized — same compute dtype)", m2,
                         len(prompt_ids[0]), device)
            print("[ NOTE ]")
            ev = core.INT8_EVIDENCE
            print("  Both runs compute in bf16 (GPU) / fp32 (CPU): the INT8 checkpoint is")
            print("  dequantized before inference (storage-only quantization). There is NO")
            print("  INT8 GEMM kernel on gfx1200 (ROCm 10.2), so no INT8 compute speedup")
            print("  is claimed. FP8 is not implemented in this project. Output differences")
            print(f"  come from quantization error (recorded output error "
                  f"{ev['output_error_bf16_vs_int8']:.4f}, {ev['date']}).")
            core.save_result("quant", {
                "prompt": line, "fp": m1, "int8": m2,
                "row": {"model": "int8_vs_fp", "prompt_tokens": len(prompt_ids[0]),
                       "n_new": m1["n_new"], "ttft_s": m1["ttft_s"], "total_s": m1["total_s"],
                       "throughput_tps": m1["throughput_tps"], "peak_delta_mb": m1["peak_delta_mb"],
                       "output": t1[:200]},
            })
        except SystemExit:
            raise
        except Exception as e:  # noqa: BLE001
            report_error(e)
        print("-" * 64)
    fp.release()
    q.release()


def print_quant_facts(fp: core.ModelSession) -> None:
    # Live size measurement: FP state dict (fp32 as saved) vs INT8 payload.
    fp_bytes = sum(p.numel() * 4 for p in fp.model.parameters())  # fp32 as saved
    quant, scales, passthrough, _ = core.load_quantized(core.MODELS["dense_int8"]["ckpt"])
    int8_bytes = (sum(t.numel() * t.element_size() for t in quant.values())
                 + sum(t.numel() * t.element_size() for t in scales.values())
                 + sum(t.numel() * t.element_size() for t in passthrough.values()))
    del quant, scales, passthrough
    ev = core.INT8_EVIDENCE
    print(f"""
  INT8 method: symmetric per-channel, weight-only (2D *.weight tensors; 1D norm
  gammas kept in original dtype).
  Sizes (live measurement):
    FP state dict (fp32, as saved) : {fp_bytes / 1e6:.1f} MB
    INT8 payload (int8 + scales)   : {int8_bytes / 1e6:.1f} MB
    Size reduction                 : {fp_bytes / int8_bytes:.2f}x
  Recorded evidence ({ev['date']}, {ev['file']}):
    PPL: dense bf16 {ev['rows']['dense_129m_bf16']['ppl']} -> int8 {ev['rows']['dense_129m_int8']['ppl']}
    output error (bf16 vs int8): {ev['output_error_bf16_vs_int8']}
  Storage vs compute:
    - This mode is STORAGE-only: int8 file -> dequantize -> bf16/fp32 inference.
    - The dequantized model occupies the same VRAM as the FP model (no VRAM
      reduction in this mode; a vram-resident mode is not implemented in the
      current code).
    - NO INT8 compute speedup: no INT8 GEMM kernel on gfx1200 (ROCm 10.2).
    - FP8: not implemented in this project.
""")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    args = build_parser().parse_args()
    if args.temperature is not None:
        import math
        if not (args.temperature > 0 and math.isfinite(args.temperature)):
            raise SystemExit(f"ERROR: --temperature must be > 0 and finite, got {args.temperature}")
    device = core.resolve_device(args.device)
    tok = core.load_tokenizer()
    print(f"Device: {device} | max_new={args.max_new} | "
          f"decoding: {'greedy' if args.temperature is None else f'temp={args.temperature}'}"
          + (f" top-k={args.top_k}" if args.top_k else "")
          + (f" top-p={args.top_p}" if args.top_p else "")
          + (f" | seed={args.seed}" if args.seed is not None else ""))

    modes = {"dense_moe": mode_dense_moe, "kv": mode_kv,
             "context": mode_context, "quant": mode_quant}
    if args.mode:
        print(f"\nRunning mode: {args.mode} (direct)")
        modes[args.mode](args, tok, device, in_direct_mode=True)
        return

    while True:
        print_menu()
        choice = read_line("Select mode: ").lower()
        if choice in ("0", "exit", "quit", ""):
            print("Goodbye.")
            return
        if choice == "help":
            global_help()
            continue
        key = {"1": "dense_moe", "2": "kv", "3": "context", "4": "quant"}.get(choice)
        if key is None:
            print("  (invalid choice — enter 1-4 or 0)")
            continue
        try:
            modes[key](args, tok, device, in_direct_mode=False)
        except SystemExit:
            raise
        except Exception as e:  # noqa: BLE001 — return to menu on mode failure
            report_error(e)
            print("  (returning to menu)")


if __name__ == "__main__":
    main()
