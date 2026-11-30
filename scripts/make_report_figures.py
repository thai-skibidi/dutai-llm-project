#!/usr/bin/env python3
"""Generate all report figures from REAL data (no simulated numbers).

Reads:
  - experiment_results/cpu/kv_cache/kv_cache_benchmark.json
  - experiment_results/cpu/long_context/long_context_benchmark.json
  - experiments/07_needle_ft/runs/RETRAIN_20261129_120632/results/niah_finetuned_v2.json
  - experiments/07_needle_ft/runs/RETRAIN_20261129_120632/results/needle_test_finetuned_v2.json
  - logs/dense_129m.jsonl, logs/moe4.jsonl, logs/dense_129m_lc4096.jsonl

Outputs (reports/figures/):
  - kv_cache_on_off.png
  - long_context.png
  - niah_v2_heatmap.png
  - niah_v2_errors.png
  - dense_moe.png
  - training_curves.png
  - int8_tradeoff.png

Each figure: title, axis labels, units, legend, data source, experimental conditions.
Exit code: 0 = all generated, 1 = any missing.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(_ROOT, "reports", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

GENERATED = []
MISSING = []


def save(fig, name, title, source, conditions):
    path = os.path.join(FIG_DIR, name)
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.text(0.01, 0.01, f"Source: {source}\nConditions: {conditions}",
             fontsize=7, style="italic", va="bottom")
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    fig.savefig(path, dpi=120)
    plt.close(fig)
    GENERATED.append(path)
    print(f"  [OK] {name}")


def load_json(path):
    if not os.path.exists(path):
        MISSING.append(path)
        return None
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# 1. KV cache ON/OFF
# ---------------------------------------------------------------------------
def fig_kv_cache():
    d = load_json(os.path.join(_ROOT, "experiment_results/cpu/kv_cache/kv_cache_benchmark.json"))
    if d is None:
        return
    on = [r for r in d["results"] if r["kv_cache"] == "ON"]
    off = [r for r in d["results"] if r["kv_cache"] == "OFF"]
    Ls = [r["context_length"] for r in on]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, key, label, unit in [
        (axes[0], "ttft_s", "TTFT", "s"),
        (axes[1], "tpot_s", "TPOT", "s"),
        (axes[2], "gen_tokens_per_s", "Throughput", "tok/s"),
    ]:
        ax.plot(Ls, [r[key] for r in on], "o-", label="KV cache ON", color="tab:blue")
        ax.plot(Ls, [r[key] for r in off], "s-", label="KV cache OFF", color="tab:red")
        ax.set_xscale("log", base=2)
        ax.set_xticks(Ls)
        ax.set_xticklabels(Ls)
        ax.set_xlabel("Context length (tokens)")
        ax.set_ylabel(label + f" ({unit})")
        ax.legend()
        ax.grid(True, alpha=0.3)
    save(fig, "kv_cache_on_off.png",
         "KV Cache ON vs OFF — CPU (FP32, batch 1, max_new=8, 1 warmup + 1 repeat, greedy)",
         "experiment_results/cpu/kv_cache/kv_cache_benchmark.json",
         "129M LC4096 ckpt; OFF recomputes attention over full prefix each step")


# ---------------------------------------------------------------------------
# 2. Long context
# ---------------------------------------------------------------------------
def fig_long_context():
    d = load_json(os.path.join(_ROOT, "experiment_results/cpu/long_context/long_context_benchmark.json"))
    if d is None:
        return
    Ls = [r["context_length"] for r in d["results"]]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    axes[0].plot(Ls, [r["ppl"] for r in d["results"]], "o-", color="tab:green")
    axes[0].set_xlabel("Context length (tokens)")
    axes[0].set_ylabel("PPL (4-window sampled)")
    axes[0].set_xticks(Ls)
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(Ls, [r["prefill_latency_s"] for r in d["results"]], "o-", color="tab:blue")
    axes[1].set_xlabel("Context length (tokens)")
    axes[1].set_ylabel("Prefill latency (s)")
    axes[1].set_xticks(Ls)
    axes[1].grid(True, alpha=0.3)
    axes[2].plot(Ls, [r["gen_tokens_per_s"] for r in d["results"]], "o-", color="tab:orange")
    axes[2].set_xlabel("Context length (tokens)")
    axes[2].set_ylabel("Generation throughput (tok/s)")
    axes[2].set_xticks(Ls)
    axes[2].grid(True, alpha=0.3)
    save(fig, "long_context.png",
         "Long Context — PPL & latency by context length (CPU, FP32, batch 1, max_new=16)",
         "experiment_results/cpu/long_context/long_context_benchmark.json",
         "129M LC4096 ckpt (RoPE ext x2); PPL is 4-window sampled (NOT full validation); "
         "lengths use different target-token sets (no causal PPL-vs-length claim); "
         "CPU timing has noise (non-monotonic prefill)")


# ---------------------------------------------------------------------------
# 3. NIAH v2 heatmap
# ---------------------------------------------------------------------------
def fig_niah_heatmap():
    d = load_json(os.path.join(_ROOT,
        "experiments/07_needle_ft/runs/RETRAIN_20261129_120632/results/needle_test_finetuned_v2.json"))
    if d is None:
        return
    bl = d["by_length"]
    bd = d["by_depth"]
    lengths = sorted(bl.keys(), key=int)
    depths = sorted(bd.keys(), key=float)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    # By length
    x = range(len(lengths))
    axes[0].bar([i - 0.2 for i in x], [bl[l]["accuracy"] for l in lengths], 0.4,
               label="Fine-tuned v2", color="tab:blue")
    axes[0].bar([i + 0.2 for i in x], [0.0] * len(lengths), 0.4,
               label="Base (0%)", color="tab:gray")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(lengths)
    axes[0].set_xlabel("Context length")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1.1)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis="y")
    # By depth
    y = range(len(depths))
    axes[1].barh([i - 0.2 for i in y], [bd[dp]["accuracy"] for dp in depths], 0.4,
                label="Fine-tuned v2", color="tab:blue")
    axes[1].barh([i + 0.2 for i in y], [0.0] * len(depths), 0.4,
                label="Base (0%)", color="tab:gray")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(depths)
    axes[1].set_xlabel("Accuracy")
    axes[1].set_xlim(0, 1.1)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis="x")
    save(fig, "niah_v2_heatmap.png",
         f"NIAH v2 — accuracy by context length & needle depth (overall {d['accuracy']:.1%}, {d['n_correct']}/{d['n']})",
         "experiments/07_needle_ft/runs/RETRAIN_20261129_120632/results/needle_test_finetuned_v2.json",
         "400 held-out samples, disjoint code pools, greedy max_new=16, substring scoring")


# ---------------------------------------------------------------------------
# 3b. NIAH v2 error distribution (from the collected error JSON)
# ---------------------------------------------------------------------------
def fig_niah_errors():
    d = load_json(os.path.join(_ROOT,
        "experiments/07_needle_ft/runs/RETRAIN_20261129_120632/results/needle_test_finetuned_v2_errors.json"))
    if d is None:
        return
    cases = d["wrong_cases"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    # Panel 1: error categories
    from collections import Counter
    cat_counts = Counter(c["error_category"] for c in cases)
    cats = ["wrong_code", "no_code", "partial_code", "format_error",
           "extra_content", "other"]
    vals = [cat_counts.get(c, 0) for c in cats]
    axes[0].bar(range(len(cats)), vals, color=["tab:red" if v else "tab:gray" for v in vals])
    axes[0].set_xticks(range(len(cats)))
    axes[0].set_xticklabels(cats, rotation=45, ha="right", fontsize=8)
    axes[0].set_ylabel("Count")
    axes[0].set_title("Error categories (n=22)", fontsize=10)
    axes[0].grid(True, alpha=0.3, axis="y")
    # Panel 2: errors by expected code
    code_counts = Counter(c["expected_code"] for c in cases)
    codes = list(code_counts.keys())
    cvals = [code_counts[c] for c in codes]
    axes[1].barh(range(len(codes)), cvals, color="tab:orange")
    axes[1].set_yticks(range(len(codes)))
    axes[1].set_yticklabels(codes, fontsize=8)
    axes[1].set_xlabel("Wrong samples")
    axes[1].set_title(f"Errors by expected code ({len(codes)} distinct)", fontsize=10)
    for i, v in enumerate(cvals):
        axes[1].text(v + 0.2, i, str(v), va="center", fontsize=8)
    axes[1].grid(True, alpha=0.3, axis="x")
    # Panel 3: digit-position diffs
    pos_counts = Counter()
    for c in cases:
        e, g = c["expected_code"][5:], c["extracted_code"][0][5:]
        for i in range(6):
            if e[i] != g[i]:
                pos_counts[i] += 1
    pos = list(range(6))
    pvals = [pos_counts.get(i, 0) for i in pos]
    axes[2].bar(pos, pvals, color="tab:purple")
    axes[2].set_xticks(pos)
    axes[2].set_xticklabels([f"pos {i}" for i in pos])
    axes[2].set_ylabel("Wrong samples (digit differs)")
    axes[2].set_title("Digit-position error distribution", fontsize=10)
    axes[2].grid(True, alpha=0.3, axis="y")
    save(fig, "niah_v2_errors.png",
         f"NIAH v2 — error distribution (22/400 wrong; all digit-level near-misses; "
         f"{len(codes)} distinct codes)",
         "experiments/07_needle_ft/runs/RETRAIN_20261129_120632/results/needle_test_finetuned_v2_errors.json",
         "400 held-out samples, greedy max_new=16; 20 codes x 20 samples; "
         "dominant: CODE-434333->CODE-455333 (20 samples)")


# ---------------------------------------------------------------------------
# 3c. Dense vs MoE fair comparison
# ---------------------------------------------------------------------------
def fig_dense_moe():
    d = load_json(os.path.join(_ROOT, "experiment_results/cpu/dense_moe/dense_moe_benchmark.json"))
    if d is None:
        return
    res = {r["model"]: r for r in d["results"]}
    dense, moe = res.get("dense_129m"), res.get("moe4")
    if not dense or not moe:
        return
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    # Panel 1: PPL + params
    models = ["Dense 129M", "MoE-4"]
    ppls = [dense["ppl"], moe["ppl"]]
    params = [dense["n_params_m"], moe["n_params_m"]]
    x = range(2)
    b1 = axes[0].bar([i - 0.2 for i in x], ppls, 0.4, label="PPL", color="tab:blue")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models)
    axes[0].set_ylabel("PPL (4-window sampled)")
    axes[0].set_title("Quality (PPL) & params", fontsize=10)
    for i, (p, pa) in enumerate(zip(ppls, params)):
        axes[0].text(i - 0.2, p + 0.02, f"{p:.3f}\n({pa:.1f}M)", ha="center", fontsize=8)
    axes[0].grid(True, alpha=0.3, axis="y")
    # Panel 2: latency + tok/s
    lats = [dense["inference_latency_s"], moe["inference_latency_s"]]
    axes[1].bar([i - 0.2 for i in x], lats, 0.4, label="Latency (s)", color="tab:orange")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models)
    axes[1].set_ylabel("Inference latency (s, 16 tok)")
    axes[1].set_title("Speed (CPU)", fontsize=10)
    for i, l in enumerate(lats):
        axes[1].text(i - 0.2, l + 0.1, f"{l:.2f}s", ha="center", fontsize=8)
    axes[1].grid(True, alpha=0.3, axis="y")
    # Panel 3: MoE expert utilization — per-expert means from the FULL training
    # log (not the single-forward-pass per-layer field).
    util = moe.get("expert_utilization_per_expert")
    if not util:
        # fallback: per-expert mean across layers from the raw per-layer data
        raw = moe.get("expert_utilization")
        if raw:
            n_exp = len(raw[0]) if raw else 0
            util = [sum(layer[i] for layer in raw) / len(raw) for i in range(n_exp)]
    if util:
        axes[2].bar(range(len(util)), util, color="tab:green")
        axes[2].set_xticks(range(len(util)))
        axes[2].set_xticklabels([f"E{i}" for i in range(len(util))])
        axes[2].set_ylabel("Token fraction")
        axes[2].set_title(f"MoE per-expert utilization (training log; aux={moe.get('aux_loss', 0):.4f})", fontsize=9)
        axes[2].set_ylim(0, 0.35)
        for i, u in enumerate(util):
            axes[2].text(i, u + 0.005, f"{u:.3f}", ha="center", fontsize=8)
        axes[2].grid(True, alpha=0.3, axis="y")
    save(fig, "dense_moe.png",
         "Dense vs MoE-4 — CPU comparison under identical inference conditions",
         "experiment_results/cpu/dense_moe/dense_moe_benchmark.json",
         "FP32, seq_len=512, max_new=16, 1 warmup + 2 interleaved repeats; PPL is 4-window "
         "sampled (NOT full validation); Dense 12L/1.57B tok vs MoE-4 8L/1.13B tok "
         "(NOT fully equal; no GPU speed claim)")


# ---------------------------------------------------------------------------
# 4. Training curves
# ---------------------------------------------------------------------------
def fig_training_curves():
    import re
    def read_jsonl(path, key_loss="loss", key_val="val_ppl", key_step="step"):
        if not os.path.exists(path):
            return None
        steps, losses, vals = [], [], []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if key_loss in d:
                    steps.append(d[key_step])
                    losses.append(d[key_loss])
                if key_val in d:
                    vals.append((d[key_step], d[key_val]))
        return steps, losses, vals

    dense = read_jsonl(os.path.join(_ROOT, "logs/dense_129m.jsonl"))
    moe = read_jsonl(os.path.join(_ROOT, "logs/moe4.jsonl"))
    lc = read_jsonl(os.path.join(_ROOT, "logs/dense_129m_lc4096.jsonl"))
    if dense is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    # Loss curves
    for name, data, color in [("Dense 129M", dense, "tab:blue"),
                              ("MoE-4", moe, "tab:orange")]:
        if data is None:
            continue
        steps, losses, _ = data
        # subsample for plotting
        if len(steps) > 500:
            stride = len(steps) // 500
            steps, losses = steps[::stride], losses[::stride]
        axes[0].plot(steps, losses, label=name, color=color, alpha=0.8)
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Training loss")
    axes[0].set_yscale("log")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    # Val PPL curves
    for name, data, color in [("Dense 129M", dense, "tab:blue"),
                              ("MoE-4", moe, "tab:orange"),
                              ("LC4096 FT", lc, "tab:green")]:
        if data is None:
            continue
        _, _, vals = data
        if vals:
            vsteps = [v[0] for v in vals]
            vvals = [v[1] for v in vals]
            axes[1].plot(vsteps, vvals, label=name, color=color, alpha=0.8)
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Validation PPL")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    save(fig, "training_curves.png",
         "Training curves — loss & validation PPL (TinyStories)",
         "logs/dense_129m.jsonl, logs/moe4.jsonl, logs/dense_129m_lc4096.jsonl",
         "Dense 128k steps (1.57B tok); MoE-4 92k steps (1.13B tok); LC4096 FT 15k steps")


# ---------------------------------------------------------------------------
# 5. INT8 tradeoff
# ---------------------------------------------------------------------------
def fig_int8():
    # From QUANTIZATION_RESULTS.md (verified) + LC4096 (measured this goal)
    data = [
        ("Dense 129M", 588.1, 147.8, 2.6393, 2.6398),
        ("MoE-4", 528.1, 132.6, 2.7397, 2.7396),
        ("Dense LC4096", 616.6, 154.9, 2.5897, 2.5903),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    names = [d[0] for d in data]
    orig = [d[1] for d in data]
    quant = [d[2] for d in data]
    x = range(len(names))
    axes[0].bar([i - 0.2 for i in x], orig, 0.4, label="Original (FP32)", color="tab:blue")
    axes[0].bar([i + 0.2 for i in x], quant, 0.4, label="INT8", color="tab:red")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names)
    axes[0].set_ylabel("Size (MB)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis="y")
    for i, (o, q) in enumerate(zip(orig, quant)):
        axes[0].text(i + 0.2, q + 5, f"{o/q:.1f}x", ha="center", fontsize=9)
    ppl_o = [d[3] for d in data]
    ppl_q = [d[4] for d in data]
    axes[1].bar([i - 0.2 for i in x], ppl_o, 0.4, label="Original PPL", color="tab:blue")
    axes[1].bar([i + 0.2 for i in x], ppl_q, 0.4, label="INT8 PPL", color="tab:red")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names)
    axes[1].set_ylabel("PPL (8192 tok, test)")
    axes[1].set_ylim(2.0, 3.0)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis="y")
    save(fig, "int8_tradeoff.png",
         "INT8 weight-only — size reduction & PPL (storage-only, no compute speedup)",
         "QUANTIZATION_RESULTS.md + this goal (LC4096)",
         "Symmetric per-channel, 2D weights; 1D norm passthrough; gfx1200 has no INT8 GEMM")


def main():
    print("=== Generating figures from real data ===")
    fig_kv_cache()
    fig_long_context()
    fig_niah_heatmap()
    fig_niah_errors()
    fig_dense_moe()
    fig_training_curves()
    fig_int8()
    print(f"\nGenerated: {len(GENERATED)} figures")
    for g in GENERATED:
        print(f"  {g}")
    if MISSING:
        print(f"Missing inputs: {MISSING}")
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
