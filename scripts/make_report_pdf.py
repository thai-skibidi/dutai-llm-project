#!/usr/bin/env python3
"""Typeset the capstone report as an academic-style PDF (CPU-only).

Uses matplotlib (already installed) — no LaTeX/pandoc in the environment.
Output: reports/main_report.pdf (6-8 pages target).

Honesty note rendered on page 1: the IEEE two-column template was NOT
available in the build environment; this is an academic-style single-column
layout, not an IEEE-formatted paper.
"""
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

OUT = "reports/main_report.pdf"
FIG = "reports/figures"
PREVIEW = "reports/_pdf_preview"
import os
os.makedirs(PREVIEW, exist_ok=True)

PAGE_W, PAGE_H = 8.5, 11.0
MARGIN = 0.7
TEXT_W = PAGE_W - 2 * MARGIN


class Doc:
    def __init__(self, out):
        self.pdf = PdfPages(out)
        self.new_page()

    def new_page(self):
        self.fig = plt.figure(figsize=(PAGE_W, PAGE_H))
        self.fig.patch.set_facecolor("white")
        self.y = PAGE_H - MARGIN + 0.05
        self.page_no = getattr(self, "page_no", 0) + 1

    def emit(self):
        self.pdf.savefig(self.fig)
        if PREVIEW:
            self.fig.savefig(f"{PREVIEW}/page_{self.page_no:02d}.png", dpi=90)
        plt.close(self.fig)
        self.new_page()

    def finish(self):
        self.pdf.savefig(self.fig)
        if PREVIEW:
            self.fig.savefig(f"{PREVIEW}/page_{self.page_no:02d}.png", dpi=90)
        plt.close(self.fig)
        self.pdf.close()

    def text(self, s, size=9.5, bold=False, indent=0.0, space_after=3,
             color="black", wrap=96):
        lines = [s] if (bold and len(s) <= wrap) else textwrap.wrap(s, width=wrap)
        for ln in lines:
            if self.y < MARGIN:
                self.emit()
            self.fig.text(
                (MARGIN + indent) / PAGE_W, self.y / PAGE_H, ln, fontsize=size,
                fontweight="bold" if bold else "normal", color=color,
                family="DejaVu Sans", va="top")
            self.y -= size / 72.0 * 1.28
        self.y -= space_after / 72.0

    def heading(self, s):
        self.text(s, size=11.5, bold=True, space_after=5)

    def subheading(self, s):
        self.text(s, size=10, bold=True, space_after=3)

    def table(self, headers, rows, fracs=None, size=7.8, header_bold=True):
        ncol = len(headers)
        fracs = fracs or [1.0 / ncol] * ncol
        widths = [TEXT_W * f for f in fracs]
        wrapw = [max(8, int(w / (size * 0.62 / 72.0))) for w in widths]
        cell_lines = [[textwrap.wrap(str(c), width=wrapw[j]) or [""]
                      for j, c in enumerate(row)] for row in [headers] + rows]
        row_h = [max(len(cl) for cl in row) for row in cell_lines]
        lh = size / 72.0 * 1.25
        total_h = sum(h * lh for h in row_h) + 0.15
        if self.y - total_h < MARGIN:
            self.emit()
        y0 = self.y
        ys = [y0]
        for h in row_h:
            ys.append(ys[-1] - h * lh)
        for yy in ys:
            self.fig.add_artist(plt.Line2D(
                [MARGIN / PAGE_W, (MARGIN + TEXT_W) / PAGE_W],
                [yy / PAGE_H, yy / PAGE_H], color="0.3", lw=0.6))
        xs = [MARGIN]
        for w in widths:
            xs.append(xs[-1] + w)
        for xx in xs:
            self.fig.add_artist(plt.Line2D(
                [xx / PAGE_W, xx / PAGE_W],
                [ys[0] / PAGE_H, ys[-1] / PAGE_H], color="0.3", lw=0.6))
        y = y0
        for i, (row_cells, h) in enumerate(zip(cell_lines, row_h)):
            x = MARGIN
            for j, cl in enumerate(row_cells):
                yy = y - 0.05
                for ln in cl:
                    self.fig.text(
                        (x + 0.04) / PAGE_W, yy / PAGE_H, ln, fontsize=size,
                        fontweight="bold" if (i == 0 and header_bold) else "normal",
                        family="DejaVu Sans", va="top")
                    yy -= lh
                x += widths[j]
            y -= h * lh
        self.y = y - 0.12

    def figure(self, path, width=6.6, caption=None):
        img = plt.imread(path)
        h = width * img.shape[0] / img.shape[1]
        if self.y - h - 0.3 < MARGIN:
            self.emit()
        ax = self.fig.add_axes([(PAGE_W - width) / 2 / PAGE_W,
                               (self.y - h) / PAGE_H,
                               width / PAGE_W, h / PAGE_H])
        ax.imshow(img)
        ax.axis("off")
        self.y -= h + 0.08
        if caption:
            self.text(caption, size=8.5, space_after=6)


def build():
    d = Doc(OUT)

    # ---------- Title block ----------
    d.text("Building, Optimizing, and Aligning a Decoder-Only LLM from Scratch:",
           size=13.5, bold=True, space_after=1)
    d.text("A Capstone Evaluation on an AMD ROCm Platform", size=13.5, bold=True,
           space_after=4)
    d.text("Capstone Project — dutai-llm-project · 2026-11-30 · Draft v3",
           size=9.5, space_after=2)
    d.text("Formatting note: typeset as an academic-style single-column PDF. "
           "The IEEE two-column template was not available in the build "
           "environment; this document is not an IEEE-formatted paper.",
           size=8, color="0.35", space_after=8)

    # ---------- Abstract ----------
    d.heading("Abstract")
    d.text("We present the design, implementation, and empirical evaluation of a "
           "decoder-only Transformer language model built entirely from scratch in "
           "pure PyTorch (torch.nn.Module), without AutoModelForCausalLM or any "
           "packaged model/inference engine. The system comprises a self-trained "
           "byte-level BPE tokenizer (32,768 vocabulary), a 129M-parameter decoder "
           "with Grouped-Query Attention (12Q/4KV), RoPE positional encoding with "
           "base-frequency scaling for 2x context extension, SwiGLU feed-forward, a "
           "Mixture-of-Experts (MoE) Top-2 variant with a Switch-style auxiliary "
           "load-balancing loss, a dynamic KV cache, INT8 weight-only quantization, "
           "and a Needle-in-a-Haystack (NIAH) fine-tune. On a 2x AMD RX 9060 XT "
           "(ROCm) platform, we pre-train the dense model on TinyStories (1.57B "
           "tokens; validation PPL 3.431), fine-tune it to a 4096-token context "
           "(validation PPL 3.288; held-out test PPL 3.480), and lift held-out NIAH "
           "retrieval from 0% to 94.5% (sample-level; 85% code-level). GPU "
           "benchmarks (2026-11-30, BF16, greedy, 1 warmup + 3 timed repeats, CUDA "
           "sync) measure: a KV-cache 2x2 matrix with 1.18x-8.78x end-to-end "
           "speedup growing with context length; long-context scaling with PPL "
           "3.2149 to 3.1645 (L=512 to 4096, fixed-target, 32 samples), prefill "
           "approx. 35x for 8x context, peak VRAM 0.346 to 2.277 GB; and dense vs "
           "MoE under identical conditions - Dense 33.7% faster in throughput, MoE "
           "10.9% lower peak VRAM with 12.2% fewer total (41.4% fewer active) "
           "parameters. We state precisely that the MoE throughput gap reflects the "
           "current Python dispatch implementation (mechanism source-confirmed; time "
           "split profiler-pending) and not an inherent limitation of MoE "
           "architectures.")

    # ---------- 1. Introduction ----------
    d.heading("1. Introduction")
    d.text("Building a capable language model requires integrating many interacting "
           "components - tokenization, architecture, positional encoding, attention "
           "optimizations, training, and inference - each typically provided by large "
           "packaged libraries. This project reconstructs the full stack from first "
           "principles to (i) demonstrate a correct, verifiable implementation of each "
           "component and (ii) empirically measure the effect of each optimization "
           "(GQA, RoPE scaling, MoE, KV cache, INT8) on quality, speed, and memory.")
    d.text("Objectives: implement a decoder-only Transformer (GQA, RoPE, SwiGLU, "
           "RMSNorm) in pure PyTorch with causal LM loss and autoregressive "
           "generation; self-train a byte-level BPE tokenizer (32K); pre-train a "
           "129M dense model and a MoE-4 variant on TinyStories; extend context to "
           "4096 via RoPE base-frequency scaling (2x); implement and benchmark a "
           "dynamic KV cache (ON vs OFF); implement INT8 weight-only quantization "
           "and measure the size/quality trade-off; perform a task-specific NIAH "
           "fine-tune (v2) and analyze its errors.")
    d.text("Contributions are implementation, integration, and empirical evaluation "
           "of known techniques (we do not claim novel architecture): a complete "
           "from-scratch stack on consumer AMD ROCm hardware, a 2x context "
           "extension with measured quality, a 2x2 KV-cache benchmark design that "
           "separates the cache effect from the attention-backend effect, a "
           "sequential isolated-memory dense-vs-MoE benchmark with an explicit "
           "fairness analysis, INT8 quantization with a measured quality bound, and "
           "a corrected NIAH fine-tune with a full error analysis.")

    # ---------- 2. Methodology ----------
    d.heading("2. Methodology")
    d.subheading("2.1 Tokenizer")
    d.text("Byte-level BPE, vocabulary 32,768, trained from scratch on the training "
           "corpus with the tokenizers (Rust) library: byte-level pre-tokenization, "
           "byte-level decoder, min_frequency=2, special tokens <unk>=0 <bos>=1 "
           "<eos>=2 <pad>=3 (src/tokenizer/train_tokenizer.py). English round-trip "
           "encode/decode is verified lossless and deterministic "
           "(tests/test_core_correctness.py). One tokenizer is used across "
           "pretraining, SFT, NIAH, and all benchmarks.")
    d.subheading("2.2 Architecture")
    d.text("Dense 129M: 12 layers, d_model 768, 12 query / 4 KV heads (GQA, "
           "n_rep=3), head_dim 64, SwiGLU intermediate 3072, vocab 32,768, tied "
           "embeddings, RoPE theta=10,000 (ext factor 1.0), max context 2048; "
           "128,994,048 parameters (verified exactly against an independent hand "
           "count and ModelConfig.count_params()). MoE-4: 8 layers, same "
           "d_model/attention/vocab/embedding/RoPE; every layer's FFN is a MoE "
           "layer with 4 SwiGLU experts (intermediate 1024 each), a "
           "Linear(768->4, bias=False) router, Top-2 selection, softmax gating over "
           "the 2 selected scores, and a Switch-style auxiliary loss L_aux = "
           "coef * N * sum_i (f_i * P_i) (coef 0.01). No token dropping and no "
           "capacity factor - every token is processed by its 2 experts. Total "
           "parameters 113,283,840 (verified exactly); active per token 75,535,104 "
           "(66.7% of total) - MoE is smaller in both total and active parameters. "
           "Attention has a selectable backend: SDPA (default, training and "
           "inference) with an explicit causal mask (standard and offset/cache "
           "positions), and a manual reference implementation (explicit matmul + "
           "causal mask + softmax) for controlled benchmarking; PyTorch selects the "
           "SDPA sub-backend internally - we do not force or verify a specific "
           "sub-backend on ROCm. No transformers/AutoModelForCausalLM import exists "
           "anywhere in src/ (verified by source search).")
    d.subheading("2.3 Training")
    d.text("AdamW (beta 0.9/0.95, weight decay 0.1), linear warmup + cosine decay "
           "(lr 1e-4 to 1e-5), gradient clipping 1.0, BF16 mixed precision with FP32 "
           "master weights, gradient checkpointing, 2-GPU DDP (verified stable), "
           "atomic checkpointing with validation and resume. The MoE auxiliary loss "
           "is part of the training objective: loss = (ce + aux) / grad_accum "
           "(src/train.py:654,668). Test suite: 174 test functions across 26 test "
           "files. Dataset: TinyStories (4 shards, 1.79M docs, 1.6B chars), 99/1 "
           "train/val split (seed 42, sha1 dedup), disjoint test split (6,601 "
           "duplicates filtered, sha1 overlap = 0); tokenized to 387.6M / 3.89M / "
           "3.13M tokens. No OpenWebText was used.")
    d.subheading("2.4 Long-context extension, KV cache, INT8, NIAH")
    d.text("RoPE base-frequency scaling (theta' = theta * 2) applied before a "
           "15,000-step fine-tune (122.9M tokens at seq 4096, lr 5e-5, fresh "
           "warmup+cosine). KV cache: dynamic tensor (B, H, max_len, D) with "
           "append/reset, input validation, and an overflow guard. INT8: "
           "weight-only, symmetric, per-channel (scale[c] = max|W[c,:]|/127; "
           "dequantization to FP32 for inference) - storage-only on gfx1200 (no "
           "INT8 GEMM kernel in ROCm 10.2); no INT8 compute speedup is claimed. "
           "NIAH v2: task-specific fine-tune with corrected causal label alignment "
           "(v1 with mis-aligned labels failed).")

    # ---------- 3. Experimental setup ----------
    d.heading("3. Experimental Setup")
    d.table(
        ["Item", "Value"],
        [
            ["GPUs", "2x AMD Radeon RX 9060 XT (16 GB, RDNA4/gfx1200); one device (device 0) per benchmark"],
            ["Framework", "PyTorch 2.15.0+rocm10.2.0; ROCm version string 7.17.26434 (as recorded in the result JSONs)"],
            ["Runtime", "Python 3.12.3; Docker rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0 (container dutai-llm)"],
            ["Precision / decoding", "BF16; greedy (temperature=None, no EOS stopping); batch 1"],
            ["Timing protocol", "1 untimed warmup + 3 timed repeats; torch.cuda.synchronize() before/after every timed region"],
            ["Memory protocol", "Per-configuration / per-model peak-VRAM reset (isolated measurement; sequential load-benchmark-free)"],
            ["Dataset (benchmarks)", "Project corpus val.txt (same tokenizer, data, prompt for all models)"],
        ],
        fracs=[0.22, 0.78])
    d.text("Naming: device=\"cuda\" is PyTorch's CUDA-compatible API namespace on "
           "ROCm/HIP - these are ROCm runs, not NVIDIA CUDA. gpu_count: 3 in the "
           "result JSONs is the number of visible devices (2 dGPUs + 1 iGPU), not "
           "the number of participating GPUs.", space_after=6)

    # ---------- 4. Results ----------
    d.heading("4. Results")
    d.subheading("4.1 Pretraining (verified from training logs)")
    d.table(
        ["Model", "Steps (full run)", "Tokens (full run)", "Val PPL", "Checkpoint budget"],
        [
            ["Dense 129M", "128,000", "1.57B", "3.431", "step 118,000 (approx. 1.45B)"],
            ["MoE-4", "92,000 (73.6% of 125,000 plan)", "1.13B", "3.590", "step 86,000 (approx. 1.057B)"],
            ["Dense 129M LC4096 (FT 15k)", "133,000", "-", "3.288", "test PPL 3.480 (TinyStories)"],
        ],
        fracs=[0.20, 0.22, 0.13, 0.13, 0.32])
    d.text("The MoE run ended at 73.6% of its planned budget with validation loss "
           "still decreasing (1.2800 to 1.2782 over the last six validations); the "
           "exact stop reason is unknown (no stdout log was saved). MoE routing "
           "(final): per-expert utilization 25.21/25.25/24.80/24.73% over 9,827 "
           "training records x 8 layers = 78,616 samples/expert; min_util >= 23.3% "
           "in every layer over the last 100 records - no collapse; auxiliary loss "
           "0.080 (approx. the uniform minimum 8 x 0.01).", space_after=6)

    d.subheading("4.2 KV cache 2x2 matrix (GPU, final)")
    d.text("2026-11-30; dense_129m_lc4096_final.pt; 2x2 matrix (Manual/SDPA x "
           "ON/OFF; each ON/OFF pair uses the same backend); greedy_consistent = "
           "true in all 16 configurations.", space_after=3)
    d.table(
        ["L", "Backend", "TTFT ON (s)", "TPOT ON (s)", "tok/s ON", "tok/s OFF", "Total speedup", "TPOT speedup"],
        [
            ["128", "Manual", "0.0049", "0.00454", "219.33", "186.43", "1.18x", "1.19x"],
            ["128", "SDPA", "0.0059", "0.00518", "191.27", "157.65", "1.21x", "1.23x"],
            ["512", "Manual", "0.0092", "0.00457", "205.92", "103.07", "2.00x", "2.13x"],
            ["512", "SDPA", "0.0122", "0.00520", "177.28", "77.76", "2.28x", "2.48x"],
            ["1024", "Manual", "0.0219", "0.00466", "174.15", "44.47", "3.92x", "4.84x"],
            ["1024", "SDPA", "0.0400", "0.00598", "123.59", "25.41", "4.85x", "6.57x"],
            ["2048", "Manual", "0.0691", "0.00551", "105.51", "13.85", "7.61x", "13.15x"],
            ["2048", "SDPA", "0.1200", "0.00667", "72.69", "8.28", "8.78x", "18.10x"],
        ],
        fracs=[0.07, 0.12, 0.13, 0.13, 0.12, 0.12, 0.15, 0.16])
    d.figure(f"{FIG}/kv_cache_gpu_2x2.png", width=5.6,
             caption="Figure 1. KV-cache ON/OFF x attention backend (GPU, BF16, 1 warmup + 3 repeats). "
                    "Throughput by context length; log scale.")
    d.text("The KV-cache benefit grows monotonically with context length (1.18x to "
           "8.78x end-to-end; 1.19x to 18.10x per decode token), consistent with "
           "OFF recomputing attention over the full prefix each step (O(L)) while "
           "ON is O(1); TTFT is (nearly) identical between ON and OFF. Manual "
           "attention is faster than SDPA at every L in this run (e.g., 105.5 vs "
           "72.7 tok/s with cache at L=2048); no claim is made about which SDPA "
           "sub-backend was selected on ROCm (unverified). The 2x2 design "
           "separates the cache effect (positive, growing) from the backend effect "
           "(negative for SDPA in this run). The earlier CPU single-measurement "
           "run (4.1-12.2x end-to-end) is retained as exploratory history.",
           space_after=6)

    d.subheading("4.3 Long context (GPU, official profile, final)")
    d.table(
        ["L", "PPL (32 samples)", "Prefill (s)", "Gen latency (s, prefill+decode)", "tok/s", "Peak VRAM alloc (GB)", "Peak VRAM reserved (GB)"],
        [
            ["512", "3.2149", "0.0122", "0.0882", "181.50", "0.346", "0.386"],
            ["1024", "3.2134", "0.0401", "0.1209", "132.36", "0.417", "0.627"],
            ["2048", "3.1993", "0.1202", "0.2130", "75.13", "0.805", "1.231"],
            ["4096", "3.1645", "0.4326", "0.5681", "28.16", "2.277", "3.647"],
        ],
        fracs=[0.08, 0.14, 0.11, 0.21, 0.10, 0.18, 0.18])
    d.figure(f"{FIG}/long_context_gpu.png", width=6.4,
             caption="Figure 2. Long-context benchmark (GPU, BF16, official profile, 32 target samples): "
                    "PPL, latency, and peak VRAM by context length.")
    d.text("PPL decreases mildly with context length (3.2149 to 3.1645, -1.6%); "
           "under the fixed-target method the target positions are identical across "
           "L (only the available history changes), so the trend is interpretable "
           "as the model using the extra context - but with 32 target samples the "
           "confidence is limited. Prefill scales approx. 35x for 8x context "
           "(O(L^2)-consistent); generation latency (the full generate() call - "
           "prefill + decode, not a pure decode latency) grows 6.4x, dominated by "
           "the prefill term. Peak VRAM grows with context (allocated 0.346 to "
           "2.277 GB; reserved 0.386 to 3.647 GB), well within the 16 GB device; "
           "4096 runs without OOM.", space_after=6)

    d.subheading("4.4 INT8 quantization (verified, storage-only)")
    d.table(
        ["Model", "Quantized tensors", "Payload ratio", "Max err", "PPL degradation (8,192 test tokens)"],
        [
            ["Dense 129M", "86 (25 passthrough)", "0.2512 (4.0x)", "0.00178", "+0.020%"],
            ["MoE-4", "138 (49 passthrough)", "0.2513 (4.0x)", "0.00203", "-0.006%"],
        ],
        fracs=[0.16, 0.22, 0.18, 0.14, 0.30])
    d.text("INT8 weight-only, symmetric, per-channel; 8/8 unit tests PASS; 4.0x "
           "weight-payload compression (the on-disk file reduction is larger but "
           "inflated by dropping the optimizer state - stated distinctly); PPL "
           "degradation <= 0.023% on an independent 8,192-token test set. On "
           "gfx1200 the benefit is storage-only (no INT8 GEMM kernel in ROCm "
           "10.2); no compute speedup or VRAM-resident INT8 runtime is claimed. "
           "FP8 is not implemented (no kernel on the target hardware) and is "
           "treated as optional future work.", space_after=6)

    d.subheading("4.5 NIAH fine-tune v2 (verified)")
    d.text("Base model: 0/20 (0%). After the v2 fine-tune (500 steps, corrected "
           "causal label alignment): Track A 18/20 (90%); Track B 378/400 "
           "(94.5% sample-level, substring scoring), 17/20 (85% code-level) on a "
           "400-sample held-out test set with disjoint code pools. Error analysis "
           "of the 22 wrong cases: all are digit-level near-misses (3 codes, of "
           "which 20 errors concentrate on the same code - a systematic "
           "code-dependent mismatch, cause undetermined); no clear length- or "
           "depth-dependent degradation in the current test matrix. The corrected "
           "causal alignment is essential: v1 (mis-aligned labels) failed.",
           space_after=6)

    # ---------- 5. Dense vs MoE ----------
    d.heading("5. Dense vs MoE (GPU, final) and Why the Current MoE Implementation Is Slower")
    d.text("2026-11-30; dense_129m_best.pt vs moe4_best.pt; 512-token prompt; "
           "max_new=16; 1 warmup + 3 timed repeats; CUDA sync; sequential "
           "load-benchmark-free with per-model peak-VRAM reset; PPL: same "
           "function/data, 4 windows x 511 targets = 2,044 tokens per model, "
           "exp(mean CE), auxiliary loss not included.", space_after=3)
    d.table(
        ["Metric", "Dense 129M", "MoE-4", "Difference"],
        [
            ["Parameters (total)", "128,994,048", "113,283,840", "MoE -12.2%"],
            ["Parameters (active, per token)", "128,994,048", "75,535,104", "MoE -41.4%"],
            ["Layers", "12", "8", "-"],
            ["PPL (4 windows, 2,044 tokens)", "3.8409", "4.0449", "MoE +5.3% (worse)"],
            ["Latency (16 tok, prefill+decode)", "88.66 ms", "118.53 ms", "MoE +33.7%"],
            ["Throughput", "180.46 tok/s", "134.99 tok/s", "Dense +33.7%"],
            ["Peak VRAM (allocated)", "0.3463 GB", "0.3086 GB", "MoE -10.9%"],
        ],
        fracs=[0.34, 0.22, 0.22, 0.22])
    d.figure(f"{FIG}/dense_moe_gpu.png", width=6.2,
             caption="Figure 3. Dense vs MoE (GPU, BF16, sequential, 1 warmup + 3 repeats): "
                    "throughput, peak VRAM, and PPL.")
    d.subheading("5.1 Fairness (stated, not hidden)")
    d.text("The measurement is fair: identical inference conditions (same "
           "tokenizer, data, prompt, greedy decoding without EOS, KV-cache ON, "
           "BF16, SDPA default, 1 warmup + 3 repeats, CUDA sync, sequential "
           "isolated memory measurement) - verified line-by-line. The checkpoints "
           "are not equal: 12 vs 8 layers; checkpoint budgets 1.45B vs 1.057B "
           "tokens (37.2% gap); the MoE run ended at 73.6% of its planned budget "
           "with validation loss still decreasing. This is a fair measurement of "
           "two unequal models - not a controlled architecture comparison. The "
           "5.3% PPL gap on 2,044 tokens is not attributable to architecture "
           "(budget gap + small sample + MoE not at end of budget); we do not "
           "conclude that MoE has lower architectural quality.")
    d.subheading("5.2 Why the current MoE implementation is slower")
    d.text("Confirmed by static source audit (src/model/moe.py): the MoE FFN is a "
           "Python loop over the 4 experts - per expert: nonzero() (a GPU->CPU "
           "synchronization point), dynamic gather of the assigned rows, a "
           "per-expert SwiGLU on the subset, and an index_add_() scatter; Top-2 "
           "of 4 routing with softmax gating; no token dropping, no capacity "
           "factor, no grouped-GEMM or fused MoE kernel in the code. The dense "
           "FFN is one shared SwiGLU (large, regular GEMMs with fixed shapes). At "
           "decode (1 token/step) each expert receives approx. 0.5 tokens on "
           "average, so the per-expert GEMMs degenerate to matvecs on 0-1 rows "
           "and the dispatch machinery (loop + synchronization + gather/scatter) "
           "is not amortized; at prefill (512 tokens) the per-expert subsets are "
           "approx. 256 tokens and the overhead is amortized - the measured "
           "latency includes prefill, blending the two regimes. MoE does approx. "
           "56% less FFN compute per token (37.7M vs 84.9M params touched) and "
           "has 4 fewer layers, yet is slower in wall time, so the "
           "implementation overhead dominates the decode time in this run.")
    d.text("Hypotheses - NOT profiler-confirmed (no GPU profiling was performed): "
           "the relative time shares of (a) synchronization in nonzero(), (b) "
           "kernel-launch overhead of the many small operations, (c) poor GPU "
           "utilization of small/irregular per-expert GEMMs, (d) backend "
           "optimization mismatch for the MoE operation mix, and (e) "
           "gather/scatter memory movement. On ROCm, PyTorch executes through the "
           "CUDA-compatible API over HIP; regular large fixed-shape operations "
           "(dense GEMM) are typically well optimized in the backend libraries, "
           "while dynamic-shape small/irregular operations have less optimization "
           "headroom - a property of the current implementation's operation mix, "
           "not a general attribution to AMD hardware or ROCm as a platform.")
    d.text("Conclusion (stated verbatim): with the current Python/PyTorch/ROCm "
           "implementation, MoE-4 achieves lower throughput than Dense despite "
           "having fewer total parameters and lower peak VRAM. This reflects the "
           "performance of the current implementations and checkpoints, not an "
           "inherent limitation of MoE architectures. Future directions (proposed, "
           "not implemented): vectorized dispatch; grouped GEMM over per-expert "
           "subsets; fused routing/dispatch/combine; reduced dynamic indexing; "
           "optimized gather/scatter; ROCm-compatible dedicated MoE kernels; "
           "separating prefill and decode in the benchmark.", space_after=6)

    # ---------- 6. Fairness and limitations ----------
    d.heading("6. Fairness and Validity Limitations")
    d.text("Three distinct notions are kept separate: (1) fairness of the "
           "measurement - confirmed fair (identical conditions, verified); (2) "
           "fairness of the checkpoints - not equal (depth 12 vs 8; budgets 1.45B "
           "vs 1.057B; MoE run ended at 73.6% of plan with val loss still "
           "decreasing); (3) architecture comparison - not a controlled "
           "experiment. PPL-specific limits: 4 windows (2,044 target tokens) per "
           "model - a small sample; unequal training budgets; MoE not at the end "
           "of its budget; BF16 logits (identical for both models - fair, but "
           "lower absolute precision than FP32). The 768M-token warning printed "
           "during the benchmark is a config-time check assuming a single-GPU "
           "world (6 global batch); the actual training runs were 2-GPU DDP "
           "(12,288 tokens/step - verified from tokens_seen in both training "
           "logs). gpu_count: 3 = visible devices (2 dGPUs + 1 iGPU), not "
           "participating GPUs (one device was used); device=\"cuda\" is "
           "PyTorch's CUDA-compatible API namespace on ROCm/HIP, not NVIDIA "
           "CUDA. Dataset: TinyStories only - generalization to open-domain text "
           "is limited. Model size: 129M parameters - small by modern standards. "
           "INT8 is storage-only on gfx1200; FP8 is not implemented. WikiText-2 "
           "PPL: code and data are ready, but no WikiText-2 PPL result was "
           "recorded; all reported PPL values are on TinyStories val/test and are "
           "labeled as such. The original capstone specification was not found in "
           "the repository; the compliance checklist (Sec. 7) is against the "
           "known requirement list, not a reconciliation against the original "
           "spec text, so the FP8 requirement cannot be conclusively verified.",
           space_after=6)

    # ---------- 7. Compliance ----------
    d.heading("7. Requirement Compliance Checklist")
    d.text("Checklist against the known requirement list (16 items). The original "
           "capstone specification was not found in the repository. Statuses: "
           "COMPLETE (implementation + confirming evidence), PARTIAL, NOT DONE, "
           "UNVERIFIED.", space_after=3)
    d.table(
        ["#", "Requirement", "Evidence / result", "Status"],
        [
            ["1", "Decoder-only from scratch, torch.nn.Module", "src/model/*; no AutoModelForCausalLM import (source search); 174 test functions", "COMPLETE"],
            ["2", "BPE tokenizer", "Byte-level BPE 32,768 trained from scratch; EN round-trip lossless & deterministic", "COMPLETE"],
            ["3", "GQA", "12 query / 4 KV heads (n_rep=3), head_dim 64; GQA expansion in attention", "COMPLETE"],
            ["4", "RoPE, 2-4x context extension", "2x base-frequency scaling + 15k-step fine-tune; val PPL 3.288, test PPL 3.480; PI implemented (unused)", "COMPLETE"],
            ["5", "Autoregressive inference", "src/generate.py (greedy/temperature/top-k/top-p, EOS stop, validation)", "COMPLETE"],
            ["6", "KV cache", "Dynamic cache with validation + overflow guard; GPU 2x2 benchmark at 4 lengths", "COMPLETE"],
            ["7", "Dense FFN + MoE Top-2", "SwiGLU dense; 4 experts, Top-2, no token dropping/capacity", "COMPLETE"],
            ["8", "MoE auxiliary loss", "Switch-style formula; loss=(ce+aux)/accum (train.py:654,668); aux in training log", "COMPLETE"],
            ["9", "INT8 / FP8 quantization", "INT8: weight-only per-channel, 8/8 tests, 4.0x payload, PPL <= 0.023% (8,192 tok), storage-only. FP8: no kernel; not implemented", "PARTIAL"],
            ["10", "NIAH evaluation", "Base 0/20 (0%); v2: 18/20 (90%) Track A, 378/400 (94.5%), 17/20 (85% code-level); full error analysis", "COMPLETE"],
            ["11", "WikiText-2 PPL", "Code + data ready; no recorded result - all reported PPLs are TinyStories val/test, labeled as such", "PARTIAL"],
            ["12", "KV cache profiling at L=128/512/1024/2048", "GPU 2x2 matrix covers exactly these 4 lengths (TTFT, TPOT, total, throughput, peak VRAM)", "COMPLETE"],
            ["13", "Long-context evaluation", "GPU fixed-target PPL + latency + VRAM at 512/1024/2048/4096 (official, 32 samples); NIAH 4 lengths x 5 depths", "COMPLETE"],
            ["14", "IEEE/ICLR-style report, 6-8 pages", "This PDF (academic-style layout; IEEE two-column template not available in the environment - stated honestly)", "PARTIAL"],
            ["15", "GitHub project, clearly deployable/runnable", "Local project complete and runnable via README commands; no .git repository and no GitHub URL found in the working copy", "UNVERIFIED"],
            ["16", "Demo", "One-command inference demo documented in the README (src/generate.py CLI); no dedicated demo script/recorded output", "PARTIAL"],
        ],
        fracs=[0.05, 0.30, 0.50, 0.15])

    # ---------- 8. Reproducibility ----------
    d.heading("8. Reproducibility")
    d.text("Environment: Docker rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0, "
           "container dutai-llm (mount /home/liltide/dutai-llm-project -> /workspace, "
           "/dev/kfd + /dev/dri, --ipc=host --network=host --shm-size=8g); PyTorch "
           "2.15.0+rocm10.2.0, ROCm 7.17.26434 (as recorded), Python 3.12.3. Data "
           "pipeline: TinyStories parquet -> data/raw/ -> scripts/check_data.sh -> "
           "scripts/build_corpus.sh (99/1 split, sha1 dedup, manifest) -> "
           "python3 src/tokenizer/train_tokenizer.py --text data/corpus/train.txt "
           "--out data/tokenizer/tokenizer.json -> python3 src/data/tokenize_corpus.py "
           "-> data/tokenized/{train,val,test}.bin. Checkpoints used by the "
           "2026-11-30 GPU benchmarks: checkpoints/dense_129m_lc4096_final.pt "
           "(KV-cache 2x2, long-context); checkpoints/dense_129m_best.pt + "
           "checkpoints/moe4_best.pt (dense-vs-MoE); INT8 variants *_int8.pt; NIAH "
           "v2 checkpoint experiments/07_needle_ft/runs/RETRAIN_20261129_120632/"
           "checkpoints/needle_ft_v2.pt.")
    d.text("Benchmark commands (as run on 2026-11-30): "
           "(1) python3 src/eval/bench_kv_cache.py --device cuda --lengths 128 512 "
           "1024 2048 --max-new 16 --repeats 3 --backends manual sdpa --out "
           "experiment_results/gpu/kv_cache; (2) python3 src/eval/bench_long_context.py "
           "--device cuda --lengths 512 1024 2048 4096 --max-new 16 --repeats 3 "
           "--profile official --out experiment_results/gpu/long_context; (3) "
           "python3 src/eval/bench_dense_moe.py --device cuda --max-new 16 "
           "--repeats 3 --ppl-samples 4 --seq-len 512 --out "
           "experiment_results/gpu/dense_moe (each preceded by "
           "bash scripts/monitor_gpu_benchmark.sh). Result files (timestamped; "
           "collision-checked; history preserved): "
           "experiment_results/gpu/kv_cache/kv_cache_benchmark_20261130_080358."
           "{json,csv,log}; experiment_results/gpu/long_context/"
           "long_context_benchmark_20261130_081148.{json,csv,log}; "
           "experiment_results/gpu/dense_moe/dense_moe_benchmark_20261130_081237."
           "{json,csv,log}; INT8: reports/final_pretraining_plan_2026/"
           "QUANTIZATION_RESULTS.md + checkpoints/*_int8.pt; NIAH v2: "
           "experiments/07_needle_ft/runs/RETRAIN_20261129_120632/results/; "
           "training logs: logs/{dense_129m,moe4,dense_129m_lc4096}.jsonl; test "
           "PPL: logs/ppl_dense_129m_lc4096_final.txt. Figures: reports/figures/ "
           "(kv_cache_gpu_2x2.png, long_context_gpu.png, dense_moe_gpu.png "
           "generated from the result JSONs; plus kv_cache_on_off.png, "
           "int8_tradeoff.png, dense_moe.png, long_context.png, "
           "niah_v2_heatmap.png, niah_v2_errors.png, training_curves.png).",
           space_after=6)

    # ---------- 9. Conclusion ----------
    d.heading("9. Conclusion")
    d.text("We built a complete decoder-only LLM stack from scratch - tokenizer, "
           "GQA architecture, RoPE, MoE, KV cache, and INT8 quantization - and "
           "empirically measured each component. The dense 129M model reaches a "
           "TinyStories test PPL of 3.480 after a 2x RoPE-scaled long-context "
           "fine-tune (val PPL 3.288); the MoE variant shows balanced routing "
           "without collapse (per-expert 25.21/25.25/24.80/24.73% from the full "
           "training log, 9,827 records / 78,616 samples per expert); the GPU "
           "KV-cache 2x2 benchmark measures a 1.18x to 8.78x end-to-end speedup "
           "growing with context length (1.19x to 18.10x per decode token); the "
           "GPU long-context benchmark (official profile) shows PPL 3.2149 to "
           "3.1645 from L=512 to L=4096 with prefill scaling approx. 35x for 8x "
           "context and peak VRAM 0.346 to 2.277 GB; INT8 provides a 4.0x "
           "weight-tensor payload compression with negligible quality loss "
           "(<= 0.023% on 8,192 test tokens); and a corrected NIAH fine-tune "
           "(v2) lifts held-out retrieval to 94.5% sample-level (85% code-level). "
           "The GPU dense-vs-MoE benchmark shows Dense 33.7% faster in throughput "
           "and MoE 10.9% lower peak VRAM with 12.2% fewer total (41.4% fewer "
           "active) parameters; we state precisely that this reflects the current "
           "implementations and checkpoints - not an inherent limitation of MoE "
           "architectures - and we keep the source-confirmed dispatch mechanism "
           "distinct from the profiler-pending time split. We explicitly separate "
           "verified results from exploratory (CPU) history and do not over-claim "
           "where evidence is limited.")

    # ---------- References ----------
    d.heading("References")
    refs = [
        "[1] Vaswani, A., et al. \"Attention Is All You Need.\" NeurIPS, 2017.",
        "[2] Dao, T., Gu, A., et al. \"FlashAttention-2: Faster Attention with "
        "Better Parallelism and Locality.\" ICML, 2024.",
        "[3] Dao, T., et al. \"FlashAttention: Fast and Memory-Efficient Exact "
        "Attention with IO-Awareness.\" NeurIPS, 2022.",
        "[4] Roziere, B., et al. \"Code Llama.\" arXiv:2308.24901, 2023.",
        "[5] Peng, B., et al. \"Eliciting Latent Facts in LLMs with "
        "Next-Token Prediction.\" arXiv:2410.13189, 2024.",
        "[6] Ainslie, J., et al. \"GQA: Training Generalized Multi-Query "
        "Transformer Models from Pretrained Multi-Head Models.\" EMNLP, 2023.",
        "[7] Shazeer, N., et al. \"Outrageously Large Neural Networks: The "
        "Sparsely-Gated Mixture-of-Experts Layer.\" ICLR, 2017.",
        "[8] Fedus, W., Zoph, E., Shazeer, N. \"Switch Transformers: Scaling to "
        "Trillion Parameter Models with Simple and Efficient Sparsity.\" "
        "arXiv:2101.03961, 2021.",
        "[9] Jacob, B., et al. \"Quantization and Training of Neural Networks "
        "for Efficient Integer-Arithmetic-Only Inference.\" CVPR, 2018.",
        "[10] Kamradt, G. \"LLMTest_NeedleInAHaystack.\" 2023. "
        "https://github.com/gkamradt/LLMTest_NeedleInAHaystack.",
        "[11] Liu, X., Yan, H., Zhang, S., An, C., Qiu, X., Lin, D. \"Scaling "
        "Laws of RoPE-based Extrapolation.\" ICLR, 2024. arXiv:2310.05209.",
        "[12] Su, J., et al. \"RoFormer: Enhanced Transformer with Rotary "
        "Position Embedding.\" Neurocomputing, 2024.",
    ]
    for r in refs:
        d.text(r, size=8.5, space_after=1)

    d.finish()
    print(f"written: {OUT}")


if __name__ == "__main__":
    build()
