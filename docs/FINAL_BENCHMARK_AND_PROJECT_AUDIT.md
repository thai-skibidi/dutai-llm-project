# Final Benchmark and Project Audit — dutai-llm-project

**Date:** 2026-11-30. **Mode:** read-only audit (no training, no inference, no
benchmark run, no checkpoint loading, no container intervention; static source
analysis + CPU-only log/JSON aggregation only).
**Companions:** `docs/DENSE_MOE_FAIRNESS_AUDIT.md` (detailed fairness audit),
`reports/main_report.md` (main scientific report, Draft v2), `BENCHMARK_METHODOLOGY.md`,
`CHANGELOG_BENCHMARK.md`.

> **Spec note:** no capstone specification document was found in the repository
> (searched root, `docs/`, `reports/` for spec/requirement files). The
> requirement-compliance matrix in §11 is therefore a checklist against the
> **known requirements listed in the audit task** (15 items), not an official
> reconciliation against the original spec text.

**Evidence classes used throughout:**
- **[M]** measured — taken from a benchmark result JSON or training log.
- **[S]** static source audit — verified by reading the implementation.
- **[H]** hypothesis — plausible but **not** confirmed by a profiler; never
  presented as measured.

---

## 1. Abstract / Executive Summary

This project implements a complete decoder-only LLM stack from scratch in pure
PyTorch (`torch.nn.Module`, no `AutoModelForCausalLM` — verified by source
search) on a 2× AMD Radeon RX 9060 XT (16 GB, RDNA4/gfx1200) platform under
PyTorch-ROCm. The stack comprises a self-trained byte-level BPE tokenizer
(32,768 vocab), a 129M-parameter dense decoder (GQA 12Q/4KV, RoPE, SwiGLU,
RMSNorm, tied embeddings), a MoE-4 Top-2 variant (4 experts × 1024, Switch-style
auxiliary load-balancing loss, no token dropping), a dynamic KV cache, INT8
weight-only quantization, and a Needle-in-a-Haystack (NIAH) fine-tune.

Three GPU benchmarks were completed on 2026-11-30 (BF16, greedy, 1 warmup + 3
repeats, CUDA sync around every timed region):

1. **KV Cache 2×2 matrix** (backend × cache; `dense_129m_lc4096_final.pt`):
   KV-cache ON is 1.18–8.78× faster end-to-end and 1.19–18.10× faster per
   decode token than OFF, with the speedup growing monotonically with context
   length (128 → 2048). Manual attention is faster than SDPA at every context
   length in this run (e.g., 105.5 vs 72.7 tok/s at L=2048 with cache) — a
   measured property of this platform; no claim is made about which SDPA
   sub-backend was selected (unverified).
2. **Long-context benchmark** (fixed-target PPL, official profile, 32 target
   samples; same checkpoint): PPL 3.2149 (L=512) → 3.1645 (L=4096); prefill
   0.0122 s → 0.4326 s (≈35× for 8× context, consistent with O(L²) attention);
   generation latency (full `generate()`, prefill + decode) 0.0882 s → 0.5681 s;
   peak VRAM (allocated) 0.346 GB → 2.277 GB.
3. **Dense vs MoE** (sequential memory measurement; `dense_129m_best.pt` vs
   `moe4_best.pt`): Dense 180.46 tok/s vs MoE 134.99 tok/s (Dense 33.7%
   faster); peak VRAM 0.346 GB vs 0.309 GB (MoE 10.9% lower); PPL 3.8409 vs
   4.0449 over 4 windows (2,044 target tokens per model).

**Headline conclusion (stated precisely):** with the current
Python/PyTorch/ROCm implementation, MoE-4 has lower throughput than the dense
model in this benchmark despite fewer total parameters (113.28M vs 128.99M)
and lower peak VRAM. The dispatch mechanism (Python expert loop with `nonzero()`
synchronization, dynamic gather, and `index_add_` scatter — `src/model/moe.py`)
is **confirmed to exist by static source audit**; the individual time
contribution of synchronization vs small-GEMM inefficiency vs kernel launch
overhead is a **hypothesis, not profiler-confirmed**. The result reflects these
two specific implementations/checkpoints and does **not** establish that MoE
architectures are slower in general. The comparison is a fair measurement of
two **unequal** models (12 vs 8 layers; checkpoint budgets 1.45B vs 1.057B
tokens, a 37.2% gap; the MoE run ended at 73.6% of its planned budget with
validation loss still decreasing).

**Requirement compliance (15 known requirements):** 11 COMPLETE, 3 PARTIAL
(INT8 complete / FP8 not done — no kernel on the target hardware; IEEE/ICLR 6–8 page report —
Markdown draft complete, PDF not typeset; demo — one-command inference demo
available in the README, no dedicated demo script), 1 UNVERIFIED (GitHub
project — no `.git` repository and no GitHub URL found in the working copy;
the local project is complete and runnable via the README commands).

---

## 2. Project Overview and Model Architecture

**From-scratch implementation [S].** `src/model/` contains the full model:
`model.py` (MiniLLM: embedding → N decoder blocks → final RMSNorm → LM head,
tied weights), `block.py` (pre-norm residual block:
`x = x + Attn(RMSNorm(x)); x = x + FFN(RMSNorm(x))`), `attention.py`
(causal GQA attention, selectable `sdpa` (default) / `manual` backend, explicit
causal mask supporting both standard and offset (cache) positions), `rope.py`
(RoPE with base-frequency scaling and position interpolation; FP32 frequency
computation), `ffn.py` (SwiGLU: `down(silu(gate(x)) · up(x))`), `moe.py`
(MoE layer), `rmsnorm.py`. No `transformers`/`AutoModelForCausalLM` import
exists anywhere in `src/` (verified by source search).

**Dense 129M [M][S]:** 12 layers, d_model 768, 12 query heads / 4 KV heads
(GQA, n_rep = 3), head_dim 64, SwiGLU intermediate 3072, vocab 32,768, tied
embeddings, RoPE θ = 10,000 (ext factor 1.0), max context 2048. Total
parameters 128,994,048 (verified exactly against an independent hand count and
`ModelConfig.count_params()`; the JSON `n_params_m` matches).

**MoE-4 [M][S]:** 8 layers, same d_model/attention/vocab/embedding/RoPE;
**every** layer's FFN is a MoE layer with 4 SwiGLU experts (intermediate 1024
each), a `Linear(768 → 4, bias=False)` router, Top-2 selection, softmax gating
over the 2 selected scores, and a Switch-style auxiliary loss
`L_aux = coef · N · Σ_i (f_i · P_i)` (coef 0.01). **No token dropping and no
capacity factor** — every token is processed by its 2 experts [S, `moe.py`].
Total parameters 113,283,840 (verified exactly); **active per token 75,535,104
(66.7% of total)** — MoE is smaller in *both* total and active parameters; the
two concepts are not conflated.

**Tokenizer [S][M]:** byte-level BPE, vocab 32,768, trained from scratch on the
training corpus with the `tokenizers` (Rust) library, custom configuration
(byte-level pre-tokenization, byte-level decoder, `min_frequency=2`, special
tokens `<unk>=0 <bos>=1 <eos>=2 <pad>=3`; `src/tokenizer/train_tokenizer.py`).
English round-trip encode/decode verified lossless and deterministic
(`tests/test_core_correctness.py`). The single tokenizer is used across
pretraining, SFT, NIAH, and all benchmarks.

**Training [S][M]:** AdamW (β = 0.9/0.95, weight decay 0.1), linear warmup +
cosine decay (lr 1e-4 → 1e-5), gradient clipping 1.0, BF16 mixed precision with
FP32 master weights, gradient checkpointing, 2-GPU DDP (verified stable),
atomic checkpointing with validation and resume. The MoE auxiliary loss is part
of the training objective: `loss = (ce + aux) / grad_accum`
(`src/train.py:654,668` — verified). The test suite comprises **174 test
functions** across 26 test files (counted; the README's "43 unit tests" figure
predates the suite growth).

**Dataset [M]:** TinyStories (4 shards, 1.79M docs, 1.6B chars), 99/1
train/val split (seed 42, sha1 dedup), disjoint test split (6,601 duplicates
filtered, sha1 overlap = 0). Tokenized: train 387.6M, val 3.89M, test 3.13M
tokens.

---

## 3. Hardware and Software Environment

- **GPUs:** 2× AMD Radeon RX 9060 XT (16 GB, RDNA4/gfx1200). The workstation
  also has 1 iGPU; `torch.cuda.device_count()` therefore reports **3** — this
  is the number of *visible devices*, not the number of GPUs participating.
  All benchmarks ran on a single device (device 0, the RX 9060 XT). [S:
  `bench_*.py` `env_info()`; M: JSON `gpu_count: 3`, `gpu_name: AMD Radeon RX
  9060 XT`]
- **Software:** PyTorch 2.15.0+rocm10.2.0, ROCm version string 7.17.26434
  (as recorded in all three benchmark JSONs — verified, not modified), Python
  3.12.3, Docker container `dutai-llm`
  (`rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0`),
  16 CPU threads, 16 GB DDR5. [M]
- **Naming:** `device="cuda"` in PyTorch-ROCm is the CUDA-compatible API
  namespace over HIP; the benchmarks are **ROCm/HIP runs, not NVIDIA CUDA**.
  This is a naming property of the PyTorch build, not a hardware claim. [S]
- **Precision:** all GPU benchmarks ran in BF16 (model converted via
  `model.bfloat16()`; KV cache and inference follow the model dtype). [S][M]

---

## 4. Experimental Methodology

All three benchmarks: batch 1, greedy decoding (temperature = None, no EOS
stopping — `eos_id` defaults to None in `src/generate.py`), 1 untimed warmup +
3 timed repeats, `torch.cuda.synchronize()` before and after every timed region
(`Timer.region`), BF16. [S]

| Benchmark | Checkpoint(s) | Methodology version | Key controls |
|---|---|---|---|
| KV Cache 2×2 | `dense_129m_lc4096_final.pt` | `2x2-matrix-v1` | 4 cases (Manual/SDPA × ON/OFF); each ON/OFF pair uses the SAME backend; per-configuration peak-VRAM reset; L = 128/512/1024/2048; max_new 16 |
| Long Context | `dense_129m_lc4096_final.pt` | `fixed-target-v1`, official profile | 32 target samples; same target positions across L (only history length varies); per-L peak-VRAM reset; L = 512/1024/2048/4096; max_new 16 |
| Dense vs MoE | `dense_129m_best.pt`, `moe4_best.pt` | `sequential-memory-v1` | each model loaded → benchmarked → freed in turn (isolated per-model peak VRAM); same tokenizer/data/prompt (512 tok); PPL: 4 windows × 511 targets = 2,044 tokens per model, `exp(mean CE)`, auxiliary loss **not** included (`logits, _ = model(x)`); max_new 16 |

**Metric definitions [S]:** TTFT = prefill region (includes the prefill forward);
TPOT = mean decode-step time (after the first token); total = TTFT + Σ decode
steps; throughput = max_new / total. **Generation latency in the long-context
benchmark is the full `InferenceEngine.generate()` call — prefill + decode —
not a pure decode latency.** PPL = exp(mean natural-log cross-entropy) over the
stated target tokens, computed on BF16 logits (identical for both models —
fair, but lower absolute precision than FP32). Output files are timestamped
with a collision check over `.json`/`.csv`/`.log` (no overwrite of history).

**Benchmarks actually run (2026-11-30):** the three above, with output files
`kv_cache_benchmark_20261130_080358.json`,
`long_context_benchmark_20261130_081148.json`,
`dense_moe_benchmark_20261130_081237.json`. Earlier CPU runs
(`experiment_results/cpu/`) are exploratory and superseded for all speed
claims.

---

## 5. KV Cache Results and Discussion [M]

`experiment_results/gpu/kv_cache/kv_cache_benchmark_20261130_080358.json`
(16 configurations; `greedy_consistent = true` in all — ON and OFF produce
identical tokens).

| L | Backend | TTFT ON (s) | TTFT OFF (s) | TPOT ON (s) | TPOT OFF (s) | tok/s ON | tok/s OFF | Total speedup | TPOT speedup |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | Manual | 0.0049 | 0.0048 | 0.00454 | 0.00540 | 219.33 | 186.43 | 1.18× | 1.19× |
| 128 | SDPA | 0.0059 | 0.0058 | 0.00518 | 0.00638 | 191.27 | 157.65 | 1.21× | 1.23× |
| 512 | Manual | 0.0092 | 0.0090 | 0.00457 | 0.00975 | 205.92 | 103.07 | 2.00× | 2.13× |
| 512 | SDPA | 0.0122 | 0.0120 | 0.00520 | 0.01292 | 177.28 | 77.76 | 2.28× | 2.48× |
| 1024 | Manual | 0.0219 | 0.0216 | 0.00466 | 0.02255 | 174.15 | 44.47 | 3.92× | 4.84× |
| 1024 | SDPA | 0.0400 | 0.0400 | 0.00598 | 0.03931 | 123.59 | 25.41 | 4.85× | 6.57× |
| 2048 | Manual | 0.0691 | 0.0691 | 0.00551 | 0.07240 | 105.51 | 13.85 | 7.61× | 13.15× |
| 2048 | SDPA | 0.1200 | 0.1208 | 0.00667 | 0.12080 | 72.69 | 8.28 | 8.78× | 18.10× |

**Findings:**
1. **The KV-cache benefit grows monotonically with context length** (1.18× →
   8.78× end-to-end; 1.19× → 18.10× per decode token), consistent with OFF
   recomputing attention over the full prefix each step (O(L) per step) while
   ON is O(1) per step. TTFT is (nearly) identical between ON and OFF, as
   expected — prefill does the same work in both modes.
2. **Manual attention is faster than SDPA at every context length in this run**
   (e.g., 105.5 vs 72.7 tok/s with cache at L=2048; 13.85 vs 8.28 tok/s
   without). This is a measured property of this platform/run. **No claim is
   made about which SDPA sub-backend (flash / mem-efficient / math) was
   selected on ROCm — that is unverified**; SDPA selects it internally.
3. The 2×2 design separates the two effects: the backend effect (A vs C, B vs
   D) is negative for SDPA in this run, while the cache effect (A vs B, C vs
   D) is positive and growing — i.e., the cache benefit is not an artifact of
   the attention implementation.
4. These GPU results supersede the earlier single-measurement CPU exploratory
   run (4.1–12.2× end-to-end) for all speed claims.

Figure: `reports/figures/kv_cache_gpu_2x2.png`.

---

## 6. Long-Context Results and Discussion [M]

`experiment_results/gpu/long_context/long_context_benchmark_20261130_081148.json`
(fixed-target PPL, official profile, 32 target samples; `dense_129m_lc4096_final.pt`,
RoPE base-frequency scaling ×2, max context 4096).

| L | PPL (32 samples) | Prefill (s) | Generation latency (s, prefill+decode) | tok/s | Peak VRAM alloc (GB) | Peak VRAM reserved (GB) |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 3.2149 | 0.0122 | 0.0882 | 181.50 | 0.346 | 0.386 |
| 1024 | 3.2134 | 0.0401 | 0.1209 | 132.36 | 0.417 | 0.627 |
| 2048 | 3.1993 | 0.1202 | 0.2130 | 75.13 | 0.805 | 1.231 |
| 4096 | 3.1645 | 0.4326 | 0.5681 | 28.16 | 2.277 | 3.647 |

**Findings:**
1. **PPL decreases mildly with context length** (3.2149 → 3.1645, −1.6%).
   Under the fixed-target method the target positions are identical across L
   (only the available history changes), so the trend is now *interpretable*
   as "the model uses the extra context" — but with 32 target samples the
   confidence is limited; we do not over-claim a strong length→loss effect.
   The 2× RoPE base-frequency scaling + 15,000-step fine-tune (122.9M tokens
   at seq 4096) is validated by full validation PPL 3.288 and held-out
   TinyStories test PPL 3.480 (`logs/dense_129m_lc4096.jsonl`,
   `logs/ppl_dense_129m_lc4096_final.txt`).
2. **Prefill scales ≈35× for 8× context** (0.0122 → 0.4326 s), consistent with
   O(L²) attention compute; generation latency (full `generate()`) grows
   6.4× (0.0882 → 0.5681 s), dominated by the prefill term.
3. **Peak VRAM grows with context** (allocated 0.346 → 2.277 GB; reserved
   0.386 → 3.647 GB) — the KV cache (4 KV heads × 64 head-dim × 8 bytes ×
   2 tensors per layer) plus the attention workspace; well within the 16 GB
   device.
4. The 4096 context runs without OOM; the 2× extension is functional end to
   end.

Figure: `reports/figures/long_context_gpu.png`.

---

## 7. Dense vs MoE Results and Discussion [M]

`experiment_results/gpu/dense_moe/dense_moe_benchmark_20261130_081237.json`
(sequential measurement; `dense_129m_best.pt` vs `moe4_best.pt`; 512-token
prompt; max_new 16; 1 warmup + 3 repeats).

| Metric | Dense 129M | MoE-4 | Difference |
|---|---:|---:|---|
| Parameters (total) | 128,994,048 | 113,283,840 | MoE −12.2% |
| Parameters (active/token) | 128,994,048 | 75,535,104 | MoE −41.4% |
| Layers | 12 | 8 | — |
| PPL (4 windows, 2,044 tokens) | 3.8409 | 4.0449 | MoE +5.3% (worse) |
| Inference latency (16 tok, prefill+decode) | 88.66 ms | 118.53 ms | MoE +33.7% (slower) |
| Throughput | 180.46 tok/s | 134.99 tok/s | Dense +33.7% |
| Peak VRAM (allocated) | 0.3463 GB | 0.3086 GB | MoE −10.9% |
| Aux loss (single forward) | — | 0.0802 | ≈ 8 × 0.01 uniform minimum |

**Interpretation (what the numbers do and do not support):**
- **Throughput:** Dense is 33.7% faster (180.46/134.99 = 1.337). MoE does
  ~56% *less* FFN compute per token (37.7M vs 84.9M params touched) and has 4
  fewer layers, yet is slower in wall time — so the MoE *implementation
  overhead* (not the architecture's compute budget) dominates the decode time
  in this run. The mechanism is confirmed by source (§8); the time split is a
  hypothesis [H].
- **VRAM:** MoE's isolated footprint is 10.9% lower (fewer layers, smaller
  active weights). Both footprints are small (≤ 0.35 GB) at 512 context.
- **Parameters:** MoE is smaller in both total and active counts — the
  capacity/efficiency trade-off is real; the benchmark does not measure
  whether the extra capacity buys quality, because the PPL comparison is
  confounded (§9).
- **PPL (3.8409 vs 4.0449):** methodologically fair (same function, data,
  windows; 2,044 target tokens each; aux loss excluded; BF16 for both), but
  **not a quality verdict**: the checkpoints were trained on 1.45B vs 1.057B
  tokens (37.2% gap), and the MoE run ended at 73.6% of its planned budget
  with validation loss still decreasing. A 5.3% PPL gap on 2,044 tokens is
  within the range where budget differences and sampling variance are
  indistinguishable.
- **Design implication for the capstone:** the MoE variant delivers its
  intended parameter/VRAM economy (−12.2% total, −41.4% active, −10.9% peak
  VRAM) at the cost of decode throughput in the *current* Python dispatch
  implementation. The architecture's benefits are real and measured; the
  throughput gap is an implementation property that can be addressed by
  dispatch optimization (§8.5), not evidence against MoE.

Figure: `reports/figures/dense_moe_gpu.png`.

---

## 8. Why MoE Is Slower in the Current Python/PyTorch/ROCm Implementation

### 8.1 Per-token execution path (confirmed by static source audit [S])

**Dense** (`src/model/block.py`, `src/model/ffn.py`): per layer, the token
passes `RMSNorm → GQA attention (RoPE, causal mask) → residual → RMSNorm →
one shared SwiGLU FFN (gate/up 768→3072, down 3072→768) → residual`. The FFN
is a single dense module: at decode (1 token) it is a small but *uniform*
chain of GEMM/matvec operations with fixed shapes; at prefill (L tokens) it is
one large GEMM per weight matrix. No dynamic indexing, no synchronization
points in the FFN path.

**MoE** (`src/model/moe.py`, `forward`): per layer, after the same attention
path, the token passes `RMSNorm → MoE layer → residual`, where the MoE layer
is: `router Linear(768→4)` → `torch.topk(logits, 2)` → `softmax` over the 2
selected scores → **a Python loop over the 4 experts**, in which each expert
(e): `sel = (topk_idx == e)`, `rows = sel.nonzero(as_tuple=True)` (a
GPU→CPU synchronization point), `w = gates[rows]`, `out.index_add_(0, rows,
experts[e](h[rows]) * w)` (dynamic gather → per-expert SwiGLU on the subset →
scatter). The 2 selected experts' outputs are accumulated into a zeroed output
tensor. There is **no token dropping, no capacity factor, no grouped-GEMM or
fused dispatch kernel in the code** — the dispatch is the explicit Python
construct above. [S]

### 8.2 Why the dispatch overhead matters (mechanism analysis [S] + [H])

- **Dense** processes all tokens through one shared FFN: at prefill this is a
  large, regular GEMM (L × 768 × 3072) that GPU backends optimize well; at
  decode it is a fixed-shape matvec chain.
- **MoE** partitions the token batch into per-expert subsets (on average
  T/2 tokens per expert for Top-2 of 4). At **decode (T = 1)** each expert
  receives ~0.5 tokens on average: the per-expert "GEMMs" degenerate to
  matvecs on 0 or 1 rows, and the loop executes 4 iterations per layer × 8
  layers, each with a `nonzero()` synchronization and a dynamic gather/scatter.
  The compute saved by activating only 2 of 4 experts (−56% FFN FLOPs) is
  therefore partly consumed by the dispatch machinery.
- At **prefill (T = 512)** the per-expert subsets are ~256 tokens — larger,
  more efficient GEMMs — so the overhead is amortized; the prefill/decode
  performance profile of MoE differs from decode, and a benchmark that mixes
  them (the measured latency includes prefill) blends the two regimes.
- **What is confirmed [S]:** the Python loop, `nonzero()` (a synchronization
  point), dynamic gather, and `index_add_` scatter all exist in the executed
  inference path; there is no fused/grouped alternative in the code.
- **What is a hypothesis [H] (not profiler-confirmed):** the relative time
  shares of (a) GPU→CPU synchronization in `nonzero()`, (b) kernel launch
  overhead of the many small operations, (c) poor GPU utilization of the
  small/irregular per-expert GEMMs, and (d) memory movement for
  gather/scatter. Identifying the dominant term requires a per-component
  profiler run (e.g., `torch.profiler` on a single decode step) — **not
  performed in this audit** (no GPU work allowed).
- **ROCm/PyTorch context [S][H]:** PyTorch on ROCm executes through the
  CUDA-compatible API namespace over HIP; `device="cuda"` is a naming
  property, not an NVIDIA platform. Performance depends on the actual kernels
  the backend selects for each operation. Regular, large, fixed-shape
  operations (dense GEMM) are typically well optimized in the backend
  libraries; dynamic-shape, small, and irregular operations (per-expert
  subsets, gather/scatter) have less optimization headroom and more
  launch/synchronization exposure. This is a property of the *current
  implementation's operation mix* on this backend — **not** a general
  attribution to AMD hardware or to ROCm as a platform, and no claim is made
  that MoE uses (or lacks) any specific dedicated kernel: the source shows
  plain PyTorch operations only.

### 8.3 Confidence-tiered summary

**Confirmed by the measured data [M]:** Dense 180.46 tok/s; MoE 134.99 tok/s
(Dense 33.7% higher); MoE peak VRAM 10.9% lower; MoE total parameters 12.2%
lower (active 41.4% lower).

**Confirmed by static source audit [S]:** the Python expert loop, `nonzero()`
synchronization, dynamic gather, `index_add_` scatter, Top-2 of 4 routing,
softmax gating, no token dropping/capacity factor, no grouped-GEMM/fused
dispatch in the code; the dense path's single shared SwiGLU; the
prefill-inclusive latency measurement.

**Hypotheses requiring a profiler [H]:** kernel launch overhead; GPU
synchronization cost in `nonzero()`; poor GPU utilization from small/irregular
per-expert GEMMs; backend optimization mismatch for the MoE operation mix;
memory-movement cost of gather/scatter.

### 8.4 Correct conclusion (stated verbatim)

> With the current Python/PyTorch/ROCm implementation, MoE-4 has lower
> throughput than the dense model in this benchmark, despite fewer total
> parameters and lower peak VRAM. The result reflects the performance of these
> two specific implementations/checkpoints; it does **not** prove that MoE in
> general is slower than dense.

### 8.5 Future optimization directions (proposed only — not implemented in this task)

1. Vectorized dispatch (single-pass routing without per-expert Python loops).
2. Grouped/batched GEMM over the per-expert subsets (fixed or padded shapes).
3. Fused routing/dispatch/combine kernels (e.g., a dedicated MoE kernel
   compatible with ROCm).
4. Reducing dynamic indexing (precomputed segment offsets instead of
   `nonzero()`).
5. Optimized gather/scatter (e.g., `index_add_` alternatives with fewer
   synchronization points).
6. Separating prefill and decode in the benchmark so the two regimes are
   reported independently.

---

## 9. Fairness and Validity Limitations

Three distinct notions are kept separate:

1. **Fairness of the measurement (CONFIRMED fair [S]):** both models were
   benchmarked under identical inference conditions — same tokenizer, data,
   512-token prompt, greedy decoding without EOS, KV-cache ON, BF16, SDPA
   default attention, 1 warmup + 3 timed repeats, CUDA sync around every timed
   region, sequential load→benchmark→free with per-model peak-VRAM reset, and
   the same `ppl()` function/data for PPL. No bug in the benchmark code was
   found that would bias either model.
2. **Fairness of the checkpoints (NOT equal [M]):** `dense_129m_best.pt` is at
   step 118,000 (≈1.45B training tokens); `moe4_best.pt` is the last best
   save at step 86,000 (≈1.057B tokens) — a 37.2% budget gap. The MoE run
   ended at step 92,000 of 125,000 (73.6% of plan) with validation loss still
   decreasing (1.2800 → 1.2782 over the last 6 validations); the exact stop
   reason is unknown (no stdout log was saved). Depth differs (12 vs 8 layers)
   and the FFN designs differ by construction. (The benchmark JSON's "1.57B vs
   1.13B" figures are the full-run totals, not the checkpoint budgets — a
   metadata inaccuracy identified in the fairness audit.)
3. **Fairness of the architecture comparison (NOT a controlled experiment):**
   with different depth, budget, and completion state, the comparison cannot
   support "dense is a better architecture than MoE" (or the reverse).

**PPL-specific limits:** 4 windows (2,044 target tokens) per model — a small
sample; unequal training budgets; MoE not at the end of its budget; BF16
logits. The 5.3% gap (3.8409 vs 4.0449) is therefore **not** attributable to
architecture. **We do not conclude that MoE has lower architectural quality.**

**The 768M-token warning** printed during the benchmark is a config-time check
assuming a single-GPU world (6 global batch); the actual training runs were
2-GPU DDP (12,288 tokens/step — verified from `tokens_seen` in both training
logs). Early stopping was active for the actual runs (it triggered for Dense at
step 128,000, exactly 5 non-improving validations after the last best at
118,000).

**Metadata semantics:** `gpu_count: 3` = visible devices (2 dGPUs + 1 iGPU),
not participating GPUs (one device was used); `device: "cuda"` = PyTorch's
CUDA-compatible API namespace on ROCm/HIP, not NVIDIA CUDA.

---

## 10. Expert Utilization and Auxiliary Loss [M]

- **Per-expert utilization (authoritative, from the full training log
  `logs/moe4.jsonl`):** 25.21% / 25.25% / 24.80% / 24.73% — reproduced
  exactly by aggregating 9,827 training records × 8 layers = 78,616
  layer-expert samples. Per-layer utilization is logged for **all 8 layers**
  in every record; the last 100 records show min_util ≥ 23.3% in every layer —
  **no expert collapse in the final state, and no layer-level collapse masked
  by averaging** (early training showed imbalance, min_util 0.42% at step ~20,
  resolved by training + aux loss).
- **Auxiliary loss:** the benchmark's single-forward aux loss (0.0802) equals
  8 layers × ≈0.0100 — the theoretical uniform minimum (0.01 × 4 × 0.25 per
  layer) — confirming near-uniform routing; the training log's aux loss
  (0.0800 at the end) matches. The aux loss is part of the training objective
  (`loss = (ce + aux) / grad_accum`, `src/train.py:654,668`), so the router
  receives gradients from both the main loss (gating weights) and the
  load-balancing term.
- **What balanced utilization does and does not show:** ~25% per expert means
  the *load balancing* objective worked (no expert is starved or saturated).
  It is **not** evidence that the experts learned distinct specializations;
  specialization quality is not measured by utilization and is not claimed
  here.

---

## 11. Requirement Compliance Matrix

Checklist against the **15 known requirements from the audit task** (the
original spec document was not found in the repository — see the spec note at
the top). Statuses: COMPLETE (implementation + confirming evidence), PARTIAL,
NOT DONE, UNVERIFIED.

| # | Requirement | Implementation / file | Evidence / result | Status | Gap / next action |
|---:|---|---|---|---|---|
| 1 | Decoder-only (Qwen3-style) from scratch, `torch.nn.Module` | `src/model/{model,block,attention,ffn,rope,rmsnorm,moe}.py` | No `transformers`/`AutoModelForCausalLM` import in `src/` (source search); 174 test functions; unit tests PASS | **COMPLETE** | — |
| 2 | BPE tokenizer | `src/tokenizer/train_tokenizer.py` | Byte-level BPE 32,768, trained from scratch, custom config; EN round-trip lossless & deterministic (`tests/test_core_correctness.py`) | **COMPLETE** | — |
| 3 | GQA | `src/model/attention.py`, configs | 12 query / 4 KV heads (n_rep = 3), head_dim 64, GQA expansion in attention | **COMPLETE** | — |
| 4 | RoPE, 2–4× context extension | `src/model/rope.py`; LC4096 fine-tune | 2× base-frequency scaling implemented + 15,000-step fine-tune; measured val PPL 3.288, test PPL 3.480; position interpolation implemented (unused) | **COMPLETE** | — |
| 5 | Autoregressive inference | `src/generate.py` | Greedy/temperature/top-k/top-p, EOS stop, validation, KV-cache on/off; unit tests PASS | **COMPLETE** | — |
| 6 | KV cache | `src/kv_cache.py` | Dynamic cache (append/reset/overflow guard, input validation); GPU 2×2 benchmark at 4 lengths | **COMPLETE** | — |
| 7 | Dense FFN + MoE Top-2 | `src/model/ffn.py`, `src/model/moe.py` | SwiGLU dense; 4 experts, Top-2 softmax gating, no token dropping/capacity | **COMPLETE** | — |
| 8 | MoE auxiliary loss | `src/model/moe.py`, `src/train.py:654,668` | Switch-style formula; `loss = (ce + aux)/accum`; aux in training log (0.080 at end) | **COMPLETE** | — |
| 9 | INT8 / FP8 quantization | `src/quant/quantize.py`, `src/eval/quant_ppl.py` | **INT8:** weight-only, symmetric, per-channel; 8/8 unit tests PASS; 4.0× weight-payload compression; PPL degradation ≤ 0.023% (8,192 test tokens); INT8 *compute* unavailable on gfx1200 (no INT8 GEMM kernel in ROCm 10.2) — storage-only, stated explicitly. **FP8:** no kernel on the target hardware; explicitly not implemented | **PARTIAL** (INT8 complete, FP8 not done) | FP8 out of scope for the hardware; state explicitly in the report (done in README/report) |
| 10 | NIAH evaluation | `src/eval/niah.py`; `experiments/07_needle_ft/` | Base model 0/20 (0%); Needle-FT v2: 18/20 (90%) Track A, 378/400 (94.5% sample-level), 17/20 (85% code-level); substring scoring; full error analysis of the 22 wrong cases (all digit-level near-misses) | **COMPLETE** | — |
| 11 | KV cache profiling at L = 128/512/1024/2048 | `src/eval/bench_kv_cache.py` | GPU 2×2 matrix covers exactly these 4 lengths: TTFT, TPOT, total, throughput, peak VRAM (allocated + reserved), backend + cache metadata | **COMPLETE** | — |
| 12 | Long-context evaluation | `src/eval/bench_long_context.py`; NIAH at 4 lengths | GPU fixed-target PPL + prefill/generation latency + peak VRAM at 512/1024/2048/4096 (official profile, 32 samples); NIAH across 4 context lengths × 5 depths | **COMPLETE** | — |
| 13 | IEEE/ICLR-style report, 6–8 pages | `reports/main_report.md` (630-line Markdown draft, full structure, 7 figures) | Draft v2 complete in Markdown; **PDF not typeset** — the 6–8 page count is a target, not a verified fact (stated in the report header) | **PARTIAL** | Typeset to IEEE PDF and verify page count before claiming it |
| 14 | GitHub project, clearly deployable/runnable | local repository (complete, runnable via README commands) | **No `.git` repository and no GitHub URL found** in the working copy (searched README, docs, reports); all run commands are documented in the README | **UNVERIFIED** | Initialize git / push to GitHub (or provide the URL) before submission |
| 15 | Demo | README "Chạy" section: `python3 src/generate.py --ckpt checkpoints/dense_129m_lc4096_final.pt --prompt 'Once upon a time'` | One-command inference demo is documented and the script exists (`src/generate.py` CLI); **no dedicated demo script/recorded demo output**; not executed in this audit (no GPU work allowed) | **PARTIAL** | Optionally add a `demo.py`/recorded demo output |

**Cross-cutting documentation gaps found (not in the 16-item list):**
- `reports/main_report.md` (Draft v2) **predates the 2026-11-30 GPU runs**:
  §6.1 says GPU benchmarks are "pending", and §7.3/7.5/7.6 report only CPU
  results. The GPU results must be added (or this audit's §5–§7 cited) before
  submission.
- `reports/main_report.md` §5.2 describes the **old** attention implementation
  ("force EFFICIENT_ATTENTION on CUDA; inference path uses explicit
  matmul"); the current code uses SDPA (default) with an explicit causal mask
  for both paths plus a selectable manual reference backend.
- `reports/main_report.md` §6.3 lists `moe4_best.pt (step 92000)`; the
  best-checkpoint selection rule (replayed over the logged validation records)
  gives a last best save at **step 86,000** (92,000 is the end of the run).
  The checkpoint's internal step metadata cannot be verified without loading it
  (forbidden in this audit) — flag for verification.
- The README references `runs/RETRAIN_20261129_120632/...` for NIAH v2
  results; the actual path is
  `experiments/07_needle_ft/runs/RETRAIN_20261129_120632/...` (the `runs/`
  directory at the root does not exist).
- The README's "43 unit tests" figure is stale (the suite now has 174 test
  functions).
- `experiment_results/niah/` and `experiment_results/post_eval/` contain
  **failed** orchestrator runs (exit code 2, 2026-11-28); the actual NIAH v2
  results were produced via the `experiments/07_needle_ft/` path. Worth a
  footnote so the failed orchestrator artifacts are not mistaken for results.

---

## 12. Remaining Work and Recommendations (priority order)

**P0 — before submission:**
1. **Update `reports/main_report.md` and `README.md` with the 2026-11-30 GPU
   results** (KV-cache 2×2, long-context official, Dense-vs-MoE sequential) —
   the current draft says "GPU pending" and reports only CPU numbers; also
   fix §5.2 (attention description) and §6.3 (MoE checkpoint step).
2. **Typeset the IEEE PDF** and verify the 6–8 page count (requirement 13).
3. **Fix the benchmark metadata** in `bench_dense_moe.py` output: checkpoint
   budgets (1.45B / 1.057B), active parameter count, `gpu_count` semantics
   (visible devices; 1 GPU used), "ROCm (CUDA-compatible API)" naming —
   metadata-only, no re-measurement needed.
4. **Fix the README paths** (`runs/...` → `experiments/07_needle_ft/runs/...`;
   test count).
5. **Provide the GitHub repository** (initialize git / push, or state the URL)
   — requirement 14.

**P1 — strengthens the scientific claims:**
6. **Profile one MoE decode step** (`torch.profiler`, user-run) to split
   synchronization vs small-GEMM vs launch overhead — converts the §8.2
   hypotheses into evidence.
7. **Larger PPL sample** (e.g., 32 windows instead of 4) for the Dense-vs-MoE
   PPL estimate.
8. **Verify the `moe4_best.pt` step metadata** (load the checkpoint's
   metadata field) to resolve the 86,000 vs 92,000 discrepancy.

**P2 — optional / out of scope for the current deadline:**
9. MoE dispatch optimization (grouped GEMM / vectorized dispatch — §8.5) if
   a speed claim for MoE is desired.
10. Investigate the MoE early-stop cause (no stdout log saved).
11. A dedicated `demo.py` with recorded output (requirement 15).

**Do NOT redo (valid results already exist):** the three 2026-11-30 GPU
benchmarks, the pretraining/long-context/NIAH/INT8 results, and the CPU
exploratory runs (retained as history). No retraining is required or
recommended.

---

## 13. Reproducibility

**Environment:** Docker `rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0`,
container `dutai-llm` (mount `/home/liltide/dutai-llm-project` → `/workspace`,
`/dev/kfd` + `/dev/dri`, `--ipc=host --network=host --shm-size=8g`); PyTorch
2.15.0+rocm10.2.0, ROCm 7.17.26434 (as recorded), Python 3.12.3.

**Data pipeline (README):** TinyStories parquet → `data/raw/` →
`./scripts/check_data.sh` → `./scripts/build_corpus.sh` (99/1 split, sha1
dedup, manifest) → `python3 src/tokenizer/train_tokenizer.py --text
data/corpus/train.txt --out data/tokenizer/tokenizer.json` →
`python3 src/data/tokenize_corpus.py` → `data/tokenized/{train,val,test}.bin`.

**Checkpoints used:** `checkpoints/dense_129m_lc4096_final.pt` (benchmarks 1–2),
`checkpoints/dense_129m_best.pt` + `checkpoints/moe4_best.pt` (benchmark 3);
INT8 variants `*_int8.pt`; NIAH v2 checkpoint
`experiments/07_needle_ft/runs/RETRAIN_20261129_120632/checkpoints/needle_ft_v2.pt`.

**Benchmark commands (as run on 2026-11-30):**
```bash
# pre-check
docker exec dutai-llm bash -c "bash scripts/monitor_gpu_benchmark.sh"
# 1. KV cache 2x2
docker exec dutai-llm bash -c "cd /workspace && python3 src/eval/bench_kv_cache.py --device cuda --lengths 128 512 1024 2048 --max-new 16 --repeats 3 --backends manual sdpa --out experiment_results/gpu/kv_cache"
# 2. Long context (official profile)
docker exec dutai-llm bash -c "cd /workspace && python3 src/eval/bench_long_context.py --device cuda --lengths 512 1024 2048 4096 --max-new 16 --repeats 3 --profile official --out experiment_results/gpu/long_context"
# 3. Dense vs MoE (sequential)
docker exec dutai-llm bash -c "cd /workspace && python3 src/eval/bench_dense_moe.py --device cuda --max-new 16 --repeats 3 --ppl-samples 4 --seq-len 512 --out experiment_results/gpu/dense_moe"
```

**Output files:** `experiment_results/gpu/kv_cache/kv_cache_benchmark_20261130_080358.{json,csv,log}`,
`experiment_results/gpu/long_context/long_context_benchmark_20261130_081148.{json,csv,log}`,
`experiment_results/gpu/dense_moe/dense_moe_benchmark_20261130_081237.{json,csv,log}`
(timestamped; collision-checked; history preserved).

**Figures (generated from the result JSONs, CPU-only):**
`reports/figures/kv_cache_gpu_2x2.png`, `reports/figures/long_context_gpu.png`,
`reports/figures/dense_moe_gpu.png` (plus the pre-existing
`kv_cache_on_off.png`, `int8_tradeoff.png`, `dense_moe.png`,
`long_context.png`, `niah_v2_heatmap.png`, `niah_v2_errors.png`,
`training_curves.png`).

---

## 14. Conclusion

The project delivers a complete, from-scratch decoder-only LLM stack on a
consumer AMD ROCm platform: a self-trained BPE tokenizer, a 129M dense model
and a MoE-4 Top-2 variant with a Switch-style auxiliary loss (balanced
routing, no collapse — 78,616-sample verification), a 2× RoPE-scaled
long-context extension (val PPL 3.288, test PPL 3.480), a dynamic KV cache
with a measured 1.18–8.78× end-to-end speedup growing with context length, INT8
weight-only quantization (4.0× payload compression, ≤ 0.023% PPL degradation,
storage-only on gfx1200), and a NIAH fine-tune lifting held-out retrieval from
0% to 94.5% sample-level (85% code-level) with a full error analysis.

The Dense-vs-MoE GPU benchmark is a **fair measurement of two unequal models**:
the dense model is 33.7% faster in throughput and the MoE model uses 10.9%
less peak VRAM with 12.2% fewer total (41.4% fewer active) parameters. The
MoE throughput gap is traced by static source audit to the Python expert
dispatch (loop + `nonzero()` synchronization + dynamic gather + `index_add_`
scatter); the time split among synchronization, small-GEMM inefficiency, and
kernel launch overhead remains a hypothesis pending a profiler run. Because the
checkpoints differ in depth (12 vs 8 layers) and training budget (1.45B vs
1.057B tokens, with the MoE run ended at 73.6% of plan), the 5.3% PPL gap is
not attributable to architecture, and no claim is made that MoE architectures
are slower or lower quality in general.

Of the 15 known requirements, 11 are COMPLETE, 3 PARTIAL (INT8 complete / FP8
not done — no kernel on the target hardware; IEEE PDF not yet typeset; demo
limited to the documented one-command inference),
and 1 UNVERIFIED (GitHub repository — no `.git`/URL in the working copy). The P0
items in §12 (report/README update with the GPU results, PDF typesetting,
metadata fixes, path fixes, GitHub) are the minimum work
remaining before submission; no benchmark or training rerun is required.
