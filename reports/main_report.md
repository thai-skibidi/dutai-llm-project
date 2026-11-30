# Building, Optimizing, and Aligning a Decoder-Only LLM from Scratch

**Capstone Project — dutai-llm-project**
*Draft v3 — 2026-11-30. Format: Markdown; IEEE/ICLR-style PDF typeset at
`reports/main_report.pdf` (academic-style layout — the IEEE two-column
template was not available in the environment; see §13). GPU benchmarks
completed 2026-11-30 (§7).*

> **Status legend:** ✅ verified from artifacts · ⚠️ partial/limited · TBD = not yet measured.
> All numbers below are taken from source code, config, training logs, and result JSONs — not from the stale README.

---

## 1. Abstract

We present the design, implementation, and empirical evaluation of a **decoder-only
Transformer language model built entirely from scratch** in pure PyTorch
(`torch.nn.Module`), without relying on `AutoModelForCausalLM` or any packaged
model/inference engine. The system comprises a self-trained byte-level BPE
tokenizer (32K vocabulary), a 129M-parameter decoder with **Grouped-Query
Attention (GQA)**, **RoPE** positional encoding with **base-frequency scaling**
for 2× context extension, **SwiGLU** feed-forward, and a **Mixture-of-Experts
(MoE)** Top-2 variant with an auxiliary load-balancing loss. We implement a
dynamic **KV cache** for autoregressive inference and **INT8 weight-only
quantization** for storage compression.

On a 2× AMD RX 9060 XT (ROCm) platform, we pre-train the dense model on
**TinyStories** (1.57B tokens) reaching a validation PPL of 3.431, then
fine-tune it to a **4096-token context** (RoPE scaling ×2) reaching a
validation PPL of 3.288 and a held-out TinyStories test PPL of **3.480**. A
task-specific **Needle-in-a-Haystack (NIAH) fine-tune (v2)** — with a corrected
causal label alignment — lifts held-out NIAH retrieval from **0% (base) to
94.5%** (a **substring-based sample-level** accuracy, i.e. the expected code
string present in the generated text; **not** full-output exact-match accuracy;
code-level 17/20 = 85%) on a 400-sample held-out test set with disjoint code
pools, and 90% on a 20-sample NIAH track. On the 2× RX 9060 XT (ROCm)
platform we benchmark (GPU, 2026-11-30): the KV cache in a 2×2 matrix
(backend × cache) — 1.18× → 8.78× end-to-end speedup growing with context
length; long-context scaling (fixed-target PPL, official profile) — PPL
3.2149 → 3.1645 from L=512 to L=4096, prefill ≈35× for 8× context, peak VRAM
0.346 → 2.277 GB; and dense vs MoE under identical conditions — Dense 33.7%
faster in throughput, MoE 10.9% lower peak VRAM with 12.2% fewer total
(41.4% fewer active) parameters, with the MoE throughput gap traced by source
audit to the Python expert dispatch (mechanism confirmed; time split
profiler-pending). We also benchmark INT8 quantization and provide an error
analysis of the NIAH fine-tune.

**Keywords:** decoder-only transformer, GQA, RoPE, mixture-of-experts, KV cache,
INT8 quantization, needle-in-a-haystack, from-scratch LLM.

---

## 2. Introduction

### 2.1 Problem statement

Building a capable language model requires integrating many interacting
components — tokenization, architecture, positional encoding, attention
optimizations, training, and inference — each of which is typically provided by
large packaged libraries. This project reconstructs the full stack from first
principles to (i) demonstrate a correct, verifiable implementation of each
component, and (ii) empirically measure the effect of each optimization
(GQA, RoPE scaling, MoE, KV cache, INT8) on quality, speed, and memory.

### 2.2 Objectives and scope

- Implement a decoder-only Transformer (GQA, RoPE, SwiGLU, RMSNorm) in pure
  PyTorch, with causal LM loss and autoregressive generation.
- Self-train a byte-level BPE tokenizer (32K) on the training corpus.
- Pre-train a 129M dense model and a MoE-4 variant on TinyStories.
- Extend context to 4096 tokens via RoPE base-frequency scaling (×2).
- Implement and benchmark a dynamic KV cache (ON vs OFF).
- Implement INT8 weight-only quantization and measure the size/quality trade-off.
- Perform a task-specific NIAH fine-tune (v2) and analyze its errors.

### 2.3 Contributions

Our contributions are **implementation, integration, and empirical evaluation**
of known techniques (we do not claim novel algorithms):

1. A complete from-scratch decoder-only stack (tokenizer → model → training →
   inference → evaluation) with per-component unit tests.
2. An empirical comparison of dense vs MoE (Top-2, auxiliary load-balancing
   loss) with routing statistics showing no expert collapse.
3. A 2× long-context extension via RoPE base-frequency scaling, with a
   measured validation/test PPL.
4. A KV-cache ON/OFF benchmark quantifying the autoregressive speedup.
5. An INT8 weight-only quantization with a measured 4.0× size reduction and
   negligible PPL degradation, with an explicit statement that INT8 *compute*
   is unavailable on the target hardware.
6. A corrected NIAH fine-tune (v2) with a held-out evaluation and error
   analysis.

### 2.4 Paper organization

Section 3 reviews related work. Section 4 describes the methodology. Section 5
details the system architecture. Section 6 gives the experimental setup.
Section 7 reports results. Section 8 presents the error analysis. Section 9
discusses findings and limitations. Section 10 covers ethics and limitations.
Section 11 concludes. Section 12 gives the requirement-compliance checklist.
Section 13 gives reproducibility (commands, configs, checkpoints, output
files). Section 14 lists references.

---

## 3. Related Work

**Transformer language models.** The original Transformer [1] introduced the
encoder-decoder architecture with scaled dot-product attention. The
decoder-only variant (GPT [2], [3]) became the dominant paradigm for
autoregressive language modeling, predicting each token from all previous
tokens under a causal mask.

**Positional encoding.** Sinusoidal and learned positional embeddings [1] were
superseded by **Rotary Position Embedding (RoPE)** [4], which encodes position
by rotating query/key vectors by a position-dependent angle. RoPE variants for
long-context extension include **base-frequency (theta) scaling** [12] and
**position interpolation** [5]; we use base-frequency scaling (θ′ = θ·f).

**Grouped-Query Attention.** Multi-Query and **Grouped-Query Attention (GQA)**
[6] reduce the number of key/value heads relative to query heads, cutting KV
cache memory and inference cost with minimal quality loss. We use GQA with
12 query heads and 4 KV heads (n_rep = 3).

**Mixture-of-Experts.** Sparse MoE [7], [8] replace the dense FFN with multiple
experts and a Top-K router, increasing capacity at fixed per-token compute.
**Auxiliary load-balancing losses** [8] prevent routing collapse by penalizing
expert load imbalance. We implement Top-2 softmax gating with a Switch-style
auxiliary loss.

**KV cache.** Caching keys/values during autoregressive decoding [9] avoids
recomputing attention over the full prefix each step, the standard inference
optimization we benchmark (ON vs OFF).

**Quantization.** Weight-only INT8 quantization [10] compresses storage by
~4×; on consumer GPUs without INT8 GEMM kernels, the benefit is storage-only
(we verify this on our hardware).

**Needle-in-a-Haystack.** NIAH [11] probes a model's ability to retrieve a
fact ("needle") embedded at varying depths in a long context. We use it both as
a diagnostic and as the objective of a task-specific fine-tune.

---

## 4. Methodology

### 4.1 Tokenizer

We train a **byte-level BPE** tokenizer (vocabulary 32,768) on the training
corpus using the `tokenizers` library with a fully custom configuration:
byte-level pre-tokenization, a byte-level decoder, `min_frequency=2`, and four
special tokens (`<unk>=0`, `<bos>=1`, `<eos>=2`, `<pad>=3`). The tokenizer is
trained from scratch (not a pretrained tokenizer) and is the **single**
tokenizer used across pretraining, SFT, NIAH, and inference, guaranteeing
token-ID consistency. English round-trip encode/decode is lossless and
deterministic (verified, §7.1).

### 4.2 Architecture

The model is a 12-layer decoder-only Transformer (129M parameters, tied
embeddings):

- **Token embedding** → `nn.Embedding(32768, 768)`.
- **Per-layer block** (pre-norm, residual):
  `x = x + Attn(RMSNorm(x));  x = x + FFN(RMSNorm(x))`.
- **Causal GQA attention**: 12 query heads, 4 KV heads (n_rep=3), head_dim 64,
  RoPE on Q and K, causal mask; selectable backend — **SDPA (default)** with an
  explicit causal mask (standard and offset/cache positions) and a **manual**
  reference implementation (explicit matmul + causal mask + softmax) for
  controlled benchmarking (§5.2).
- **SwiGLU FFN**: `down(silu(gate(x)) · up(x))`, intermediate 3072, no bias.
- **RMSNorm** computed in FP32 for stability.
- **LM head** (tied with the embedding) produces logits.

The **MoE-4** variant replaces the dense FFN in each block with 4 SwiGLU
experts and a Top-2 softmax router (auxiliary load-balancing loss, §5.3).

### 4.3 Training

We train with AdamW (β=(0.9, 0.95), weight decay 0.1), linear warmup + cosine
decay, gradient clipping (1.0), BF16 mixed precision with FP32 master weights,
and gradient checkpointing. Checkpointing is atomic with validation and
resume support; DDP (2-GPU) is verified stable. The MoE auxiliary loss is added
to the training objective: `loss = (CE + aux) / grad_accum`.

### 4.4 Long-context extension

We extend the 2048-token context to 4096 via **RoPE base-frequency scaling**
(θ′ = θ·2.0), applied to the model *before* fine-tuning so the model learns to
use the extra context. We fine-tune for 15,000 steps (seq_len 4096, batch 1,
grad-accum 2, LR 5e-5, fresh warmup 500 + cosine). Position interpolation is
implemented but not used (we use base-frequency scaling only).

### 4.5 KV cache

We implement a dynamic KV cache as pre-allocated `(B, H_kv, max_len, D)`
tensors per layer that track the current position, append new K/V slices, and
reset between requests. Inference runs in two modes: **ON** (prefill once,
decode with the cache) and **OFF** (recompute attention over the full prefix
each step). Both modes use the same checkpoint, input, batch size, output
length, dtype, and greedy decoding.

### 4.6 INT8 quantization

We implement **INT8 weight-only, symmetric, per-channel** quantization:
`scale[c] = max(|W[c,:]|)/127`, `Q = round(W/scale).clamp(-127,127)`. All 2D
weight tensors (Linear + embedding) are quantized; 1D RMSNorm gammas pass
through. We explicitly distinguish three inference modes and report only the
**storage-only** mode as measured (dequantize to FP32/BF16 → normal inference);
INT8 *compute* is unavailable on gfx1200 (no INT8 GEMM kernel in ROCm 10.2).

### 4.7 NIAH fine-tune (v2)

The NIAH fine-tune (v2) uses causal labels
`[-100]·(P-1) + response_ids + [-100]`, so `logits[P-1] = P(r0 | prompt)` is
trained. It uses a larger, disjoint code pool (100 train / 20 val / 20 test),
4 context lengths × 5 needle depths, 500 optimizer steps, LR 5e-5, and a fresh
optimizer from the LC4096 base checkpoint.

---

## 5. System Architecture

### 5.1 Model forward

`input_ids (B, S)` → embedding → 12 blocks (RMSNorm → GQA attention → residual;
RMSNorm → SwiGLU/MoE → residual) → final RMSNorm → LM head → `logits (B, S, V)`.
Causal LM loss: `CE(logits[:, :-1], input_ids[:, 1:])` (prompt masked with -100
for fine-tuning). Generation: greedy/temperature/top-k/top-p with optional KV
cache and early EOS stop.

### 5.2 Attention (selectable backend)

Causal attention has a selectable backend: **SDPA
(`torch.nn.functional.scaled_dot_product_attention`) is the default** for both
training and inference, using an explicit causal `attn_mask` that handles both
the standard mask (no cache) and the offset mask (cache, `start_pos > 0`); a
**manual** backend (explicit matmul + causal mask + softmax) is available as a
reference implementation for controlled benchmarking. GQA is handled by
expanding the 4 KV heads to the 12 query heads. PyTorch selects the
appropriate SDPA sub-backend for the device/dtype; on ROCm we do **not** force
or verify a specific sub-backend, and we make no claim of a particular fused
kernel (unverified).

### 5.3 MoE Top-2

Router `Linear(D → E)` → Top-2 selection → softmax gating over the 2 selected
scores → per-expert dispatch (each expert sees only its assigned tokens) →
weighted aggregation. The **auxiliary load-balancing loss**
`L_aux = coef · N · Σ_i (f_i · P_i)` (f_i = normalized fraction of (token, slot)
pairs routed to expert i; P_i = mean router probability) is added to the
training objective. Running statistics track per-expert utilization, routing
entropy, and load imbalance.

### 5.4 KV cache

Per-layer `(B, H_kv, max_len, D)` tensors; `update()` appends the new K/V slice
and returns the full cached K/V up to the current position; `reset()` clears the
position; an overflow guard raises on exceeding `max_len`. Batch is handled by
the leading dimension.

---

## 6. Experimental Setup

### 6.1 Hardware and software

- **GPU:** 2× AMD Radeon RX 9060 XT (16 GB), ROCm 10.2.0, PyTorch 2.15.0+rocm,
  Python 3.12.3 (Docker `dutai-llm`).
- **CPU:** 16 threads, 16 GB DDR5 (used for CPU benchmarks in this draft).
- **GPU benchmarks completed 2026-11-30** (KV-cache 2×2, long-context
  official, dense-vs-MoE sequential — §7). The earlier CPU runs are retained
  as exploratory history and are labeled as such.
- **Naming:** `device="cuda"` is PyTorch's CUDA-compatible API namespace on
  ROCm/HIP — these are ROCm runs, not NVIDIA CUDA. `gpu_count: 3` in the
  result JSONs is the number of *visible* devices (2 dGPUs + 1 iGPU); one GPU
  (device 0, the RX 9060 XT) was used per benchmark.

### 6.2 Dataset

**TinyStories** (4 train shards, 1.79M docs, 1.6B chars). Split: train/val 99/1
(seed 42, sha1 dedup). Test: from the validation parquet (excluded from
training), 6,601 exact duplicates filtered, sha1 overlap = 0. Tokenized: train
387.6M, val 3.89M, test 3.13M tokens.

### 6.3 Models and checkpoints

| Model | Config | Params | Context | Checkpoint |
|---|---|---|---|---|
| Dense 129M | `dense_129m.yaml` | 128,994,048 | 2048 | `dense_129m_best.pt` (step 118,000) |
| Dense 129M LC4096 | `dense_129m_lc4096.yaml` | 128,994,048 | 4096 | `dense_129m_lc4096_final.pt` (step 133,000) |
| MoE-4 | `moe4.yaml` | 113.28M total (~75.5M active) | 2048 | `moe4_best.pt` (last best save, step 86,000; run ended 92,000) |
| Needle-FT v2 | (v2 trainer) | 129M | 4096 | `needle_ft_v2.pt` (500 steps) |

> **Checkpoint token budgets (dense-vs-MoE comparison):** `dense_129m_best.pt`
> is at step 118,000 (≈1.45B tokens); `moe4_best.pt` is the last best save at
> step 86,000 (≈1.057B tokens) — a 37.2% gap, verified by replaying the
> best-checkpoint rule (`val_loss` improvement ≥ 0.01, `src/train.py`) over the
> logged validation records. The *full runs* reached 128,000 steps (1.57B) and
> 92,000 steps (1.13B) respectively; the MoE run ended at 73.6% of its planned
> 125,000 steps with validation loss still decreasing (1.2800 → 1.2782 over
> the last six validations). The exact MoE stop reason is unknown (no stdout
> log was saved).

### 6.4 Evaluation metrics

Validation/test PPL (teacher-forced CE), NIAH exact/substring match, KV-cache
TTFT/TPOT/tok-s, INT8 size ratio and PPL degradation. All benchmarks report
warmup, repeats, dtype, checkpoint, and device.

---

## 7. Results

### 7.1 Tokenizer (verified)

Byte-level BPE, vocab 32,768, special tokens `<unk>=0 <bos>=1 <eos>=2 <pad>=3`.
English round-trip (sentences, contractions, punctuation, numbers, newlines,
mixed case, `CODE-xxxxxx`) is **lossless and deterministic**; encode is
deterministic; save/load round-trips. (CPU-tested, `tests/test_core_correctness.py`.)

### 7.2 Pretraining (verified)

| Model | Steps (full run) | Tokens (full run) | Val PPL |
|---|---|---|---|
| Dense 129M | 128,000 | 1.57B | 3.431 |
| MoE-4 | 92,000 | 1.13B | 3.590 |
| Dense 129M LC4096 (FT 15k) | 133,000 | — | **3.288** |
| **TinyStories test PPL (LC4096)** | — | — | **3.480** |

> **Checkpoint budgets differ from full-run totals** (used by the dense-vs-MoE
> benchmark): Dense best = step 118,000 (≈1.45B); MoE best = step 86,000
> (≈1.057B) — see §6.3.

MoE routing (final): per-expert utilization ≈ 0.25, load imbalance < 0.03,
routing entropy > 0.7 → **no routing collapse**.

### 7.3 KV cache ON vs OFF (CPU, exploratory)

> ⚠️ **CPU exploratory measurement** (FP32, batch 1, max_new=8, 1 warmup +
> **1 timed repeat** per configuration, greedy). Each configuration is a
> **single timed measurement** (no repeated trials), so these are indicative,
> not statistically robust. **Superseded for speed claims by the GPU 2×2
> benchmark in §7.3a** (completed 2026-11-30).

| L | Mode | TTFT (s) | TPOT (s) | Total (s) | tok/s | ON/OFF speedup (total) | TPOT speedup |
|---|---|---|---|---|---|---|---|
| 128 | ON | 5.20 | 0.227 | 6.79 | 1.18 | — | — |
| 128 | OFF | 4.93 | 4.598 | 37.11 | 0.22 | **5.5×** | **20.3×** |
| 512 | ON | 5.85 | 0.328 | 8.15 | 0.98 | — | — |
| 512 | OFF | 4.27 | 4.218 | 33.80 | 0.24 | **4.1×** | **12.9×** |
| 1024 | ON | 6.58 | 0.198 | 7.97 | 1.00 | — | — |
| 1024 | OFF | 9.97 | 9.570 | 76.96 | 0.10 | **9.7×** | **48.3×** |
| 2048 | ON | 6.97 | 0.334 | 9.31 | 0.86 | — | — |
| 2048 | OFF | 28.77 | 12.161 | 113.89 | 0.07 | **12.2×** | **36.4×** |

**Observation:** KV-cache ON is 4.1–12.2× faster end-to-end and 12.9–48.3×
faster per decode token than OFF, with **identical generated tokens** (greedy
consistency verified for all 8 cases). The end-to-end speedup generally grows
with context length because OFF recomputes attention over the full prefix each
step (O(L) per step) while ON is O(1) per step. As a single-measurement CPU
exploratory run, treat the absolute latencies as indicative only.
Figure: `reports/figures/kv_cache_on_off.png`.

### 7.3a KV cache ON vs OFF × attention backend (GPU, final)

> ✅ **GPU benchmarked 2026-11-30** (BF16, batch 1, max_new=16, 1 warmup +
> 3 timed repeats, CUDA sync; `dense_129m_lc4096_final.pt`; 2×2 matrix:
> Manual/SDPA × ON/OFF — each ON/OFF pair uses the **same** backend;
> per-configuration peak-VRAM reset; `greedy_consistent = true` in all 16
> configurations).
> `experiment_results/gpu/kv_cache/kv_cache_benchmark_20261130_080358.json`.

| L | Backend | TTFT ON (s) | TPOT ON (s) | tok/s ON | tok/s OFF | Total speedup | TPOT speedup |
|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | Manual | 0.0049 | 0.00454 | 219.33 | 186.43 | 1.18× | 1.19× |
| 128 | SDPA | 0.0059 | 0.00518 | 191.27 | 157.65 | 1.21× | 1.23× |
| 512 | Manual | 0.0092 | 0.00457 | 205.92 | 103.07 | 2.00× | 2.13× |
| 512 | SDPA | 0.0122 | 0.00520 | 177.28 | 77.76 | 2.28× | 2.48× |
| 1024 | Manual | 0.0219 | 0.00466 | 174.15 | 44.47 | 3.92× | 4.84× |
| 1024 | SDPA | 0.0400 | 0.00598 | 123.59 | 25.41 | 4.85× | 6.57× |
| 2048 | Manual | 0.0691 | 0.00551 | 105.51 | 13.85 | 7.61× | 13.15× |
| 2048 | SDPA | 0.1200 | 0.00667 | 72.69 | 8.28 | 8.78× | 18.10× |

**Findings:**
1. **The KV-cache benefit grows monotonically with context length** (1.18× →
   8.78× end-to-end; 1.19× → 18.10× per decode token), consistent with OFF
   recomputing attention over the full prefix each step (O(L) per step) while
   ON is O(1) per step. TTFT is (nearly) identical between ON and OFF —
   prefill does the same work in both modes.
2. **Manual attention is faster than SDPA at every context length in this run**
   (e.g., 105.5 vs 72.7 tok/s with cache at L=2048). This is a measured
   property of this platform/run. **No claim is made about which SDPA
   sub-backend (flash / mem-efficient / math) was selected on ROCm — that is
   unverified**; SDPA selects it internally.
3. The 2×2 design separates the two effects: the cache effect (A vs B, C vs D)
   is positive and growing; the backend effect (A vs C, B vs D) is negative
   for SDPA in this run — the cache benefit is not an artifact of the
   attention implementation.

Figure: `reports/figures/kv_cache_gpu_2x2.png`.

### 7.4 INT8 quantization (verified, storage-only)

> **Scope note:** the 4.0× ratio is **weight-tensor payload compression**
> (FP32 → INT8 weight bytes), **not** a checkpoint-file-size comparison (the
> `.pt` file also stores metadata/optimizer state, so file-size reduction
> differs). The PPL evaluation is measured on **8192 test tokens only** (not the
> full test set). Maximum PPL degradation across the three models is
> **≤0.023%**. There is **no VRAM-resident INT8 runtime** and **no compute
> speedup** on gfx1200 (no INT8 GEMM kernel in ROCm 10.2).

| Model | Weight payload (FP32) | Weight payload (INT8) | Payload ratio | Max err | PPL orig → quant (8192 tok) |
|---|---|---|---|---|---|
| Dense 129M | 588.1 MB | 147.8 MB | **4.0×** | 0.00178 | 2.6393 → 2.6398 (+0.020%) |
| MoE-4 | 528.1 MB | 132.6 MB | **4.0×** | 0.00203 | 2.7397 → 2.7396 (−0.006%) |
| **Dense LC4096** | 616.6 MB | 154.9 MB | **4.0×** | 0.00207 | 2.5897 → 2.5903 (+0.023%) |

**LC4096 INT8:** ✅ completed this goal (CPU, `checkpoints/dense_129m_lc4096_final_int8.pt`).
**INT8 compute:** not available on gfx1200 (no INT8 GEMM kernel in ROCm 10.2) —
**no compute-speedup or VRAM-resident claim.** Figure: `reports/figures/int8_tradeoff.png`.

### 7.5 Dense vs MoE — CPU comparison under identical inference conditions

> ✅ CPU benchmarked (FP32, batch 1, seq_len=512, max_new=16, 1 warmup + 2
> **interleaved** timed repeats, same validation data, same decoding).
> **Superseded for speed claims by the GPU sequential benchmark in §7.5a**
> (completed 2026-11-30).

| Metric | Dense 129M | MoE-4 | Note |
|---|---:|---:|---|
| Parameters (total) | 129.0M | **113.28M** | MoE has 15.7M fewer |
| Parameters (active, per token) | 129.0M | **~75.5M** | Top-2 of 4 experts |
| PPL (4-window sampled, same data) | **3.8423** | 4.0513 | MoE +5.44% (worse) |
| Inference latency (16 tok) | **9.339 s** | 9.724 s | MoE +4.1% (slower on CPU) |
| Tokens/second | **1.71** | 1.65 | — |
| Peak RSS | 2.92 GB | 2.92 GB | identical |
| Expert utilization (per expert, training log) | — | **25.21% / 25.25% / 24.80% / 24.73%** | balanced, no collapse |
| Auxiliary loss | — | 0.0802 | low (healthy load balancing) |

> **PPL note:** the PPL values are **sampled PPL over 4 validation windows**
> (512 tokens each), **not full validation PPL**. The prior base-2 values
> (2.5422 / 2.6372) were a `2**mean_loss` error; the corrected natural-log
> values are 3.8423 / 4.0513. Legacy values are preserved in
> `experiment_results/cpu/dense_moe/*.legacy`.

> **Expert-utilization note:** the per-expert means (25.21% / 25.25% / 24.80% /
> 24.73%, overall 25.00%) are **computed directly from the full training log**
> (`logs/moe4.jsonl`): for each expert *i*, the mean of `util[i]` over all
> (record, layer) pairs — **9,827 routing records × 8 layers = 78,616
> layer-expert samples per expert**. This is **not** the benchmark's
> single-forward-pass per-layer field (now stored as
> `expert_utilization_per_layer_mean_legacy`, which is a per-layer mean and not
> a per-expert balance proof). The benchmark's aux loss (0.0802) is retained.

**Fairness note (stated, not hidden):** the two models were trained with
different layer counts (12 vs 8) and different token budgets — full runs 1.57B
vs 1.13B; **checkpoint** budgets 1.45B (step 118,000) vs 1.057B (step 86,000),
a 37.2% gap, with the MoE run ended at 73.6% of plan (§6.3). They are
measured under **identical inference conditions** (same tokenizer, data,
seq length, decoding, dtype, interleaved timing), but they are **not a fully
equal comparison**.

**Findings:**
1. **MoE-4 reaches near-parity quality with fewer parameters.** Sampled PPL
   4.0513 vs 3.8423 (+5.44%) at 113.28M total (~75.5M active) vs 129.0M params
   — a reasonable parameter-efficiency trade-off, though not a quality win.
2. **Expert routing is healthy.** Per-expert utilization from the full training
   log is 25.21% / 25.25% / 24.80% / 24.73% (overall 25.00%, no collapse;
   9,827 records, 78,616 samples/expert), and the auxiliary load-balancing loss
   is low (0.0802).
3. **CPU latency is not a valid MoE speed signal.** MoE is slightly slower on
   CPU (9.724 s vs 9.339 s) because the per-expert Python dispatch loop is not
   optimized for CPU. The GPU measurement (§7.5a) is the speed signal used in
   this report.
4. **We do not treat the prior single-run (sequential-timing) throughput as
   definitive.** This interleaved re-benchmark supersedes it.

Figure: `reports/figures/dense_moe.png`.

### 7.5a Dense vs MoE (GPU, final) — results and why the current MoE implementation is slower

> ✅ **GPU benchmarked 2026-11-30** (BF16, 512-token prompt, max_new=16,
> 1 warmup + 3 timed repeats, CUDA sync, **sequential** load→benchmark→free
> with per-model peak-VRAM reset; `dense_129m_best.pt` vs `moe4_best.pt`;
> PPL: same function/data, 4 windows × 511 targets = 2,044 tokens per model,
> `exp(mean CE)`, auxiliary loss **not** included).
> `experiment_results/gpu/dense_moe/dense_moe_benchmark_20261130_081237.json`.

| Metric | Dense 129M | MoE-4 | Difference |
|---|---:|---:|---|
| Parameters (total) | 128,994,048 | 113,283,840 | MoE −12.2% |
| Parameters (active, per token) | 128,994,048 | 75,535,104 | MoE −41.4% |
| Layers | 12 | 8 | — |
| PPL (4 windows, 2,044 tokens) | 3.8409 | 4.0449 | MoE +5.3% (worse) |
| Latency (16 tok, prefill+decode) | 88.66 ms | 118.53 ms | MoE +33.7% |
| Throughput | 180.46 tok/s | 134.99 tok/s | Dense +33.7% |
| Peak VRAM (allocated) | 0.3463 GB | 0.3086 GB | MoE −10.9% |

**Fairness (stated, not hidden).** The *measurement* is fair: identical
inference conditions (same tokenizer, data, prompt, greedy decoding without
EOS, KV-cache ON, BF16, SDPA default, 1 warmup + 3 repeats, CUDA sync,
sequential isolated memory measurement) — verified line-by-line. The
*checkpoints* are not equal: 12 vs 8 layers; checkpoint budgets 1.45B vs
1.057B tokens (37.2% gap); the MoE run ended at 73.6% of its planned budget
with validation loss still decreasing (§6.3). This is therefore a fair
measurement of two **unequal** models — **not** a controlled architecture
comparison. The 5.3% PPL gap on 2,044 tokens is **not attributable to
architecture** (budget gap + small sample + MoE not at end of budget); we do
not conclude that MoE has lower architectural quality.

**Why the current MoE implementation is slower — source-confirmed vs
hypothesis.**

*Confirmed by static source audit (`src/model/moe.py`):* the MoE FFN is a
**Python loop over the 4 experts** — per expert: `nonzero()` (a GPU→CPU
synchronization point), dynamic gather of the assigned rows, a per-expert
SwiGLU on the subset, and an `index_add_()` scatter; Top-2 of 4 routing with
softmax gating; **no token dropping, no capacity factor, no grouped-GEMM or
fused MoE kernel in the code**. The dense FFN is one shared SwiGLU (large,
regular GEMMs with fixed shapes). At **decode** (1 token/step) each expert
receives ~0.5 tokens on average, so the per-expert "GEMMs" degenerate to
matvecs on 0–1 rows and the dispatch machinery (loop + synchronization +
gather/scatter) is not amortized; at **prefill** (512 tokens) the per-expert
subsets are ~256 tokens and the overhead is amortized — the measured latency
includes prefill, blending the two regimes. MoE does ~56% **less** FFN
compute per token (37.7M vs 84.9M params touched) and has 4 fewer layers, yet
is slower in wall time, so the implementation overhead dominates the decode
time in this run.

*Hypotheses — NOT profiler-confirmed (no GPU profiling was performed):* the
relative time shares of (a) synchronization in `nonzero()`, (b) kernel-launch
overhead of the many small operations, (c) poor GPU utilization of
small/irregular per-expert GEMMs, (d) backend optimization mismatch for the
MoE operation mix, and (e) gather/scatter memory movement. On ROCm, PyTorch
executes through the CUDA-compatible API over HIP; regular large fixed-shape
operations (dense GEMM) are typically well optimized in the backend libraries,
while dynamic-shape small/irregular operations have less optimization headroom
— a property of the current implementation's operation mix, **not** a general
attribution to AMD hardware or ROCm as a platform.

**Conclusion (stated verbatim):** with the current Python/PyTorch/ROCm
implementation, MoE-4 achieves lower throughput than Dense despite having fewer
total parameters and lower peak VRAM. This reflects the performance of the
current implementations and checkpoints, **not an inherent limitation of MoE
architectures**.

**Future directions (proposed, not implemented):** vectorized dispatch; grouped
GEMM over per-expert subsets; fused routing/dispatch/combine; reduced dynamic
indexing; optimized gather/scatter; ROCm-compatible dedicated MoE kernels;
separating prefill and decode in the benchmark.

Figure: `reports/figures/dense_moe_gpu.png`.

### 7.6 Long context (CPU benchmarked this goal)

> ✅ CPU benchmarked (FP32, batch 1, max_new=16, 1 warmup + 1 repeat).
> **Superseded for speed claims by the GPU official-profile benchmark in
> §7.6a** (completed 2026-11-30).

RoPE base-frequency scaling ×2 is implemented and the LC4096 fine-tune is
complete (full val PPL 3.288, test PPL 3.480). CPU long-context benchmark:

| L | PPL (4-window sampled) | Prefill (s) | Gen (s) | tok/s |
|---|---|---|---|---|
| 512 | 3.7498 | 3.94 | 9.43 | 1.70 |
| 1024 | 3.7262 | 28.69 | 21.63 | 0.74 |
| 2048 | 3.2354 | 16.26 | 11.50 | 1.39 |
| 4096 | 3.1505 | 12.83 | 17.02 | 0.94 |

> **PPL note:** these are **4-window sampled PPL** (4 validation windows of
> length L each), **not full validation PPL**. The prior base-2 values
> (2.4996 / 2.4887 / 2.2566 / 2.2154) were a `2**mean_loss` error; the
> corrected natural-log values are shown above. Legacy values are preserved in
> `experiment_results/cpu/long_context/*.legacy`.

**Observation:** the sampled PPL varies with context length (3.75 at 512 → 3.15
at 4096). **We do not claim a causal "longer context lowers PPL" effect**: the
four lengths use **different target-token sets** (non-overlapping windows), so
the PPL values are not directly comparable across L and the trend is not
evidence of a length→loss relationship. CPU latency has timing noise
(non-monotonic prefill — a CPU limitation). The 4096 prefill succeeds on CPU
(no OOM).
Figure: `reports/figures/long_context.png`.

### 7.6a Long context (GPU, official profile, final)

> ✅ **GPU benchmarked 2026-11-30** (BF16, `dense_129m_lc4096_final.pt`,
> max_new=16, 1 warmup + 3 timed repeats, CUDA sync; **fixed-target PPL,
> official profile — 32 target samples, same target positions across L, only
> the history length varies**; per-L peak-VRAM reset).
> `experiment_results/gpu/long_context/long_context_benchmark_20261130_081148.json`.

| L | PPL (32 samples) | Prefill (s) | Generation latency (s, prefill+decode) | tok/s | Peak VRAM alloc (GB) | Peak VRAM reserved (GB) |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 3.2149 | 0.0122 | 0.0882 | 181.50 | 0.346 | 0.386 |
| 1024 | 3.2134 | 0.0401 | 0.1209 | 132.36 | 0.417 | 0.627 |
| 2048 | 3.1993 | 0.1202 | 0.2130 | 75.13 | 0.805 | 1.231 |
| 4096 | 3.1645 | 0.4326 | 0.5681 | 28.16 | 2.277 | 3.647 |

> **Metric note:** "Generation latency" is the full
> `InferenceEngine.generate()` call — **prefill + decode** — not a pure decode
> latency.

**Findings:**
1. **PPL decreases mildly with context length** (3.2149 → 3.1645, −1.6%).
   Under the fixed-target method the target positions are identical across L
   (only the available history changes), so the trend is now *interpretable*
   as "the model uses the extra context" — but with 32 target samples the
   confidence is limited; we do not over-claim a strong length→loss effect.
2. **Prefill scales ≈35× for 8× context** (0.0122 → 0.4326 s), consistent
   with O(L²) attention compute; generation latency grows 6.4× (0.0882 →
   0.5681 s), dominated by the prefill term.
3. **Peak VRAM grows with context** (allocated 0.346 → 2.277 GB; reserved
   0.386 → 3.647 GB) — the KV cache plus the attention workspace; well within
   the 16 GB device. The 4096 context runs without OOM; the 2× RoPE
   base-frequency scaling + 15,000-step fine-tune (122.9M tokens at seq 4096)
   is validated by full validation PPL 3.288 and held-out TinyStories test PPL
   3.480.

Figure: `reports/figures/long_context_gpu.png`.

### 7.7 NIAH fine-tune v2 (verified)

| Track | Base | Fine-tuned (v2) |
|---|---|---|
| A (20 samples) | 0/20 (0%) | **18/20 (90%)** |
| B (400 held-out) | 0/400 (0%) | **378/400 (94.5%) sample-level** |
| B (code-level) | — | **17/20 codes (85%)** |

> **Scoring:** correctness is **substring presence** (`expected_code in
> generated_text`), not full-output exact match. The 20 test codes are each
> repeated across 20 length/depth conditions (20 codes × 20 = 400 samples), so
> the code-level accuracy (17/20 = 85%) is the less-redundant view; the
> sample-level 94.5% is inflated by code reuse.

Training: val EM 0% → 80% (step 500); train loss 10.3 → 0.0561. Disjoint code
pools (100/20/20), 4 context lengths × 5 depths. Error analysis in §8.

**Base comparison — legitimacy verified (retained as secondary reference).**
The Base row uses the **pretrained** `dense_129m_lc4096_final.pt` checkpoint
(verified from `results/needle_test_base_v2.json`). It was evaluated with the
**same** `eval_needle_test.py` evaluator (which hardcodes
`needle_test_v2.json`), the **same 400 held-out samples**, and the **same
decoding** (greedy, max_new=16, substring scoring). Base = 0/400 (0%) is thus
a valid control demonstrating the value of Needle-FT v2 (0% → 94.5%). The Base
evaluation was run on GPU in a prior session; it is reported here only as a
control, not as a v2 result.

---

## 8. Error Analysis (Needle-FT v2 only)

### 8.1 Track A (2 wrong cases, detailed)

| L | Depth | Expected | Generated | Error type |
|---|---|---|---|---|
| 512 | 0.5 | CODE-234018 | CODE-255018 | **Digit confusion** (234→255) |
| 2048 | 0.25 | CODE-814811 | CODE-814855 | **Digit confusion** (811→855) |

Both cases: `needle_present=True`, `budget_met=True`, `prompt_at_tail=True` —
not a construction artifact; a genuine digit-level retrieval/decoding error. The
model produces the correct prefix/format but confuses individual digits.

### 8.2 Track B (22 wrong cases — collected and analyzed)

> ✅ All 22 non-exact-match cases were re-collected with the v2 checkpoint
> (same 400 test samples, same prompt, greedy decoding, max_new=16, KV cache)
> and recorded with full per-case details
> (`results/needle_test_finetuned_v2_errors.json`). Accuracy reproduced exactly:
> **378/400 = 94.5%**.

**Error categories (evidence-based, from generated output):**

| Category | Count | Evidence |
|---|---:|---|
| `wrong_code` (near-miss, 1–2 of 6 digits wrong) | **22/22** | every case emits a valid `CODE-xxxxxx`, only digits differ |
| `no_code` | 0 | no case lacks a code pattern |
| `partial_code` / `format_error` / `extra_content` / `ambiguous` | 0 | — |

**The 22 sample errors map to only 3 distinct expected codes** (the test set
reuses 20 codes × 20 samples each):

| Expected | Generated | Digit diff | # samples |
|---|---|---|---:|
| CODE-434333 | CODE-455333 | pos 1,2 ("43"→"45") | **20** |
| CODE-469144 | CODE-463144 | pos 2 ("9"→"3") | 1 |
| CODE-955215 | CODE-955212 | pos 5 ("5"→"2") | 1 |

> **Scoring note:** a sample is scored correct by **substring presence**
> (`expected_code in generated_text`), **not** by full-output exact match. The
> 22 "wrong" cases are therefore cases where the expected code string was not
> present in the generated text.

**Findings (each tied to evidence, no unverified cause asserted):**

1. **All errors are digit-level near-misses.** The model always produces the
   correct format and prefix; only 1–2 of 6 digits are wrong. There are no
   no-code, format, or multi-code failures.
2. **One code dominates (20/22).** `CODE-434333` is generated as `CODE-455333`
   **identically across all 20 length/depth combinations** (L 512–4096, depth
   0.1–0.9). This is a **systematic code-dependent mismatch; the cause is
   undetermined** (no evidence supports a specific mechanism such as
   memorization, and we do not assert one).
3. **Not a collision with another known code.** The generated `CODE-455333` is
   absent from both the test pool (20 codes) and the training pool (100
   codes), and no 1-digit-neighbor of any error code exists in either pool.
   This rules out confusion with a memorized alternative code, but does not
   identify the cause of the mismatch.
4. **No clear "lost in the middle" trend in the current test matrix.** Accuracy
   is roughly flat across context length (94–95% at 512/1024/2048/4096) and
   needle depth (93.75–95% at 0.1/0.25/0.5/0.75/0.9). We report only that no
   clear length- or depth-dependent degradation is observed in this matrix; we
   do not generalize beyond it.
5. **Code-level view.** 17/20 codes = 85% code-level accuracy; the sample-level
   94.5% is inflated by code reuse (the 20 test codes are each repeated across
   20 length/depth conditions).

**Limitation:** the test set reuses a small 20-code pool (each code repeated
across 20 conditions), so a single mismatched code accounts for 20 of 22 sample
errors. The dominant error mode is the systematic code-dependent mismatch
(finding 2); the model has learned the format and digit structure but is not
fully robust to individual needle codes. The cause of the mismatch is undetermined.
Figures: `reports/figures/niah_v2_heatmap.png`,
`reports/figures/niah_v2_errors.png`.

---

## 9. Discussion

- **KV cache:** The GPU 2×2 benchmark (final) measures a 1.18× → 8.78×
  end-to-end and 1.19× → 18.10× per-decode-token speedup from L=128 to
  L=2048, growing monotonically with context length — the expected O(L)
  recompute (OFF) vs O(1) cached decode (ON). Manual attention is faster than
  SDPA at every L in this run (no claim about the SDPA sub-backend selected on
  ROCm — unverified). The earlier CPU single-measurement run (5.5×/20.3× at
  L=128) is retained as exploratory history.
- **MoE:** Top-2 routing with the auxiliary loss yields balanced expert
  utilization (per-expert 25.21/25.25/24.80/24.73% from the full training log,
  overall 25.00%, no collapse). The GPU dense-vs-MoE benchmark (final) shows
  Dense 33.7% faster in throughput, MoE 10.9% lower peak VRAM and 12.2% fewer
  total (41.4% fewer active) parameters. The comparison is a fair measurement
  of two unequal models (12 vs 8 layers; 1.45B vs 1.057B checkpoint budgets;
  MoE run ended at 73.6% of plan) — not a controlled architecture comparison.
  The MoE throughput gap is traced by source audit to the Python expert
  dispatch (loop + `nonzero()` synchronization + dynamic gather +
  `index_add_` scatter; no grouped GEMM / fused kernel in the code); the time
  split among synchronization, small-GEMM inefficiency, and kernel-launch
  overhead is a hypothesis pending profiling (§7.5a).
- **Long context:** RoPE base-frequency scaling ×2 extends context to 4096 with
  a measured full val PPL of 3.288 and test PPL of 3.480. The GPU
  fixed-target benchmark (official profile, 32 samples) shows PPL 3.2149 →
  3.1645 from L=512 to L=4096 (mild decrease, limited confidence at 32
  samples), prefill ≈35× for 8× context (O(L²)-consistent), and peak VRAM
  0.346 → 2.277 GB (allocated).
- **INT8:** 4.0× weight-tensor payload compression with negligible PPL
  degradation (≤0.023%, measured on 8192 test tokens). On gfx1200 the benefit is
  storage-only (no INT8 GEMM); we do not claim a compute speedup or a
  VRAM-resident INT8 runtime.
- **NIAH v2:** The fine-tune reaches 94.5% held-out (85% code-level). The
  residual errors are digit-level confusions, indicating the model learns the
  retrieval format but is imperfect at exact 6-digit recall.

---

## 10. Ethics and Limitations

- **Dataset:** TinyStories only (short synthetic stories); generalization to
  open-domain text is limited.
- **Model size:** 129M parameters — small by modern standards; capabilities are
  bounded accordingly.
- **Hardware:** Consumer GPUs (ROCm) without INT8 GEMM; some optimizations
  (INT8 compute, FP8) are unavailable.
- **Benchmarks:** GPU benchmarks (KV-cache 2×2, long-context official,
  dense-vs-MoE sequential) were completed 2026-11-30 and are the authoritative
  speed/VRAM results; earlier CPU runs are retained as exploratory history and
  labeled as such. The dense-vs-MoE comparison is a fair measurement of two
  unequal models (different depth and checkpoint token budgets; the MoE run
  ended at 73.6% of its planned budget with validation loss still decreasing) —
  not a controlled architecture comparison. The dense-vs-MoE PPL uses 4 windows
  (2,044 target tokens per model) — a small sample; the 5.3% gap is not
  attributable to architecture.
- **Quantization scope:** INT8 is weight-only and storage-only on gfx1200
  (no INT8 GEMM kernel in ROCm 10.2); FP8 is **not implemented** (no kernel on
  the target hardware) and is treated as optional future work — the original
  assignment text was not found in the repository, so the FP8 requirement
  cannot be conclusively verified.
- **Spec availability:** the original capstone specification was not found in
  the repository; the requirement-compliance checklist (§12) is against the
  known requirement list, not a reconciliation against the original spec text.
- **Reproducibility:** Seeds, configs, tokenizer, and data manifests are
  recorded; DDP resume is deterministic given the same data order (not
  bit-exact across runs).

---

## 11. Conclusion

We built a complete decoder-only LLM stack from scratch — tokenizer, GQA
architecture, RoPE, MoE, KV cache, and INT8 quantization — and empirically
measured each component. The dense 129M model reaches a TinyStories test PPL
of 3.480 after a 2× RoPE-scaled long-context fine-tune (val PPL 3.288); the
MoE variant shows balanced routing without collapse (per-expert
25.21/25.25/24.80/24.73% from the full training log, 9,827 records / 78,616
samples per expert); the GPU KV-cache 2×2 benchmark measures a 1.18× → 8.78×
end-to-end speedup growing with context length (1.19× → 18.10× per decode
token); the GPU long-context benchmark (official profile) shows PPL 3.2149 →
3.1645 from L=512 to L=4096 with prefill scaling ≈35× for 8× context and peak
VRAM 0.346 → 2.277 GB; INT8 provides a 4.0× weight-tensor payload compression
with negligible quality loss (≤0.023% on 8,192 test tokens); and a corrected
NIAH fine-tune (v2) lifts held-out retrieval to 94.5% sample-level (85%
code-level). The GPU dense-vs-MoE benchmark shows Dense 33.7% faster in
throughput and MoE 10.9% lower peak VRAM with 12.2% fewer total (41.4% fewer
active) parameters; we state precisely that this reflects the current
implementations and checkpoints — not an inherent limitation of MoE
architectures — and we keep the source-confirmed dispatch mechanism distinct
from the profiler-pending time split. We explicitly separate verified results
from exploratory (CPU) history and do not over-claim where evidence is
limited.

---

## 12. Requirement Compliance Checklist

Checklist against the **known requirement list** (15 items). The original
capstone specification was **not found in the repository**; this is therefore
not a reconciliation against the original spec text. Statuses: COMPLETE
(implementation + confirming evidence), PARTIAL, NOT DONE, UNVERIFIED.

| # | Requirement | Evidence / result | Status |
|---:|---|---|---|
| 1 | Decoder-only (Qwen3-style) from scratch, `torch.nn.Module` | `src/model/*`; no `transformers`/`AutoModelForCausalLM` import (source search); 174 test functions | **COMPLETE** |
| 2 | BPE tokenizer | `src/tokenizer/train_tokenizer.py`; byte-level BPE 32,768 trained from scratch; EN round-trip lossless & deterministic | **COMPLETE** |
| 3 | GQA | 12 query / 4 KV heads (n_rep = 3), head_dim 64; GQA expansion in attention | **COMPLETE** |
| 4 | RoPE, 2–4× context extension | 2× base-frequency scaling + 15,000-step fine-tune; val PPL 3.288, test PPL 3.480; position interpolation implemented (unused) | **COMPLETE** |
| 5 | Autoregressive inference | `src/generate.py` (greedy/temperature/top-k/top-p, EOS stop, validation) | **COMPLETE** |
| 6 | KV cache | `src/kv_cache.py` (dynamic; validation; overflow guard); GPU 2×2 benchmark at 4 lengths | **COMPLETE** |
| 7 | Dense FFN + MoE Top-2 | `src/model/ffn.py` (SwiGLU); `src/model/moe.py` (4 experts, Top-2, no token dropping/capacity) | **COMPLETE** |
| 8 | MoE auxiliary loss | Switch-style formula; `loss = (ce + aux)/accum` (`src/train.py:654,668`); aux in training log | **COMPLETE** |
| 9 | INT8 / FP8 quantization | INT8: weight-only per-channel, 8/8 unit tests, 4.0× payload, PPL ≤ 0.023% (8,192 tokens), storage-only (no INT8 GEMM on gfx1200). FP8: no kernel on target hardware; explicitly not implemented | **PARTIAL** |
| 10 | NIAH evaluation | `src/eval/niah.py`; base 0/20 (0%); v2: 18/20 (90%) Track A, 378/400 (94.5% sample-level), 17/20 (85% code-level); full error analysis | **COMPLETE** |
| 11 | KV cache profiling at L = 128/512/1024/2048 | GPU 2×2 matrix covers exactly these 4 lengths (TTFT, TPOT, total, throughput, peak VRAM allocated + reserved) | **COMPLETE** |
| 12 | Long-context evaluation | GPU fixed-target PPL + latency + VRAM at 512/1024/2048/4096 (official profile, 32 samples); NIAH across 4 lengths × 5 depths | **COMPLETE** |
| 13 | IEEE/ICLR-style report, 6–8 pages | `reports/main_report.md` (this draft) + `reports/main_report.pdf` (academic-style layout; the IEEE two-column template was not available in the environment — stated honestly) | **PARTIAL** |
| 14 | GitHub project, clearly deployable/runnable | Local project complete and runnable via README commands; **no `.git` repository and no GitHub URL found** in the working copy | **UNVERIFIED** |
| 15 | Demo | One-command inference demo documented in the README (`src/generate.py` CLI); no dedicated demo script/recorded output | **PARTIAL** |

**Cross-cutting documentation gaps fixed in this revision:** the GPU results of
2026-11-30 are now included (§7.3a, §7.5a, §7.6a); the attention description
was corrected to the current selectable SDPA (default) / manual (reference)
implementation (§5.2); the MoE checkpoint step is corrected to the last best
save (step 86,000; run ended 92,000 — §6.3); the checkpoint token budgets are
stated separately from the full-run totals (§6.3, §7.2).

---

## 13. Reproducibility

**Environment:** Docker `rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0`,
container `dutai-llm` (mount `/home/liltide/dutai-llm-project` → `/workspace`,
`/dev/kfd` + `/dev/dri`, `--ipc=host --network=host --shm-size=8g`); PyTorch
2.15.0+rocm10.2.0, ROCm 7.17.26434 (as recorded in the result JSONs), Python
3.12.3.

**Data pipeline (README):** TinyStories parquet → `data/raw/` →
`./scripts/check_data.sh` → `./scripts/build_corpus.sh` (99/1 split, sha1
dedup, manifest) → `python3 src/tokenizer/train_tokenizer.py --text
data/corpus/train.txt --out data/tokenizer/tokenizer.json` →
`python3 src/data/tokenize_corpus.py` → `data/tokenized/{train,val,test}.bin`.

**Checkpoints used by the 2026-11-30 GPU benchmarks:**
`checkpoints/dense_129m_lc4096_final.pt` (KV-cache 2×2, long-context);
`checkpoints/dense_129m_best.pt` + `checkpoints/moe4_best.pt` (dense-vs-MoE);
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

**Result files (timestamped; collision-checked; history preserved):**
`experiment_results/gpu/kv_cache/kv_cache_benchmark_20261130_080358.{json,csv,log}`,
`experiment_results/gpu/long_context/long_context_benchmark_20261130_081148.{json,csv,log}`,
`experiment_results/gpu/dense_moe/dense_moe_benchmark_20261130_081237.{json,csv,log}`;
INT8: `reports/final_pretraining_plan_2026/QUANTIZATION_RESULTS.md` +
`checkpoints/*_int8.pt`; NIAH v2:
`experiments/07_needle_ft/runs/RETRAIN_20261129_120632/results/`;
training logs: `logs/{dense_129m,moe4,dense_129m_lc4096}.jsonl`;
test PPL: `logs/ppl_dense_129m_lc4096_final.txt`.

**Figures:** `reports/figures/` — `kv_cache_gpu_2x2.png`,
`long_context_gpu.png`, `dense_moe_gpu.png` (generated from the result JSONs),
plus the pre-existing `kv_cache_on_off.png`, `int8_tradeoff.png`,
`dense_moe.png`, `long_context.png`, `niah_v2_heatmap.png`,
`niah_v2_errors.png`, `training_curves.png`.

---

## 14. References

[1] Vaswani, A., et al. "Attention Is All You Need." *NeurIPS*, 2017.
[2] Radford, A., et al. "Improving Language Understanding by Generative
Pre-Training." *OpenAI*, 2018.
[3] Brown, T., et al. "Language Models are Few-Shot Learners." *NeurIPS*, 2020.
[4] Su, J., et al. "RoFormer: Enhanced Transformer with Rotary Position
Embedding." *arXiv:2104.09864*, 2021.
[5] Chen, S., Wong, S., Chen, L., Tian, Y. "Extending Context Window of Large
Language Models via Positional Interpolation." *ICLR*, 2024.
arXiv:2306.15595.
[6] Ainslie, J., et al. "GQA: Training Generalized Multi-Query Transformer
Models from Pretrained Multi-Head Models." *EMNLP*, 2023.
[7] Shazeer, N., et al. "Outrageously Large Neural Networks: The Sparsely-Gated
Mixture-of-Experts Layer." *ICLR*, 2017.
[8] Fedus, W., Zoph, E., Shazeer, N. "Switch Transformers: Scaling to Trillion
Parameter Models with Simple and Efficient Sparsity." *arXiv:2101.03961*, 2021.
[9] Dao, T., Fu, D., Ermon, S., Rudra, A., Ré, C. "FlashAttention: Fast and
Memory-Efficient Exact Attention with IO-Awareness." *NeurIPS*, 2022.
[10] Jacob, B., et al. "Quantization and Training of Neural Networks for
Efficient Integer-Arithmetic-Only Inference." *CVPR*, 2018.
[11] Kamradt, G. "LLMTest_NeedleInAHaystack." 2023.
https://github.com/gkamradt/LLMTest_NeedleInAHaystack.
[12] Liu, X., Yan, H., Zhang, S., An, C., Qiu, X., Lin, D. "Scaling Laws of
RoPE-based Extrapolation." *ICLR*, 2024. arXiv:2310.05209.
