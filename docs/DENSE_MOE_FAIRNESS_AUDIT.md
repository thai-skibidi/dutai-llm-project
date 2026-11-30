# DENSE VS MOE BENCHMARK — FAIRNESS & RESULTS AUDIT

**Scope:** read-only technical audit of the Dense-129M vs MoE-4 benchmark
(`experiment_results/gpu/dense_moe/dense_moe_benchmark_20261130_081237.json`),
the model/training/benchmark code, and the training logs.
**Method:** static analysis of source, configs, JSON, and training logs; CPU-only
verification (config math, log aggregation). NO file modification, NO training,
NO inference/benchmark run, NO checkpoint loading, NO container intervention.
Findings cite file + line. Each finding is classified: **CONFIRMED** /
**POTENTIAL** / **ACCEPTABLE** / **UNKNOWN**.

---

## Part 1 — Executive summary

The **measurement** of the Dense vs MoE benchmark is **fair and sound**: both
models were benchmarked under identical inference conditions (same tokenizer,
data, prompt, seq len, greedy decoding, KV-cache ON, BF16, SDPA default
attention backend, 1 warmup + 3 timed repeats, CUDA sync around every timed
region, sequential load→benchmark→free with per-model peak-VRAM reset).
No bug in the benchmark code was found that would bias the timing or PPL
numbers.

The **comparison is NOT a fair architecture comparison**, for three confirmed
reasons: (1) different layer counts (12 vs 8) and FFN designs; (2) different
training budgets of the actual checkpoints — **Dense 1.45B tokens (step
118,000) vs MoE 1.057B tokens (step 86,000), a 37.2% gap** — note the
benchmark metadata's "1.57B vs 1.13B" are the full-run totals, NOT the
checkpoint budgets (CONFIRMED metadata inaccuracy); (3) the MoE run ended
early (92,000 of 125,000 steps, 73.6%) with val loss still decreasing at the
end, so the MoE checkpoint is not at the end of its budget (CONFIRMED; exact
stop reason UNKNOWN — no stdout log).

The **MoE inference slowdown (134.99 vs 180.46 tok/s, 25.2% slower) has a
code-confirmed mechanism**: the MoE expert dispatch is a Python loop over 4
experts with `nonzero()` (GPU→CPU sync), dynamic gather, and `index_add_`
scatter per expert per layer (`src/model/moe.py:62-67`). At decode (1 token/
step) each expert handles ~0.5 tokens, so each MoE decode step performs 32
syncs + 16 tiny GEMMs vs Dense's 12 large GEMMs — while MoE does ~56% LESS
FFN compute per token (37.7M vs 84.9M params touched). The mechanism is
CONFIRMED from code; the individual
contribution of sync vs GEMM vs scatter is NOT profiled (POTENTIAL split).

**Verdict in one line:** the benchmark measures what it claims to measure
(fair measurement), but the two models are unequal (budget, layers,
convergence state), so the results support "the current MoE implementation is
slower and the MoE checkpoint has higher PPL under these conditions" — NOT
"MoE architecture is slower/worse".

---

## Part 2 — Fairness audit matrix

| Category | Dense 129M | MoE-4 | Equal? | Impact | Evidence |
|---|---|---|---|---|---|
| Architecture | 12L, dense SwiGLU FFN (inter 3072) | 8L, ALL layers MoE (4 experts × 1024, top-2, no token dropping) | NO (by design) | defines the comparison | `config/dense_129m.yaml`; `config/moe4.yaml`; `src/config.py:36-37` (`is_moe` global → all 8 layers MoE); `src/model/block.py:25-28` |
| Shared components | d_model 768, 12Q/4KV GQA, head_dim 64, vocab 32768, tied embeddings, RMSNorm, RoPE (θ 10000, ext 1.0), SDPA attention | same | YES | none | `config/*.yaml` (identical model fields except n_layers/intermediate/n_experts); `src/model/model.py:24-31`; `src/model/attention.py:25` |
| Parameters (total) | 128,994,048 (100% active) | 113,283,840 (66.7% active = 75,535,104/token) | NO — MoE smaller in BOTH total and active | MoE has less capacity per token | JSON `n_params_m`; `src/config.py:39-57` `count_params()` (verified: exact match); `src/eval/bench_dense_moe.py:90` (counts all params; tied weights counted once) |
| Training tokens (CHECKPOINT) | 1.45B (step 118,000 × 12,288) | 1.057B (step 86,000 × 12,288) | NO — Dense +37.2% | PPL/quality gap partly budget-driven | `logs/dense_129m.jsonl` (best save @118,000, val_loss 1.2394); `logs/moe4.jsonl` (best save @86,000, val_loss 1.2874); `src/train.py:804-817,844-845` (best = val_loss improvement ≥ 0.01) |
| Training tokens (full run) | 1.573B (128,000 steps, ES) | 1.130B (92,000 steps, early end) | — | metadata used the wrong numbers (see Part 3, issue 1) | `logs/dense_129m.jsonl` last record; `logs/moe4.jsonl` last record |
| Training steps (checkpoint) | 118,000 | 86,000 | NO | see above | same as above |
| Optimizer conditions | lr 1e-4→1e-5 cosine, warmup 10,498 (5%), β 0.9/0.95, wd 0.1, clip 1.0, bf16, grad ckpt, seq 1024, 6/GPU × 2 GPUs | lr 1e-4→1e-5 cosine, warmup 6,250 (5%), β 0.9/0.95, wd 0.1, clip 1.0, bf16, grad ckpt, seq 1024, 6/GPU × 2 GPUs | YES (both 2-GPU DDP, 12,288 tok/step — verified from `tokens_seen`) | none | `config/*.yaml` train sections; `logs/*.jsonl` first record (`tokens_seen=122,880` @ step 10) |
| Dataset / tokenizer | `data/tokenized/train.bin`, `val.bin`; tokenizer.json (vocab 32768) | same | YES | none | `config/*.yaml` |
| Checkpoint selection | min val_loss, δ=0.01, same val set, same `compute_val_loss` method | same | YES (criterion equal) | none | `src/train.py:804-845` |
| Convergence state at checkpoint | best 10,000 steps before run end (ES @128,000); val still slightly improving (1.2329 @128k vs 1.2394 best) | best 6,000 steps before run end; run itself ended at 73.6% of budget with val still decreasing (1.2782 @92k) | NO — MoE more likely undertrained | MoE PPL may improve with more training | `logs/moe4.jsonl` val trajectory 80k→92k (monotonic decrease); `logs/dense_129m.jsonl` |
| PPL evaluation | 4 windows × 511 targets = 2,044 tokens, `val.txt`, BF16, `exp(mean CE)`, aux NOT included, same `ppl()` function for both | same | YES (method) — small sample (2,044 tokens) | variance; labeled "quick metric" in JSON | `src/eval/bench_dense_moe.py:101-119,238-241` (single `val_ids` for both; `logits, _ = model(x)` discards aux) |
| Inference | `InferenceEngine`, greedy (temp=None), no EOS (eos_id=None), KV cache ON, prompt 512 tok, max_new 16, BF16, SDPA, 1 warmup + 3 repeats, sync before/after, sequential | same | YES | none | `src/eval/bench_dense_moe.py:122-127,244-262`; `src/generate.py:61-104` (eos_id default None); `src/model/attention.py:25` (sdpa default) |
| KV Cache | per-layer cache, 4 KV heads × 64, sized 512+16 | same (8 vs 12 layers) | YES (same mechanism) | none | `src/generate.py:81-86` |
| VRAM measurement | sequential; `reset_peak_memory_stats()` before a dedicated measurement run; other model not resident | same | YES | none | `src/eval/bench_dense_moe.py:259-264` |
| MoE-specific overhead | n/a | Python expert loop + `nonzero()` sync + gather + `index_add_` scatter, 4 experts × 8 layers | NO (MoE-only code path) | CONFIRMED mechanism for the slowdown (contribution not profiled) | `src/model/moe.py:62-67` |

---

## Part 3 — Confirmed issues

### Issue 1 — Benchmark metadata states the wrong training budgets (MEDIUM)
- **Description:** `fairness_note` says "Dense (12L, 1.57B tok) vs MoE-4
  (8L, 1.13B tok)". 1.57B is the FULL dense run (128,000 steps,
  `logs/dense_129m.jsonl` last record `tokens_seen=1,572,864,000`); the
  benchmarked checkpoint `dense_129m_best.pt` is at step 118,000 = **1.45B**.
  1.13B is the full MoE run (92,000 steps); the benchmarked checkpoint
  `moe4_best.pt` is at step 86,000 (last best save, val_loss 1.2874) =
  **1.057B**. Best-checkpoint steps verified by replaying the selection rule
  (`src/train.py:804-817`: new best only if `val_loss < best - 0.01`) over the
  logged val records: dense last best @118,000 (1.2394; the 126,000 val
  1.22996 does NOT beat 1.2394−0.01=1.2294), MoE last best @86,000 (1.2874).
- **Impact:** overstates the budget gap (39% stated vs 37.2% actual) and
  misattributes run totals to checkpoints. Does not change any measured number.
- **Severity:** MEDIUM (metadata accuracy in a capstone report).
- **Fix needed:** yes — correct the two token figures (metadata-only edit).

### Issue 2 — MoE training ended early and was not converged at the end (MEDIUM)
- **Description:** the MoE run stopped at step 92,000 of 125,000 (73.6% of
  the planned budget, 1.13B of 1.536B tokens). val_loss was still monotonically
  decreasing at the end (1.2800 @91,000 → 1.2782 @92,000), and the best
  checkpoint (86,000) is 6,000 steps behind the end. So the benchmarked MoE
  checkpoint is not at the end of its budget, and the model was still
  improving.
- **Impact:** the MoE PPL (4.0449) is a lower-bound-quality estimate — more
  training could have reduced it. The Dense checkpoint (118,000) is 10,000
  steps before its own (early-stopped) end, but its val curve had flattened
  (1.2329 @128,000 vs 1.2394 best — within the 0.01 δ), so Dense is at a
  more settled point.
- **Severity:** MEDIUM.
- **Fix needed:** cannot be fixed retroactively; must be DISCLOSED in the
  report ("MoE run ended at 73.6% of budget; val still improving at the end;
  best checkpoint at step 86,000").

### Issue 3 — The "768M vs 1B" early-stopping warning is a config-time artifact (LOW)
- **Description:** the warning ("es_min_tokens=1,000,000,000 > max tokens
  (125,000 × 6 × 1024 = 768,000,000)") is computed at config load assuming
  world=1 (6 global batch) — `src/config.py:152-156`. The ACTUAL training was
  2-GPU DDP: `tokens_seen=122,880` at step 10 in BOTH logs = 12,288 tok/step
  (global batch 12). With world=2 the max budget is 1.536B > 1B, so early
  stopping COULD (and for Dense DID) trigger: Dense stopped at 128,000
  (patience 5 after the last best at 118,000 — exactly 5 non-improving vals:
  120k/122k/124k/126k/128k).
- **Impact:** the warning is misleading (it suggests ES was disabled; for the
  actual 2-GPU runs it was active). Reproduced by loading `config/moe4.yaml`
  on CPU.
- **Severity:** LOW. **Fix needed:** no (historical); note it in the report.

### Issue 4 — Active parameter count is never reported (LOW)
- **Description:** the docstring (`src/eval/bench_dense_moe.py:9`) promises
  "parameter count (total, and active for MoE)", but `load_model` sets
  `n_active = None` for MoE and never computes it (lines 92-96); the JSON has
  no active count. Verified value (config math, `src/config.py:39-57`):
  MoE active = 75,535,104 (66.7% of total); Dense active = total = 128,994,048.
- **Impact:** a reader cannot see from the JSON that MoE is smaller in BOTH
  total and active parameters (the two concepts the user asked to keep
  distinct).
- **Severity:** LOW. **Fix needed:** yes — add `n_active_params` to the JSON
  (metadata-only; `ModelConfig.count_params()` already computes it).

### Issue 5 — `gpu_count=3` is the number of visible devices, not participating GPUs (LOW)
- **Description:** `env_info` (`src/eval/bench_dense_moe.py:56-57`) records
  `gpu_count = torch.cuda.device_count()` = 3 (the workstation's 2 dGPUs + 1
  iGPU visible to ROCm) and `gpu_name = get_device_name(0)`. The benchmark ran
  on a single device (`torch.device("cuda")` = device 0, the RX 9060 XT).
- **Impact:** the JSON can be misread as "3 GPUs participated". It does not
  say that; the semantics should be explicit.
- **Severity:** LOW. **Fix needed:** yes — rename/annotate
  (`visible_device_count` + "benchmark used device 0 only").

### Issue 6 — "CUDA" wording in `comparison_name` (LOW)
- **Description:** `comparison_name: "CUDA comparison under identical
  inference conditions"`. On PyTorch-ROCm, `device=cuda` is the CUDA-compatible
  API namespace; the actual backend is HIP/ROCm (the JSON records
  `rocm_version: 7.17.26434`).
- **Impact:** wording only; must not be described as an NVIDIA CUDA benchmark.
- **Severity:** LOW. **Fix needed:** yes — "ROCm (CUDA-compatible API)
  comparison under identical inference conditions".

### Issue 7 — Parameter counts are exact and complete (NO ISSUE — verified)
- **Description:** JSON `n_params_m` 128.994048 / 113.28384 match an
  independent hand count AND `ModelConfig.count_params()`: Dense
  25,165,824 (tied emb) + 12×(1,572,864 attn + 7,077,888 FFN) + 25×768 norms
  = 128,994,048; MoE 25,165,824 + 8×(1,572,864 + 9,437,184) + 8×768×4 router
  + 17×768 norms = 113,283,840. Counts include embedding (tied, counted once —
  `model.parameters()` deduplicates), all attention, all expert weights,
  router, norms. No missing or double-counted component.
- **Answer to the total-vs-active question:** MoE-4 has fewer parameters in
  BOTH senses — total 113.28M < 128.99M AND active/token 75.54M < 128.99M.
  The two concepts are not conflated; MoE is simply smaller in both.

---

## Part 4 — Potential issues and unknowns

### 4.1 MoE dispatch overhead: CONFIRMED mechanism, UNPROFILED contribution
- **Confirmed from code** (`src/model/moe.py:62-67`): expert computation is a
  Python `for e in range(self.n_experts)` loop; per expert: `sel.nonzero()`
  (forces a GPU→CPU sync), dynamic gather `h[rows[0]]`, expert SwiGLU on the
  subset, `out.index_add_(0, ...)` scatter. No token dropping, no capacity
  factor (all tokens processed by their 2 experts). At decode (T=1 per layer)
  each expert sees ~0.5 tokens on average → 4 `nonzero()` syncs + up to 2 tiny
  GEMMs (1×768×1024) + 2 scatters per layer × 8 layers = **32 syncs + 16 tiny
  GEMMs per decode step**, vs Dense's 12 large GEMMs (1×768×3072) with no
  syncs.
- **FLOP argument (confirmed arithmetic):** MoE does ~56% LESS FFN compute per
  token (8×2×3×768×1024 = 37.7M vs 12×3×768×3072 = 84.9M params touched) and
  4 fewer attention layers, yet is 25.2% SLOWER in wall time. A model with
  fewer FLOPs being slower implies the dispatch overhead dominates — but the
  split between sync latency, tiny-GEMM inefficiency, and scatter cost is NOT
  profiled. **Do not claim any single cause as proven.**
- **Status:** POTENTIAL (split unknown); the loop/sync mechanism itself is
  CONFIRMED from source.

### 4.2 Why the MoE run stopped at 92,000 — UNKNOWN
- No stdout log was saved for the MoE run (`logs/moe4/` contains only
  TensorBoard events; the jsonl ends with the 92,000 val record). Simulating
  the code's ES rule (δ=0.01, patience=5, ≥1B tokens) over the logged vals
  gives a trigger at 91,000, but the log contains a 92,000 val — a one-val
  discrepancy (possible `es_patience` reset via resume, a different patience
  override, or a manual stop). **The exact stop reason is UNKNOWN.** What is
  CONFIRMED: the run ended at 73.6% of budget with val still improving.

### 4.3 PPL sample size (POTENTIAL — variance)
- 4 windows × 511 = 2,044 target tokens per model. The PPL gap (3.8409 vs
  4.0449, Δ=0.204) is plausible but the sample is small; a larger sample
  (e.g., 32 windows) would tighten the estimate. The JSON correctly labels it
  a quick metric. Also both PPLs are computed on BF16 logits (identical for
  both models — fair, but lower absolute precision than FP32).

### 4.4 `moe_stats()` runs `model.train()` (ACCEPTABLE — no effect)
- `src/eval/bench_dense_moe.py:132` switches to train mode "for stats", but
  the stats update is gated by `track_stats=True` in the forward, not by
  train mode; the model has no dropout, so the logits are identical. The
  utilization is collected on a FRESH model load (buffers start at zero), so
  the single-forward-pass proxy is not contaminated by the PPL forwards.
  ACCEPTABLE design choice; the JSON's "single-forward-pass proxy" label is
  accurate.

### 4.5 PPL computed on the cold model (ACCEPTABLE — symmetric)
- `bench_one` runs PPL immediately after load (before warmup), then warms up
  before the timed latency runs. Both models are treated identically, so no
  bias; noted for completeness.

### 4.6 Expert utilization — VERIFIED, no collapse
- The JSON's authoritative figures (25.21/25.25/24.80/24.73%) were
  reproduced exactly from `logs/moe4.jsonl`: 9,827 training records × 8 layers
  = 78,616 layer-samples, per-expert mean across all layers. Per-LAYER
  utilization is logged for all 8 layers in every record. Early training
  (step ~20) showed imbalance (min_util 0.42%, layer 3 expert 3), but the
  last 100 records have min_util ≥ 23.3% in ALL 8 layers (final record:
  24.1/24.6/24.7/24.7/24.6/24.3/24.0/23.3%) — no collapse in the final state,
  and no layer-level collapse masked by averaging (per-layer values are
  available and all balanced). The aux loss (0.08019 in the benchmark = sum of
  8 layers, each ≈ 0.0100, the theoretical uniform minimum 0.01×4×0.25;
  training log: 0.0800 at the end) confirms near-uniform routing. The router
  receives gradients from both the main loss (gating weights) and the aux loss
  (standard Switch-style; `src/model/moe.py:52-59`). **No issue.**

### 4.7 Dense "best" vs its final val (ACCEPTABLE)
- The dense min val_ppl (3.4211 @126,000) is slightly better than the
  checkpoint's val (3.4537 @118,000), but the 126,000 val_loss (1.22996) does
  not beat the best (1.2394) by the 0.01 δ — so the last best save is
  correctly at 118,000 per the selection rule. ACCEPTABLE.

---

## Part 5 — Interpretation of current results

| Result | What it supports | Confidence | Caveats |
|---|---|---|---|
| Dense PPL 3.8409 vs MoE 4.0449 (Δ 0.204) | "Under these conditions, the Dense checkpoint has lower PPL" | MEDIUM | (1) training budgets differ 37.2% (1.45B vs 1.057B) — part of the gap is budget, not architecture; (2) 2,044-token sample (variance); (3) MoE run ended early with val still improving — MoE PPL is a not-yet-final estimate. Does NOT support "MoE architecture is lower quality". |
| Dense 180.46 vs MoE 134.99 tok/s (MoE 25.2% slower) | "The current MoE implementation is slower under these conditions" | HIGH (measurement fair; mechanism code-confirmed; FLOP argument shows overhead dominates) | The sync/GEMM/scatter split is unprofiled — do not name a single cause. Does NOT support "MoE architecture is slower" (MoE does ~56% less FFN compute/token). |
| Dense 0.346 GB vs MoE 0.309 GB peak VRAM | "MoE's isolated footprint is smaller" | HIGH (sequential, per-model reset, same conditions) | expected from smaller weights (113.3M vs 129.0M params, 8 vs 12 layers); not a quality signal |
| Dense 128.99M vs MoE 113.28M params | "MoE is smaller in total AND active (75.54M/token, 66.7%)" | HIGH (exact, verified two ways) | the JSON does not report the active count (issue 4) — add it |
| Long-context Dense PPL 3.2149 (lc4096_final) vs 3.8409 (best) | NOT directly comparable | — | different checkpoint (lc4096_final = best + 15,000-step fine-tune, 122.9M tokens at seq 4096, RoPE ext 2.0, lr 5e-5 — verified in `logs/dense_129m_lc4096.jsonl`: steps 118,110→133,000, final val_ppl 3.2879), different PPL method (fixed-target 32 samples vs 4 windows), different data windows, different RoPE config. The 0.63 gap is dominated by checkpoint + method, not a measurement error. |

**Cross-checks that passed:** parameter counts (exact); expert utilization
(reproduced exactly from the log); best-checkpoint steps (replayed selection
rule); 2-GPU training (tokens_seen); Dense early-stopping at 128,000 (exact
patience-5 match); aux loss near theoretical minimum (balanced routing);
benchmark PPL vs training val PPL offset consistent for both models
(3.84 vs 3.45; 4.04 vs ~3.62 — same method gap, no anomaly).

---

## Part 6 — Recommended corrective action

**Fixes (metadata only — no re-run changes any measured number):**
1. Correct `fairness_note` token budgets: Dense **1.45B** (step 118,000) vs
   MoE **1.057B** (step 86,000), gap 37.2% (issue 1).
2. Add `n_active_params` (Dense 128,994,048; MoE 75,535,104) to the JSON via
   `ModelConfig.count_params()` (issue 4).
3. Annotate `gpu_count` as visible-device count and state "benchmark used
   device 0 only" (issue 5); rename `comparison_name` to "ROCm
   (CUDA-compatible API) comparison…" (issue 6).
4. Add to the fairness note: "MoE run ended at 73.6% of its planned budget
   (92,000/125,000 steps); val loss was still decreasing at the end; the
   benchmarked MoE checkpoint is the last best save (step 86,000)" (issue 2).

**Benchmarks to re-run:** NONE for validity — the measurement is fair as run.
The metadata fixes above do not change any number.

**Optional additional experiments (only if an architecture-level conclusion is
needed for the report):**
1. **Profile one MoE decode step** (`torch.profiler`, user-run, read-only) to
   split sync vs GEMM vs scatter time — converts the 4.1 hypothesis into
   evidence. Cheapest high-value experiment.
2. **Larger PPL sample** (e.g., 32 windows instead of 4) to tighten the PPL
   estimate — cheap re-run of the PPL part only.
3. **Like-for-like architecture comparison** (same layer count and token
   budget) — requires NEW training; NOT recommended at this stage (out of
   scope for the capstone timeline).

**Keep as-is:** the sequential measurement design, the 2×2 KV-cache matrix,
the long-context fixed-target PPL, the MoE architecture (top-2, softmax
gating, aux loss — mathematically correct, no collapse, working router), all
checkpoints, and the historical results.

---

## Part 7 — Final verdict

1. **Can the current Dense vs MoE results go into the report?**
   **YES — with the four metadata/disclosure fixes from Part 6.** The numbers
   are valid measurements under identical conditions; the caveats (budget gap,
   early-ended MoE run, unprofiled dispatch split) must be stated alongside
   them.

2. **Is it a fair comparison?**
   **Fair measurement, unequal models.** The benchmark measures both models
   under identical inference conditions (verified line-by-line in Part 2). The
   models themselves differ in layer count (12 vs 8), training budget of the
   checkpoints (1.45B vs 1.057B, +37.2%), and convergence state (MoE run ended
   at 73.6% of budget, val still improving). It is therefore a fair
   measurement of two UNEQUAL models — not a fair architecture comparison.

3. **Is there enough evidence to conclude Dense is better than MoE?**
   **No — not at the architecture level.** What IS supported: (a) the current
   MoE implementation is 25.2% slower in inference (mechanism code-confirmed,
   contribution unprofiled); (b) the MoE checkpoint has higher PPL under these
   conditions, but 37% of the training-budget difference and the early-ended
   MoE run confound any architecture attribution. "Dense is faster and has
   lower PPL under these conditions" — yes. "MoE architecture is slower/worse"
   — not supported.

4. **Minimum work for more reliable results:**
   (a) the four metadata/disclosure fixes (Part 6, no re-run); (b) optionally
   the PPL sample-size increase (32 windows); (c) optionally one
   `torch.profiler` run on a MoE decode step to quantify the dispatch
   overhead. No retraining is required or recommended.
