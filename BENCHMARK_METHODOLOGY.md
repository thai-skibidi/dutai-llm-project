# BENCHMARK METHODOLOGY

Defines what each benchmark measures, the metric formulas, the controlled and
uncontrolled factors, and the correct (and forbidden) interpretations.

**Methodology versions:**
- KV Cache: `2x2-matrix-v1` (attention backend × KV cache; each ON/OFF pair uses
  the SAME backend — `manual` and `sdpa` — so the two effects are separated;
  per-configuration peak VRAM reset).
- Long Context: `fixed-target-v1` (same target positions across L; only history
  length varies; `--profile quick` = 4 targets, `official` = 32 targets;
  per-L peak VRAM reset).
- Dense vs MoE: `sequential-memory-v1` (each model loaded, benchmarked, and
  freed in turn; isolated per-model peak VRAM; same tokenizer, data, seq len,
  decoding, dtype).

---

## 1. KV Cache ON/OFF × Attention Backend benchmark (2×2 matrix)

**Purpose:** measure the benefit of KV caching (prefill once, then decode with
the cache) vs recomputing attention over the full prefix at every step,
**separately from** the attention-backend effect.

**Design (2×2 matrix):**

| Case | Attention backend | KV Cache |
|---|---|---|
| A | Manual | OFF |
| B | Manual | ON |
| C | SDPA | OFF |
| D | SDPA | ON |

- **A vs B:** KV-cache effect with Manual attention.
- **C vs D:** KV-cache effect with SDPA.
- **A vs C:** backend effect without cache.
- **B vs D:** backend effect with cache.

**Metric definitions (measured regions):**
- **TTFT** = time from the start of prompt processing to the first generated
  token (INCLUDES the prefill forward pass). Region: `sync; t0; prefill(); sync`.
- **TPOT** = mean time to generate one subsequent token (decode only, after the
  first token). Region: `sync; t0; decode_step(); sync`, averaged over
  `max_new - 1` steps.
- **total** = TTFT + Σ(decode step times).
- **tokens/s** = `max_new / total`.
- **Peak allocated VRAM** = `torch.cuda.max_memory_allocated()` (bytes → GB),
  reset before EACH configuration (no cross-contamination between cases).
- **Peak reserved VRAM** = `torch.cuda.max_memory_reserved()` (bytes → GB),
  reported separately from allocated.

**Controlled (identical across all 4 cases):** model weights, dtype (BF16 on
GPU), prompt tokens, tokenizer, batch size (1), `max_new` (16), decoding
(greedy), CUDA sync before/after each timed region, warmup (1, untimed) +
repeats (3, timed). Within each ON/OFF pair the attention backend is identical,
so the only difference is KV-cache reuse.

**The ONLY difference within a pair:** ON reuses the KV cache (only the new
token's K/V is computed per step); OFF recomputes attention over the full
prefix each step.

**Correct interpretation:** the speedup (B vs A, D vs C) is attributable to
KV-cache reuse with that backend; the backend effect is read from A vs C and
B vs D. The speedup grows with context length (1.42× at L=128 → 13.38× at
L=2048 in the prior run), consistent with OFF's O(S²) attention recompute vs
ON's O(S) cached decode.

**Forbidden interpretation:** do NOT attribute the ON-vs-OFF speedup to a
difference in attention implementation (within a pair the backend is identical).
Do NOT claim a specific SDPA sub-backend (flash / mem-efficient / math) unless
it was verified on the device — SDPA selects it internally on ROCm.

---

## 2. Long Context benchmark

**Purpose:** measure PPL (quality) and prefill/generation latency (speed) at
increasing context lengths, using the LC4096 checkpoint (RoPE base-frequency
scaling ×2, max_context 4096).

**PPL method (`fixed-target-v1`):**
- A fixed reference window of `N = max_L + n_targets` tokens (the first N tokens
  of the val corpus).
- The target positions are the last `n_targets` positions of the window —
  **identical for all L**.
- For each target position `t`, provide the `min(L, t)` tokens immediately before
  `t` as history, and compute the loss on the single target token `t`.
- PPL = `exp(mean per-target loss)` over the `n_targets` targets (natural-log CE).
- **No leakage:** the target token `t` is not in the history `[t-hist_len, t)`.

**Metric definitions:**
- **Prefill latency** = time of a single forward over the full prompt (no cache).
  Region: `sync; t0; model(prompt); sync`.
- **Generation latency** = time of a FULL `InferenceEngine.generate()` call
  (KV-cache ON) of `max_new` tokens — INCLUDES the prefill forward pass and
  all decode steps (the whole `generate()` region is timed; prefill is NOT
  excluded). Region: `sync; t0; generate(); sync`.
- **tokens/s** = `max_new / generation_latency`.
- **Peak allocated/reserved VRAM** as in the KV Cache benchmark.

**Controlled (identical across L):** the target positions, the number of targets,
the aggregation (mean per-target loss), the checkpoint, dtype, decoding.

**Varies across L:** only the history length (`min(L, t)` tokens before each target).

**Correct interpretation:** the PPL across L is now a fair comparison (same target
tokens, same task; only the available history length changes). A decrease in PPL
with L can now be attributed to the model using longer context (subject to the
BF16-logit caveat).

**Forbidden interpretation:** do NOT compare the prior (different-window) PPL
values against the new (fixed-target) PPL values — they are not equivalent. The
prior values are the old method and are kept as history.

---

## 3. Dense vs MoE benchmark (sequential memory measurement)

**Purpose:** compare the Dense 129M and MoE-4 models under identical inference
conditions, with sequential (isolated) memory measurement.

**Design (sequential):** Dense is loaded, warmed up, benchmarked (PPL + latency
+ isolated peak VRAM), and freed; then MoE is loaded, warmed up, benchmarked,
and freed. The other model is NOT resident during a model's measurement, so the
peak VRAM is the isolated per-model footprint.

**Metric definitions:**
- **PPL** = `exp(mean natural-log CE)` over `ppl_samples` non-overlapping windows
  of `seq_len` tokens from the val corpus (same data for both models). With
  `ppl_samples=4` this is a REFERENCE metric only, not a quality conclusion.
- **Inference latency** = time of a KV-cache-ON generation of `max_new` tokens
  (greedy). Region: `sync; t0; generate(); sync`.
- **tokens/s** = `max_new / latency`.
- **Peak allocated VRAM** = `torch.cuda.max_memory_allocated()` (reset before
  each model's measurement; the other model is not resident).

**Controlled (identical for Dense and MoE):** tokenizer, evaluation data, seq
len (512), batch size (1), dtype (BF16 on GPU), decoding (greedy), `max_new`
(16), warmup (1, untimed) + repeats (3, timed), CUDA sync, model load outside
the timed region.

**NOT controlled (fairness caveats — stated in `fairness_note`):**
- Layer count: Dense 12L vs MoE 8L.
- Training budget: Dense 1.57B vs MoE 1.13B tokens.
- Checkpoint quality / convergence (different training runs).

**Correct interpretation:** under identical inference conditions, the Dense 129M
is faster and has a lower PPL than the MoE-4. The MoE inference slowness in the
current implementation has plausible contributors (Python-level expert dispatch,
dynamic indexing, possible synchronization), but their individual impact has NOT
been profiled — do not claim any single cause as proven.

**Forbidden interpretation:** do NOT present this as a clean architecture
comparison (the layer count and training budget differ). Do NOT attribute the
MoE slowness to the MoE architecture or to a specific dispatch mechanism without
profiler evidence.
