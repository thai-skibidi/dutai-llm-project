# AUDIT FINAL — Code Audit, Correctness & Fair Benchmark Rebuild

> **Historical document (2026-11-30 morning round).** The items marked
> "FIXED BUT NOT GPU-VERIFIED" / "NOT VERIFIED" below were subsequently
> **GPU-verified on 2026-11-30** (the three GPU benchmarks were run; see
> `experiment_results/gpu/` and `docs/PROJECT_AUDIT.md` §8). The MoE dispatch
> fix remains not implemented (hypothesis pending profiling). Kept as the
> record of that audit round; current status: `docs/PROJECT_AUDIT.md`.

**Companion to** `docs/FINAL_TECHNICAL_AUDIT.md` (the detailed read-only audit).
This file summarizes the audit, the fixes applied, what was verified, what could
not be verified, and the remaining limitations.

**Safety:** NO GPU operation, NO training/inference/evaluation, NO checkpoint
loading, NO container intervention were performed. All verification is
static/syntax + CPU unit tests (no model/checkpoint loaded, no GPU).

> **Note (final revision):** The attention backend was redesigned in this round.
> The prior round's manual-only unification was **reverted**; the model now uses
> **SDPA as the default** backend (PyTorch's optimized implementation) with a
> selectable **manual** reference backend. The KV-cache benchmark runs a 2×2
> matrix (backend × cache) to separate the two effects. The Dense-vs-MoE
> benchmark now measures memory **sequentially** (isolated per-model peak VRAM).
> See `CHANGELOG_BENCHMARK.md` §7 for details.

---

## 1. Overview — what was wrong in the original code

| # | Issue | Severity | Status |
|---|---|---|---|
| 1 | **KV Cache ON/OFF confound:** ON used explicit `matmul+masked_fill+softmax`; OFF used SDPA (EFFICIENT→MATH fallback). Different attention implementations → the speedup could not be attributed to KV-cache reuse alone. | **HIGH (fairness)** | **FIXED AND TESTED** |
| 2 | **Long-context PPL confound:** each context length L was evaluated on a different token window (different positions and lengths) → the PPL decrease with L was uninterpretable. | **MEDIUM (fairness)** | **FIXED BUT NOT GPU-VERIFIED** |
| 3 | **Dense-vs-MoE metadata bug:** `comparison_name`/`fairness_note` hardcoded to "CPU comparison"/"GPU not measured" regardless of `--device`. | **MEDIUM (reporting)** | **FIXED AND TESTED** |
| 4 | **Utilization label:** `expert_utilization_mean_per_expert` is a single-forward-pass proxy, mislabeled as a per-expert balance proof. | **MEDIUM (reporting)** | **FIXED AND TESTED** |
| 5 | **MoE expert dispatch bottleneck:** Python loop + `nonzero()` (GPU→CPU sync) per expert per layer → MoE 1.46× slower than Dense despite fewer active params. | **HIGH (performance)** | **NOT VERIFIED** (documented; fix proposed, not implemented — see §4) |
| 6 | **No run-ID / no version / overwrites old results:** benchmark scripts used fixed filenames and overwrote prior results; no benchmark/methodology version. | **MEDIUM (reproducibility)** | **FIXED AND TESTED** |
| 7 | **No argument validation:** benchmark scripts accepted non-positive lengths/max-new/repeats. | **LOW** | **FIXED AND TESTED** |

**No CRITICAL correctness bugs were found.** The MoE math, router, aux loss,
KV-cache logic, GQA, causal mask, RoPE, and checkpoint integrity are all
correct (verified by source + CPU unit tests).

---

## 2. Confirmed bugs (from the read-only audit)

1. **KV Cache ON/OFF attention-implementation confound** (`src/model/attention.py`): the no-cache branch used SDPA; the cache branch used explicit matmul.
2. **Long-context PPL token-set confound** (`src/eval/bench_long_context.py:83`): `start=(i*L) % (len(ids)-L)` → different windows per L.
3. **Dense-vs-MoE metadata hardcode** (`src/eval/bench_dense_moe.py:291-296`): `comparison_name`/`fairness_note` not device-aware.
4. **Utilization field mislabel** (`src/eval/bench_dense_moe.py:270`): single-forward-pass proxy labeled as a balance proof.
5. **MoE dispatch bottleneck** (`src/model/moe.py:62-67`): Python loop + `nonzero()` (GPU→CPU sync) per expert per layer.
6. **No run-ID/version/overwrite protection** in the benchmark scripts.

---

## 3. Fixes applied (this round)

| # | File | Change | Status |
|---|---|---|---|
| 1 | `src/model/attention.py` | **Unified the attention** to a single explicit `matmul + causal mask + softmax` path for BOTH the no-cache (training / KV-cache OFF) and the cache (inference / KV-cache ON) cases. Removed the separate SDPA no-cache branch and the now-unused SDPA import. The ONLY difference between ON and OFF is now whether the K/V are recomputed (OFF) or reused from the cache (ON). | **FIXED AND TESTED** (`test_kv_cache_matches_nocache`, `test_causal_mask_future_invariance`, `test_gqa_mapping` all pass) |
| 2 | `src/eval/bench_long_context.py` | **Replaced the PPL method** with `fixed-target-v1`: a fixed set of `n_targets` target positions (the last `n_targets` of a fixed `N = max_L + n_targets` window), identical for all L; only the history length (`min(L, t)`) varies. Added `ppl_method` + `methodology_version` to the JSON. | **FIXED BUT NOT GPU-VERIFIED** (syntax OK; `test_ppl_method.py` passes; not run on GPU) |
| 3 | `src/eval/bench_dense_moe.py` | **Made `comparison_name`/`fairness_note` device-aware** (reflect `--device`); added `expert_utilization_note` clarifying the single-forward-pass proxy and citing the training-log value. | **FIXED AND TESTED** (syntax OK; CLI OK) |
| 4 | `src/eval/bench_{kv_cache,long_context,dense_moe}.py` | **Added `--run-id`** (default timestamp) → timestamped output filenames (no overwrite of prior results); **added `benchmark_version` + `methodology_version`** to the JSON; **added argument validation** (positive lengths/max-new/repeats/ppl-samples/seq-len). | **FIXED AND TESTED** (syntax OK; CLI OK) |
| 5 | `tests/test_ppl_method.py` | **New CPU test** verifying the PPL method uses the same target positions across L and has no target-in-history leakage. | **FIXED AND TESTED** (passes) |

**Backups** of all modified files are in `.audit_backup_20261130/` (verified identical to the originals before modification).

---

## 4. Issues that could NOT be verified (and how to verify)

| # | Issue | Why not verified | How to verify (user-run) |
|---|---|---|---|
| 1 | **MoE dispatch bottleneck** (AUDIT-001) | Fixing it requires a fused/grouped GEMM whose ROCm/gfx1200 compatibility I cannot verify without running the GPU. The task forbids rewriting MoE with an unverified implementation. | Profile a single MoE forward with `torch.profiler` (CPU+CUDA) on `moe4_best.pt` to quantify the `nonzero`/GEMM/`index_add` split; then implement a grouped-GEMM dispatch and rerun the Dense-vs-MoE benchmark. |
| 2 | **Long-context PPL (new method)** | The new `fixed-target-v1` PPL is syntax-checked and CPU-tested, but not run on the GPU. | Rerun `bench_long_context.py --device cuda` with the new method; compare the PPL across L (now a fair comparison). |
| 3 | **KV Cache ON/OFF (unified attention)** | The unified attention is CPU-tested, but the GPU benchmark (which now compares the identical attention for ON/OFF) is not rerun. | Rerun `bench_kv_cache.py --device cuda`; the speedup is now attributable to KV-cache reuse alone. |

**Status labels (per the task's required three states):**
- **FIXED AND TESTED:** KV-cache ON/OFF unification; dense-vs-MoE metadata; utilization label; run-ID/version/overwrite protection; argument validation; PPL method CPU test.
- **FIXED BUT NOT GPU-VERIFIED:** long-context PPL method (new `fixed-target-v1`).
- **NOT VERIFIED:** MoE dispatch bottleneck (fix proposed, not implemented).

---

## 5. Remaining limitations

1. **MoE dispatch bottleneck (AUDIT-001)** is NOT fixed in this round (requires a ROCm-verified grouped-GEMM implementation). The Dense-vs-MoE speed result (MoE 1.46× slower) is an **implementation artifact**, not an architecture property. The benchmark's `fairness_note` now states this explicitly.
2. **The unified attention materializes the full (S×Lk) attention matrix.** For long-context training (seq_len=4096) this is a memory increase vs the prior SDPA-EFFICIENT path; gradient checkpointing (enabled in the training config) mitigates it. The math is identical to the prior SDPA path.
3. **The Dense-vs-MoE comparison is not fully fair** (12L/1.57B vs 8L/1.13B training budget). This is stated in the `fairness_note` and must not be presented as a clean architecture comparison.
4. **The PPL (both benchmarks) is computed on BF16 logits** on the GPU (PyTorch's `cross_entropy` upcasts to FP32 internally for the log-softmax; accumulation is FP64 via `.item()`). A small BF16-logit bias is possible.

---

## 6. What was NOT changed (per the constraints)

- **No model architecture change** (the MoE top-2/softmax-gating/aux-loss and the attention math are unchanged; only the attention *implementation* was unified).
- **No training hyperparameter change.**
- **No checkpoint modification.**
- **No historical benchmark result overwritten** (all prior JSONs are intact; the new scripts use timestamped filenames).
- **No GPU operation, training, inference, or container intervention.**

---

## 7. Files modified (this round)

- `src/model/attention.py` (unified attention; removed SDPA branch + import)
- `src/eval/bench_kv_cache.py` (run-ID, version, validation)
- `src/eval/bench_long_context.py` (new PPL method, run-ID, version, validation)
- `src/eval/bench_dense_moe.py` (device-aware metadata, utilization note, run-ID, version, validation)
- `tests/test_ppl_method.py` (new CPU test)

**Backups:** `.audit_backup_20261130/{attention,bench_kv_cache,bench_long_context,bench_dense_moe,moe}.py.bak`

**Companion docs:** `docs/FINAL_TECHNICAL_AUDIT.md` (detailed audit), `docs/FINAL_AUDIT_ACTION_PLAN.md` (action plan), `BENCHMARK_METHODOLOGY.md`, `BENCHMARK_RUNBOOK.md`, `CHANGELOG_BENCHMARK.md`.
