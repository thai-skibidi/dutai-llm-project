# CHANGELOG — Benchmark Rebuild

Records every file changed, the specific change, the reason, the impact, and how
to roll back. **No historical benchmark result was overwritten.**

**Backup location:** `.audit_backup_20261130/` (verified identical to the
originals before modification).

---

## 1. `src/model/attention.py`

**Change:** Unified the attention to a single explicit `matmul + causal mask +
softmax` path for BOTH the no-cache (training / KV-cache OFF) and the cache
(inference / KV-cache ON) cases. Removed the separate SDPA no-cache branch
(`sdpa_kernel(EFFICIENT_ATTENTION)` with `MATH` fallback) and the now-unused
`torch.nn.attention` import.

**Reason:** The prior code used **different attention implementations** for the
two KV-cache modes (ON = explicit matmul; OFF = SDPA). This confound meant the
ON/OFF speedup could not be attributed to KV-cache reuse alone. Unifying to one
implementation makes the ONLY difference the KV-cache reuse.

**Impact:** 
- **Correctness:** the math is identical (scaled dot-product attention with
  causal mask). GQA (12 Q / 4 KV heads) is handled via `repeat_interleave` for
  both cases. The causal mask is `j <= start_pos + i` (standard when
  `start_pos=0`, offset when `start_pos>0`).
- **Memory:** the unified path materializes the full (S×Lk) attention matrix.
  For long-context training (seq_len=4096) this is a memory increase vs the
  prior SDPA-EFFICIENT path; gradient checkpointing (enabled in the training
  config) mitigates it.
- **Verified:** `test_kv_cache_matches_nocache`, `test_causal_mask_future_invariance`,
  `test_gqa_mapping`, `test_gradient_flow` all pass (CPU).

**Rollback:** `cp .audit_backup_20261130/attention.py.bak src/model/attention.py`

---

## 2. `src/eval/bench_long_context.py`

**Change:** 
- Replaced the PPL method with `fixed-target-v1`: a fixed set of `n_targets`
  target positions (the last `n_targets` of a fixed `N = max_L + n_targets`
  window), identical for all L; only the history length (`min(L, t)`) varies.
- Added `--run-id` (default timestamp) → timestamped output filenames.
- Added `benchmark_version` + `methodology_version` + `ppl_method` to the JSON.
- Added argument validation (positive lengths/max-new/repeats/ppl-samples).

**Reason:** The prior PPL used a different token window per L
(`start=(i*L) % (len(ids)-L)`), so the PPL decrease with L was uninterpretable.
The new method uses the same target positions across L, making the PPL across L
a fair comparison.

**Impact:**
- **Correctness:** the PPL is now computed on the same target tokens across L
  (only the history length varies). No target-in-history leakage.
- **Reproducibility:** timestamped output (no overwrite); version + method
  recorded in the JSON.
- **Verified:** syntax OK; CLI OK; `test_ppl_method.py` passes (CPU). **Not
  GPU-verified** (the new PPL method has not been run on the GPU).

**Rollback:** `cp .audit_backup_20261130/bench_long_context.py.bak src/eval/bench_long_context.py`

---

## 3. `src/eval/bench_dense_moe.py`

**Change:**
- Made `comparison_name` and `fairness_note` **device-aware** (reflect
  `--device`; no longer hardcoded to "CPU comparison"/"GPU not measured").
- Added `expert_utilization_note` clarifying that
  `expert_utilization_mean_per_expert` is a single-forward-pass proxy and citing
  the training-log value (25.21/25.25/24.80/24.73%) as authoritative.
- Added `--run-id` (default timestamp) → timestamped output filenames.
- Added `benchmark_version` + `methodology_version` to the JSON.
- Added argument validation (positive max-new/repeats/ppl-samples/seq-len).

**Reason:** The prior metadata was hardcoded to "CPU comparison" and "GPU not
measured" regardless of `--device`, mislabeling the GPU run. The utilization
field was a single-forward-pass proxy mislabeled as a balance proof.

**Impact:**
- **Reporting:** the metadata now reflects the actual device; the utilization
  field is clearly labeled as a proxy.
- **Reproducibility:** timestamped output (no overwrite); version recorded.
- **Verified:** syntax OK; CLI OK. (The historical JSON is NOT modified.)

**Rollback:** `cp .audit_backup_20261130/bench_dense_moe.py.bak src/eval/bench_dense_moe.py`

---

## 4. `src/eval/bench_kv_cache.py`

**Change:**
- Added `--run-id` (default timestamp) → timestamped output filenames.
- Added `benchmark_version` + `methodology_version` to the JSON.
- Added argument validation (positive lengths/max-new/repeats).

**Reason:** The prior script used a fixed filename (overwriting prior results)
and had no version or validation.

**Impact:**
- **Reproducibility:** timestamped output (no overwrite); version + methodology
  recorded in the JSON.
- **Verified:** syntax OK; CLI OK. (The attention unification in
  `src/model/attention.py` is what makes the ON/OFF comparison fair; this script
  itself is unchanged in logic.)

**Rollback:** `cp .audit_backup_20261130/bench_kv_cache.py.bak src/eval/bench_kv_cache.py`

---

## 5. `tests/test_ppl_method.py` (new)

**Change:** New CPU test verifying the PPL method uses the same target positions
across L and has no target-in-history leakage.

**Reason:** To verify the `fixed-target-v1` PPL method's fairness property.

**Impact:** **Verified:** passes (CPU). No model/checkpoint loaded; no GPU.

**Rollback:** `rm tests/test_ppl_method.py`

---

## 6. NOT changed (per the constraints)

- `src/model/moe.py` — the MoE dispatch bottleneck (AUDIT-001) is **not** fixed
  (requires a ROCm-verified grouped-GEMM implementation; the task forbids
  rewriting MoE with an unverified implementation). A backup is kept
  (`.audit_backup_20261130/moe.py.bak`) but the file is **unchanged**.
- All historical benchmark JSONs (intact; the new scripts use timestamped
  filenames).
- All checkpoints, configs, and training hyperparameters (unchanged).

---

## 7. Final revision (this round) — attention backend, validation, fairness

### `src/model/attention.py`
**Change:** Reverted the prior round's manual-only unification. Now a selectable
backend: `sdpa` (default) and `manual` (reference). SDPA uses an explicit causal
`attn_mask` (works for both the standard and offset causal masks); Manual is the
explicit matmul + causal mask + softmax. The default (training) backend is SDPA.
**Reason:** The task requires SDPA as the default (PyTorch's optimized
implementation) with a manual reference for controlled benchmarking. The 2×2
matrix (backend × cache) separates the two effects.
**Rollback:** `cp .audit_backup_20261130/attention.py.bak src/model/attention.py`

### `src/model/model.py`
**Change:** (1) `compute_val_loss` now saves the initial train/eval state and
restores it with `try/finally` (even on exception). (2) Added
`set_attention_backend(backend)` and `attention_backend()` to switch the attention
backend on all blocks.
**Reason:** The prior `compute_val_loss` always returned to train mode (even if
the model was in eval mode). The backend switch is needed for the 2×2 benchmark.
**Rollback:** `cp .audit_backup_20261130/model.py.bak src/model/model.py` (if backed up)

### `src/model/rope.py`
**Change:** RoPE now computes `inv_freq`, `freqs`, `cos`, `sin` in FP32 (even
when the model has been converted to BF16 via `.to(dtype=torch.bfloat16)`, which
would otherwise cast the `inv_freq` buffer to BF16). The result is cast back to
the input dtype.
**Reason:** Prevents `.to(BF16)` from reducing RoPE precision.
**Rollback:** `cp .audit_backup_20261130/rope.py.bak src/model/rope.py` (if backed up)

### `src/kv_cache.py`
**Change:** Added `_validate()` to `update()` — checks K/V shape compatibility,
batch size, KV heads, head dim, device, and dtype, with clear error messages.
Overflow error now points to the exact issue (pos + S vs max_len).
**Reason:** Clear validation errors instead of silent misbehavior.
**Rollback:** `cp .audit_backup_20261130/kv_cache.py.bak src/kv_cache.py`

### `src/generate.py`
**Change:** (1) `max_new_tokens=0` returns the prompt immediately (no forward, no
sampling); `max_new_tokens<0` raises a clear error. (2) Input validation (prompt
not empty, 2-D; temperature/top_k/top_p valid). (3) Cache dtype defaults to the
model's dtype (no silent FP32 cache when the model is BF16).
**Reason:** Prevents silent misbehavior and extra forwards.
**Rollback:** `cp .audit_backup_20261130/generate.py.bak src/generate.py` (if backed up)

### `src/eval/bench_kv_cache.py`
**Change:** 2×2 matrix (backend × cache) via `--backends manual sdpa`; per-config
peak VRAM reset; `attention_backend` recorded in the metadata; output-safety
(never overwrite; auto-suffix on collision).
**Reason:** Separates the KV-cache effect from the attention-backend effect.
**Rollback:** `cp .audit_backup_20261130/bench_kv_cache.py.bak src/eval/bench_kv_cache.py`

### `src/eval/bench_long_context.py`
**Change:** (1) `--profile quick|official` (4 vs 32 target samples; the official
profile is ~8x the time for a more confident PPL). (2) Per-L peak VRAM reset
(each context length has its own peak measurement). (3) Output-safety.
**Reason:** More confident PPL (official profile); per-L peak VRAM (no
cross-contamination).
**Rollback:** `cp .audit_backup_20261130/bench_long_context.py.bak src/eval/bench_long_context.py`

### `src/eval/bench_dense_moe.py`
**Change:** Sequential memory measurement (each model loaded, benchmarked, freed
in turn; isolated per-model peak VRAM). `fairness_note` now uses softer MoE
language (plausible dispatch contributors, not yet profiled). Output-safety.
**Reason:** The prior measurement had both models resident (peak VRAM included
the other model's weights). The softer language avoids over-claiming the MoE
bottleneck without profiling.
**Rollback:** `cp .audit_backup_20261130/bench_dense_moe.py.bak src/eval/bench_dense_moe.py`

### `tests/test_final_revision.py` (new)
**Change:** New CPU tests for the attention backend (SDPA default, invalid
rejected, SDPA vs Manual equivalence with/without cache), KV cache validation,
generation (max_new=0, <0, empty prompt, sampling validation, cache dtype), RoPE
FP32 precision (FP32 + BF16 + large positions), and validation-loss state
restoration (normal + on exception).
**Status:** ALL PASS (CPU).

### `tests/test_ppl_method.py` (updated)
**Change:** Now calls the PRODUCTION `ppl_at_length()` directly with a recording
mock model, verifying the fixed-target logic (same targets across L, varying
history length, no future tokens, PPL on the correct target set).
**Status:** PASS (CPU).

---

## 8. Final handoff round — initialization/scope fixes, start_pos validation, docs

### `src/eval/bench_kv_cache.py`, `src/eval/bench_long_context.py`, `src/eval/bench_dense_moe.py`
**Change:** Fixed an initialization-order bug: the run-ID collision check used
`out_dir` BEFORE it was defined (would raise `NameError` on every run). The
output directory is now resolved and created BEFORE the collision check, in all
three scripts. The collision check covers JSON/CSV/LOG (they share the run ID).
**Reason:** The benchmark scripts must not crash at startup before model load;
`out_dir` must be declared before use (task 2.8 / 6.4).
**Rollback:** `cp .audit_backup_20261130/<script>.py.bak src/eval/<script>.py`

### `src/kv_cache.py`
**Change:** `update()` accepts an optional `start_pos`; when provided it must
equal `cache.pos`, checked BEFORE any modification (a mismatch raises
`ValueError` and leaves the cache untouched). Default `None` preserves the
legacy append semantics for all existing callers.
**Reason:** Task 2.2 requires validating `start_pos == cache.pos` before
update with a clear error before the cache is modified.
**Rollback:** no backup for this file (change is additive; remove the parameter
and the check to revert).

### `src/model/attention.py`
**Change:** The cache update now passes `start_pos=start_pos`, so a caller that
requests a position inconsistent with the cache is rejected before the cache is
modified.
**Reason:** Enforces the position check on the real call path.
**Rollback:** `cp .audit_backup_20261130/attention.py.bak src/model/attention.py`

### `tests/test_final_revision.py` (updated)
**Change:** Two new tests: `test_kv_cache_position_mismatch` (mismatched
`start_pos` raises before modification; matching `start_pos` accepted; omitted
`start_pos` keeps legacy semantics) and `test_attention_cache_position_mismatch`
(attention rejects a `start_pos` that disagrees with the cache position; cache
left unmodified). 16 tests total.
**Status:** ALL PASS (CPU).

### `BENCHMARK_METHODOLOGY.md`
**Change:** Updated to the v3 methodology: KV-cache 2×2 matrix (backend ×
cache) with the four comparisons, per-configuration peak VRAM reset,
sequential (isolated-memory) Dense-vs-MoE measurement, softer MoE language
(plausible dispatch contributors, not yet profiled), `ppl_samples=4` labelled
as a reference-only metric.
**Reason:** The prior text described the superseded `unified-attention-v1` and
`interleaved-timing-v1` methodology and over-claimed the MoE bottleneck.

### `docs/FINAL_TECHNICAL_AUDIT.md`
**Change:** Added a supersession note (the v3 methodology replaces the audited
one; the tables are historical; the MoE slowness attribution is a hypothesis,
not profiler-confirmed) and softened the §7 dispatch-cause statement.
**Reason:** Remove outdated methodology descriptions and over-claims.

### `docs/FINAL_AUDIT_ACTION_PLAN.md`
**Change:** Added a status note marking which items were applied in the final
revision, which were intentionally deferred (dispatch optimization, profiling),
and that the "KV cache — no rerun needed" item is superseded by the 2×2 rerun.
**Reason:** The plan must not be misread as pending work.

### `src/eval/bench_kv_cache.py` (comment)
**Change:** Fixed a stale comment referencing a non-existent `--dtype` flag
(BF16 on CUDA is applied automatically via `model.bfloat16()`).
**Reason:** Avoid confusion about the runbook commands.

---

## 9. Targeted final fix round (user review of final_benchmark_ready.zip)

### `src/eval/bench_dense_moe.py`
**Change:** Removed the invalid `del dense, moe` at the end of `main()`:
`dense` never existed in that scope (it was a local of `bench_one()`), and the
stats-only `moe` reload was already freed at line ~297. The `NameError`
fired AFTER the JSON/CSV/LOG were saved but before exit, so a successful run
ended non-zero and wrote an error log. The cleanup now only clears the CUDA
cache; a successful run exits 0.
**Reason:** User review finding 1 — the benchmark must write its results and
exit 0 when there is no error.

### `src/model/rope.py`
**Change:** Added a `_apply()` override that saves the ORIGINAL FP32
`inv_freq` values before `fn` (device move or dtype cast) is applied and
restores them afterwards (on the buffer's new device). A plain
`.to(float32)` after the cast is NOT sufficient: the buffer had already been
quantized to BF16 by the cast, so only the dtype would be restored, not the
values. Now `module.to(dtype=torch.bfloat16)` / `module.bfloat16()` keep
`inv_freq` in FP32 with its original values, and device moves
(`.to("cuda")` / `.to("cpu")`) still work with values preserved.
**Reason:** User review finding 2 — `self.inv_freq.to(torch.float32)` in
forward() cannot recover precision lost when `model.bfloat16()` quantized the
buffer.

### `tests/test_final_revision.py` (updated)
**Change:** (1) `test_rope_bf16_precision` rewritten: asserts
`inv_freq.dtype == float32` AND `inv_freq` values equal to the original after
`.to(bfloat16)` and `.bfloat16()`; head_dim 64 and 128; large positions 4096
and 100000; BF16 output compared against a reference computed from the
ORIGINAL FP32 inv_freq (tolerance 2e-2, not just `isfinite`). (2) New
`test_kv_cache_independent_kv_checks`: K-correct/V-wrong-dtype,
K-wrong-dtype/V-correct, and (when CUDA is available) K-correct/V-wrong-device
and K-wrong-device/V-correct — each must raise a clear error naming the
offending tensor BEFORE any modification, with `cache.pos` unchanged. (3) New
`test_benchmark_output_collision`: imports `unique_run_id` from all three
benchmark scripts and verifies the collision check considers `.json`, `.csv`
AND `.log` (any existing one forces a new run ID; the chosen ID collides with
nothing). 18 tests total.
**Status:** ALL PASS (CPU; the device-mismatch branch runs when CUDA is
available).

### `src/kv_cache.py`
**Change:** `_validate()` now checks `v_new.device` and `v_new.dtype`
INDEPENDENTLY against the cache (previously only `k_new`'s device/dtype were
checked). Errors name the offending tensor (`k_new` / `v_new`).
**Reason:** User review finding 3.

### `src/eval/bench_kv_cache.py`, `src/eval/bench_long_context.py`, `src/eval/bench_dense_moe.py`
**Change:** The run-ID collision check was refactored into a `unique_run_id()`
helper that considers ALL THREE output extensions (`.json`, `.csv`, `.log`):
if any of the three files for a run ID already exists, a numeric suffix is
appended until all three are free. (Previously only the `.json` file was
checked.)
**Reason:** User review finding 4 — a leftover `.csv` or `.log` from a partial
run would previously be overwritten.

### `BENCHMARK_METHODOLOGY.md`
**Change:** Corrected the Long Context "Generation latency" description: it is
the time of a FULL `InferenceEngine.generate()` call (KV-cache ON) and
INCLUDES the prefill forward pass and all decode steps (the whole `generate()`
region is timed; prefill is NOT excluded).
**Reason:** User review finding 5 — the prior text wrongly claimed prefill was
excluded.

**Safety:** NO GPU benchmark, NO training, NO checkpoint loading, NO container
intervention. Verification = CPU unit tests + static checks + one small
tensor-level CUDA device-move sanity check.
