# REVIEW BUNDLE — INDEX (v3 — final pre-pilot)

Created: 2026-11-28. Purpose: evidence package for external (ChatGPT) review of the
Hướng A implementation. All tests/evals in this bundle were **re-run for the
bundle** (CPU, no GPU); full output is in the per-group `.log` files.

**This is v3**: it incorporates the fixes from the first and second review rounds
(see `review_response/`). No GPU workload was run.

**Excluded (per "no large data files"):** all `.pt` checkpoints, all `.bin`
datasets, the full `logs/moe4.jsonl` (18.8 MB — replaced by a representative
sample), the full `logs/dense_129m.jsonl` (3.6 MB).

## 1. Files IN the bundle (by group)

### 01_ppl_leakage/ (PPL & data leakage)
| File | What it is |
|---|---|
| `PPL_LEAKAGE_AUDIT.md` | PPL computation verification + data-leakage audit (findings) |
| `verify_ppl.py` | Script: manual float64 cross-check of the PPL computation |
| `ppl.py` | The PPL implementation under audit |
| `make_test_split.py` | Script: builds the independent test split + verifies document-level disjointness |
| `test_manifest.json` | Manifest of the independent test split (15,388 docs, 0 overlap) |
| `make_test_split_verify.log` | Re-run log of the disjointness verification |
| `test_ppl.py` | Script: independent test-set PPL |
| `test_ppl.log` | Re-run log (Dense 2.6096, MoE-4 2.7306) |

### 02_moe/ (MoE)
| File | What it is |
|---|---|
| `MOE_IMPLEMENTATION_AUDIT.md` | MoE audit (6 requirements + code refs + benchmark data) |
| `test_moe.py`, `test_moe_aux.py`, `test_moe_metrics.py` | The 3 MoE test files |
| `moe_tests.log` | Re-run log (3/3 PASS) |
| `moe4_sample.jsonl` | **Representative sample** of the MoE training log (first/last routing + all val) — NOT the full log |

### 03_int8/ (INT8 quantization)
| File | What it is |
|---|---|
| `QUANTIZATION_RESULTS.md` | INT8 results (method, tests, size, PPL degradation) |
| `quantize.py`, `__init__.py` | The INT8 quantization module |
| `test_quant.py`, `test_quant.log` | 8-check test + re-run log (8/8 PASS) |
| `quant_ppl.py`, `quant_ppl.log` | PPL-degradation script + re-run log (Dense +0.020%, MoE −0.006%) |

### 04_niah/ (NIAH)
| File | What it is |
|---|---|
| `NIAH_FIX.md` | NIAH fix report (4 fixes + status distinction, criteria unchanged) |
| `niah.py` | The fixed NIAH implementation |
| `test_niah.py`, `test_niah.log` | 10-check test + re-run log (10/10 PASS) |

### 05_long_context/ (Long Context)
| File | What it is |
|---|---|
| `config.py` | Config dataclasses (added `step_offset`) |
| `train.py` | Training loop (global_step/finetune_step separation) |
| `rope.py` | RoPE implementation (base scaling + position interpolation) |
| `test_step_offset.py`, `test_step_offset.log` | 5-check test + re-run log (5/5 PASS) |
| `test_rope_long_context.py`, `test_rope_long_context.log` | 4-check test + re-run log (4/4 PASS) |
| `dense_129m_lc4096.yaml` | 15,000-step fine-tune config (RoPE base-scaling 2x, seq_len 4096) |
| `dense_129m_lc4096_pilot.yaml` | 100-step pilot config |
| `lc_pilot.py` | Pilot runner (VRAM gate + run + summary) |
| `run_lc_pilot.sh` | **Standalone GPU handoff wrapper** (the one-command entry point) |

### 06_project_changes/
| File | What it is |
|---|---|
| `FILE_LIST.md` | New + modified files (reconstructed; project is NOT a git repo) |
| `TEST_RESULTS.md` | All tests run + actual results (PASS/FAIL) + what's pending GPU |

### 07_model_sources/ (ADDED for direct verification)
| File | What it verifies |
|---|---|
| `moe.py` | Top-2 `torch.topk` gating, Switch-style softmax, aux loss, routing metrics |
| `block.py` | MoE replaces the FFN in MoE blocks |
| `model.py`, `attention.py` | `ModelConfig.rope_ext_factor`/`rope_interpolation` passed into `RoPE` (attention.py L34-38) |
| `rope.py` | Base-frequency scaling + position interpolation; `inv_freq` is `persistent=False` |
| `kv_cache.py`, `generate.py` | Dynamic KV cache; prefill + decode with cache |
| `ffn.py`, `rmsnorm.py` | SwiGLU FFN (the dense FFN / MoE expert); RMSNorm (fp32 for stability) |
| `ingest_local.py`, `make_test_split.py`, `verify_test_disjoint.py`, `manifest.json` | train/val pipeline vs independent test split (sha1 of actual content; `verify_test_disjoint.py` checks the ACTUAL corpus files, read-only) |

### review_response/ (ADDED this round — the fixes)
| File | What it is |
|---|---|
| `REVIEW_FINDINGS.md` | Each review finding + disposition + verification evidence |
| `FIXES_APPLIED.md` | Before/after for each fix (lc_pilot, wrapper, NIAH depth, INT8 scope, PPL) |
| `TEST_RESULTS.md` | 11/11 test files PASS (CPU) + what's pending GPU |

**New test files this round:** `05_long_context/test_rope_factor2_model.py`
(4/4 PASS), `01_ppl_leakage/test_ppl_partial_chunk.py` (2/2 PASS).
**Updated this round (v3):** `lc_pilot.py` (preflight checks ALL 6 output path
types; `--preflight` mode; no file writes on collision), `run_lc_pilot.sh`
(preflight BEFORE opening the log; exit-4 marker), `niah.py` (no corpus
repetition; `haystack_sufficient`/`budget_met`/`prompt_at_tail`), `test_niah.py`
(16 checks), `verify_test_disjoint.py` (supplementary scan — not a proof; raw
parquet pipeline is the primary evidence), `ppl.py`, `QUANTIZATION_RESULTS.md`
(scope clarified).

## 2. Files that DO NOT EXIST (requested but absent)

| Requested file | Status |
|---|---|
| `src/eval/quantize_ckpt.py` | **DOES NOT EXIST.** The INT8 quantize CLI lives in `src/quant/quantize.py` (included in 03). No separate `quantize_ckpt.py` was created. |
| `git status --short` / `git diff` | **NOT AVAILABLE** — the project is not a git repository. `FILE_LIST.md` reconstructs the changes instead. |

## 3. Files / results NOT yet checked (pending GPU handoff)

- **NIAH on the real models** (Dense / MoE / Dense-LC4096) — not yet run (GPU).
- **Long-context fine-tune pilot** (100 steps) — not yet run (GPU; wrapper `run_lc_pilot.sh` is ready and its resource-gate abort path was tested).
- **INT8 VRAM / throughput** — not yet measured (GPU). Only storage size + numerical error + PPL degradation are measured (CPU).
- **Dense vs MoE throughput / VRAM re-verification** — not re-run for this bundle; the earlier measured values (Dense 0.741 s/step / 12.08 GB, MoE 0.575 s/step / 10.95 GB) are from the original training and are cited in `MOE_IMPLEMENTATION_AUDIT.md`.

## 4. Results that are SAMPLES / partial (not full evaluation)

- `moe4_sample.jsonl` is a **representative sample** (first/last routing entries + all val), NOT the full 9,923-line training log.
- `test_ppl.log` evaluates the **first 16,384 tokens** of the 3.13M-token test set (a sample, not the full set).
- `quant_ppl.log` evaluates **8,192 tokens** (a sample, not the full test set).
- The independent test PPL (2.6096 / 2.7306) is a **sample-based** estimate, not a full-corpus evaluation.

## 5. Numbers WITHOUT a source log in this bundle (verify against original logs)

| Number | Source | In bundle? |
|---|---|---|
| Dense 0.741 s/step, 12.08 GB VRAM | original training (`logs/dense_129m.jsonl`, 3.6 MB — excluded) | ❌ full log excluded |
| MoE-4 0.575 s/step, 10.95 GB VRAM | original training (`logs/moe4.jsonl`, 18.8 MB — excluded) | ❌ full log excluded (sample only) |
| Dense val PPL 3.46, MoE val PPL 3.62 (used for ES) | original training logs (excluded) | ❌ |
| WikiText-2 PPL (Dense 7477, MoE 6280) | earlier out-of-domain eval (not re-run for this bundle) | ❌ |
| Dense 128,994,048 / MoE 113,283,840 total, 75,535,104 active params | `count_params()` (deterministic, reproducible from `config.py`) | ✅ reproducible |

**Note for the reviewer:** the CPU-reproducible numbers (params, INT8 size/error,
independent test PPL, all test PASS/FAIL) have source logs in this bundle. The
GPU-measured numbers (throughput, VRAM) rely on the original training logs which
are excluded for size; they are cited but not re-verified here.
