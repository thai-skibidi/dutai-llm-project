# PROJECT AUDIT — dutai-llm-project

**Audit date:** 2026-11-30 (this goal). **Source of truth:** source code, config,
training logs, checkpoint metadata, and result JSONs — NOT the stale README.
**Updated 2026-11-30 (evening):** the three GPU benchmarks listed in §8 were
completed on 2026-11-30 (result JSONs in `experiment_results/gpu/`); the unit
test count in §7/§11 is corrected to the measured pytest outcome; §2 attention
description updated to the current selectable-backend design.

> This document records the verified state of the project. Every claim cites a
> concrete artifact path. Statuses use the goal's legend:
> `CPU_TESTED` · `CPU_BENCHMARKED` · `CPU_SMOKE_TESTED` · `CODE_READY` ·
> `GPU_CODE_READY` · `DEFERRED_RAM_SAFETY` · `GPU_BENCHMARK_PENDING` · `BLOCKED`.

---

## 1. Project structure

```
src/            # core code (model, tokenizer, kv_cache, quant, train, generate, eval)
  model/        #   decoder-only: attention (GQA+RoPE+SDPA), ffn (SwiGLU), moe (Top-2), block, rmsnorm
  tokenizer/    #   self-built byte-level BPE (32K vocab)
  eval/         #   benchmarks: bench_kv_cache, bench_long_context, bench_dense_moe, quant_ppl
  quant/        #   INT8 weight-only quantize
  data/         #   dataset loaders
config/         # model + training configs (dense_129m, dense_129m_lc4096, moe4, ...)
checkpoints/    # all checkpoints (source + experimental + INT8)
data/           # tokenizer, corpus (TinyStories train/val/test)
experiments/    # experiment runs (07_needle_ft = NIAH fine-tune)
logs/           # training logs (JSONL)
experiment_results/cpu/   # CPU benchmark outputs (kv_cache, long_context, dense_moe)
reports/        # main_report.md + figures/
docs/           # this audit, GPU_BENCHMARK_RUNBOOK.md
tests/          # unit tests (CPU + 1 GPU-only)
scripts/        # make_report_figures.py, etc.
```

## 2. Model & current configuration (verified from source + config)

- **Architecture:** decoder-only, pure `torch.nn.Module` (no `AutoModelForCausalLM`).
  `src/model/model.py`, `src/model/block.py`.
- **Dense 129M (official):** `config/dense_129m.yaml` — d_model 768, **12 layers**,
  12 query heads, **4 KV heads (GQA)**, intermediate 3072, vocab 32768, tied
  embeddings, max_context 2048, RoPE theta 10000, `rope_ext_factor 1.0`.
- **LC4096 (official long-context):** `config/dense_129m_lc4096.yaml` — same as
  dense_129m but `max_context 4096`, `rope_ext_factor 2.0` (base-frequency scaling ×2).
- **MoE-4:** `config/moe4.yaml` — 8 layers, 4 experts/layer, **Top-2** routing,
  auxiliary load-balancing loss (`src/model/moe.py`), `expert_intermediate_size 1024`.
- **Attention:** selectable backend — **SDPA (default)** for training and
  inference (explicit causal mask, standard + offset/cache positions; PyTorch
  selects the sub-backend; no specific ROCm sub-backend forced/verified) and a
  **manual** reference implementation (explicit matmul + causal mask + softmax)
  for controlled benchmarking; GQA KV→query head mapping. `src/model/attention.py`.
- **Normalization:** RMSNorm (pre-norm). **FFN:** SwiGLU (dense) / MoE (expert).
- **Token count:** 129.0M (dense), 113.28M total / ~75.5M active (MoE-4).

## 3. Datasets actually used (verified)

- **Pretraining / long-context:** TinyStories (English). `data/corpus/` (train/val/test).
  Dense 129M: 1.57B tokens. LC4096: continued from dense. MoE-4: 1.13B tokens.
  **Provenance (final, confirmed 2026-11-30): the official recorded training
  corpus was TinyStories only.** The recorded corpus
  (`data/corpus/manifest.json`, 2026-11-22 ingest) lists **only TinyStories
  sources** (4 train shards, 1,781,213 train docs / 1.6B chars — the manifest
  `total_chars` equals the sum of the listed shards exactly) and the 2026-11-23
  dataset audit (`reports/final_pretraining_plan_2026/CURRENT_DATASET_FACTS.md`)
  verified the tokenized train/val bins as TinyStories-derived. The planned
  70/30 mix with a second dataset (WikiText-103, `PRETRAINING_STRATEGY.md`)
  was **not applied to the official run**
  (`DATASET_SPLIT_AND_MIXING_DECISION.md`: "TinyStories only (no mixing)").
  The ingest pipeline (`src/data/ingest_local.py`) is dataset-agnostic (HF
  parquet, jsonl, txt, zip, gz) — a capability, not evidence of use of other
  datasets.
- **NIAH fine-tune (v2):** `experiments/07_needle_ft/runs/RETRAIN_20261129_120632/data/`
  — `needle_train_v2.json` (2000 samples, 100 codes), `needle_val_v2.json` (400, 20 codes),
  `needle_test_v2.json` (400, 20 codes, seed 20261129, 4 lengths × 5 depths, **disjoint
  code pools**).
- **Tokenizer:** self-built byte-level BPE, 32K vocab, English-only (per đề; Vietnamese
  not required). `data/tokenizer/tokenizer.json`.

## 4. Source checkpoints (official, verified intact via SHA256)

| Checkpoint | SHA256 (first 8) | Size | mtime |
|---|---|---:|---|
| `checkpoints/dense_129m_lc4096_final.pt` | `a9979617` | 1548 MB | 2026-11-28 (unmodified) |
| `checkpoints/dense_129m_best.pt` | `325fc396` | 1548 MB | — |
| `checkpoints/moe4_best.pt` | `e6af7a0f` | 1359 MB | — |
| `experiments/.../checkpoints/needle_ft_v2.pt` | `f9cb61c1` | — | — |

**No source checkpoint was modified this goal.** The only new artifact is
`checkpoints/dense_129m_lc4096_final_int8.pt` (154.9 MB, created by INT8 quantization).

## 5. Experimental checkpoints

- `dense_129m_lc4096_sft_final.pt` / `_sft_step133000.pt` (SFT — **not run/confirmed this goal**).
- `dense_129m_lc4096_pilot_final.pt`, step checkpoints (128000/130500/133000).
- `moe4_step80000/85000/90000.pt`, `moe4_final.pt`.
- INT8: `dense_129m_best_int8.pt`, `moe4_best_int8.pt`, `dense_129m_lc4096_final_int8.pt`.

## 6. Verified training results (from logs)

| Run | Log | Final val PPL | Notes |
|---|---|---:|---|
| Dense 129M pretrain | `logs/dense_129m.jsonl` | 3.431 | 1.57B tokens |
| LC4096 long-context | `logs/dense_129m_lc4096.jsonl` | 3.288 | val; test PPL 3.480 (`logs/ppl_dense_129m_lc4096_final.txt`) |
| MoE-4 | `logs/moe4.jsonl` | 3.590 | no expert collapse |
| NIAH fine-tune v2 | run dir `RETRAIN_20261129_120632` | val EM 80% (step 500); train loss 10.3 → 0.0561 | corrected causal alignment |

## 7. Benchmarks completed (CPU) — `CPU_BENCHMARKED`

| Benchmark | Artifact | Key result |
|---|---|---|
| KV Cache ON/OFF | `experiment_results/cpu/kv_cache/` | 4.1–12.2× end-to-end, 12.9–48.3× per-token (single-measure exploratory); identical tokens (ON=OFF) |
| Long Context | `experiment_results/cpu/long_context/` | 4-window sampled PPL 3.15 (L=4096) → 3.75 (L=512); 4096 prefill OK (no OOM) |
| Dense vs MoE | `experiment_results/cpu/dense_moe/` | sampled PPL 3.842 (129M) vs 4.051 (113.28M), +5.44%; per-expert util 25.21/25.25/24.80/24.73% (training log); aux 0.080 |
| INT8 LC4096 | `checkpoints/dense_129m_lc4096_final_int8.pt` | 4.0× weight payload; PPL +0.023% on 8192 test tokens (storage-only) |
| NIAH v2 error collection | `experiments/.../results/needle_test_finetuned_v2_errors.json` | 378/400 (94.5%); 22 errors collected + analyzed |
| Unit tests (CPU) | `tests/` | 174 test functions (26 files); **pytest: 173 passed, 1 skipped** (GPU self-skip, `test_ddp_smoke.py`); `test_quant.py` also runs in script mode (`python3 tests/test_quant.py`) |

## 8. Benchmarks — GPU (completed 2026-11-30) and remaining

| Benchmark | Status | Evidence / result |
|---|---|---|
| KV Cache (GPU, 2×2) | `GPU_BENCHMARKED` 2026-11-30 | `experiment_results/gpu/kv_cache/kv_cache_benchmark_20261130_080358.json` — Manual/SDPA × ON/OFF, 1 warmup + 3 repeats; 1.18–8.78× end-to-end, 1.19–18.10× per-token (grows with L); Manual > SDPA at all L |
| Long Context (GPU, official) | `GPU_BENCHMARKED` 2026-11-30 | `experiment_results/gpu/long_context/long_context_benchmark_20261130_081148.json` — `fixed-target-v1`, 32 targets; PPL 3.2149→3.1645 (L=512→4096); prefill 0.0122→0.4326 s; peak VRAM 0.346→2.277 GB (allocated) |
| Dense vs MoE (GPU, sequential) | `GPU_BENCHMARKED` 2026-11-30 | `experiment_results/gpu/dense_moe/dense_moe_benchmark_20261130_081237.json` — Dense 180.46 vs MoE 134.99 tok/s (+33.7%); PPL 3.8409 vs 4.0449 (4 windows, 2,044 tok); peak VRAM 0.346 vs 0.309 GB (MoE −10.9%) |
| INT8 (GPU runtime) | **NOT AVAILABLE** | no INT8 GEMM kernel on gfx1200 (ROCm 10.2) — storage-only |
| SFT training | **NOT RUN** | checkpoint exists but not confirmed this goal (out of scope: no retraining) |

## 9. Bugs discovered & fixed (this goal)

1. `bench_kv_cache.py` — decode input shape (1,)→(1,1); prompt `.to(device)`; closure
   scoping for OFF-mode recompute. **Fixed; CPU benchmarked.**
2. `bench_long_context.py` — PPL target alignment (logits L-1 vs target L). **Fixed; CPU benchmarked.**
3. `collect_niah_errors.py` — `_ROOT` path depth (4 levels up). **Fixed; 400-sample run completed.**
4. `make_report_figures.py` — training-curve subsampling (range→stride). **Fixed; 7 figures generated.**
5. Report references — [9] FlashAttention (Dao et al., NeurIPS 2022) and [11] NIAH
   (Kamradt, 2023) corrected from fabricated citations. **Fixed.**
6. `bench_long_context.py` + `bench_dense_moe.py` — PPL computed as `2**mean_loss`
   (base-2 error); PyTorch cross_entropy returns natural-log loss, so corrected to
   `exp(mean_loss)`. Stored values converted offline (`corrected = old**(1/ln2)`),
   legacy preserved under `ppl_legacy_base2` + `.legacy` backups. **Fixed.**
7. `bench_dense_moe.py` — `mean_util` averaged the 4 experts within each layer
   (not per-expert); renamed to `mean_util_per_expert` and computed across
   layers. Per-expert balance now cited from the training log instead. **Fixed.**
8. Report reference [5] — corrected to Chen et al., Positional Interpolation,
   arXiv:2306.15595, ICLR 2024 (was a wrong arXiv ID); added [12] Liu et al.,
   Scaling Laws of RoPE-based Extrapolation, arXiv:2310.05209, ICLR 2024. **Fixed.**

## 10. Unresolved limitations

- **INT8:** weight-tensor payload compression only; no INT8 GEMM on gfx1200 —
  **no compute-speedup or VRAM-resident claim.**
- **FP8:** no kernel — not implemented.
- **Tokenizer:** English-only (per đề); Vietnamese round-trip not lossless (not a requirement).
- **Dense vs MoE:** different layer counts (12 vs 8) and token budgets (1.57B vs 1.13B full run; 1.45B vs 1.057B checkpoint) — measured under identical inference conditions on both CPU and GPU (2026-11-30) but **not a fully equal comparison** (stated). GPU: Dense 33.7% faster; the MoE dispatch mechanism (Python loop + `nonzero()` sync + gather/scatter; no grouped GEMM/fused kernel in the code) is source-confirmed; the time split among sync/small-GEMM/launch is a hypothesis pending profiling.
- **CPU vs GPU:** CPU runs are exploratory history; the 2026-11-30 GPU runs are the authoritative speed/VRAM results (§8).
- **NIAH test set:** small 20-code pool reused 20× — a single code-dependent mismatch
  accounts for 20 of 22 sample errors (systematic code-dependent mismatch; cause undetermined,
  not asserted as a memorization artifact).

## 11. Grading matrix (ma trận đánh giá) — Hướng A

| Tiêu chí | Trọng số | Code hiện có | Bằng chứng | Trạng thái | Việc còn thiếu |
|---|---:|---|---|---|---|
| Kiến trúc decoder-only (GQA, RoPE, SwiGLU) | — | `src/model/` | 174 test functions (26 files); pytest: 173 passed / 1 skipped (GPU); config verified | ✅ verified | — |
| Tokenizer tự xây (BPE 32K) | — | `src/tokenizer/` | round-trip EN lossless; EN-only verified | ✅ verified | — |
| Pretraining Dense 129M | — | `logs/dense_129m.jsonl` | val PPL 3.431, 1.57B tok | ✅ verified | — |
| Long Context 4096 (RoPE ×2) | — | `logs/dense_129m_lc4096.jsonl` | val PPL 3.288, test 3.480 | ✅ verified | — |
| **KV Cache** (nâng cao) | ~20% | `src/kv_cache.py`, `bench_kv_cache.py` | GPU 2×2 (2026-11-30): 1.18–8.78× end-to-end, 1.19–18.10× per-token; Manual > SDPA; CPU exploratory 4.1–12.2× (history) | ✅ GPU_BENCHMARKED | — |
| **MoE Top-2 + aux loss** (nâng cao) | ~20% | `src/model/moe.py` | per-expert util 25.21/25.25/24.80/24.73% (training log, no collapse); aux 0.080; GPU Dense-vs-MoE 2026-11-30 (dispatch mechanism source-confirmed) | ✅ GPU_BENCHMARKED | — |
| **RoPE scaling / Long Context** (nâng cao) | ~20% | `src/model/rope.py`, `bench_long_context.py` | GPU official (2026-11-30): PPL 3.2149→3.1645 (L=512→4096, 32 targets); prefill ≈35× for 8× context; VRAM 0.346→2.277 GB | ✅ GPU_BENCHMARKED | — |
| **INT8 quantization** (cải tiến) | ~10% | `src/quant/quantize.py` | 4.0× weight payload; PPL +0.023% (8192 tok); storage-only | ✅ CPU_BENCHMARKED | GPU runtime N/A (no kernel) |
| **Needle-FT v2 + Error Analysis** (cải tiến) | ~10% | `experiments/07_needle_ft/` | 94.5% (Track B); 22 errors analyzed | ✅ done | — |
| Dense vs MoE comparison | — | `bench_dense_moe.py` | fair bench (sequential, isolated VRAM); fairness stated; GPU 2026-11-30 | ✅ GPU_BENCHMARKED | — |
| Báo cáo khoa học | — | `reports/main_report.md` | v3 + PDF typeset (academic-style; IEEE two-column template unavailable — stated); 10 figures; refs verified | ✅ complete | — |
| README | — | `README.md` | updated to verified state (GPU results, Model Weights, Data and Provenance, requirements) | ✅ updated | — |
| GPU benchmark readiness | — | `docs/GPU_BENCHMARK_RUNBOOK.md` | all scripts device-aware, CPU-tested; **all three GPU benchmarks run 2026-11-30** | ✅ GPU_BENCHMARKED | — |

**Nâng cao (~20%):** KV Cache, MoE Top-2, RoPE/Long Context — all `GPU_BENCHMARKED`
(2026-11-30). **Cải tiến (~10%):** INT8, Needle-FT v2 + Error Analysis — all done.
