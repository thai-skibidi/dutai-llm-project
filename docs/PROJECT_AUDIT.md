# PROJECT AUDIT — dutai-llm-project

**Audit date:** 2026-11-30 (this goal). **Source of truth:** source code, config,
training logs, checkpoint metadata, and result JSONs — NOT the stale README.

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
- **Attention:** SDPA with `EFFICIENT_ATTENTION` (avoids materializing S×S matrix);
  causal masking; GQA KV→query head mapping. `src/model/attention.py`.
- **Normalization:** RMSNorm (pre-norm). **FFN:** SwiGLU (dense) / MoE (expert).
- **Token count:** 129.0M (dense), 113.28M total / ~75.5M active (MoE-4).

## 3. Datasets actually used (verified)

- **Pretraining / long-context:** TinyStories (English). `data/corpus/` (train/val/test).
  Dense 129M: 1.57B tokens. LC4096: continued from dense. MoE-4: 1.13B tokens.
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
| Unit tests (CPU) | `tests/` | 43 passed (1 GPU-only test deselected) |

## 8. Benchmarks NOT completed (status)

| Benchmark | Status | Reason / run command |
|---|---|---|
| KV Cache (GPU) | `GPU_BENCHMARK_PENDING` | `python3 src/eval/bench_kv_cache.py --device cuda --lengths 128 512 1024 2048 --max-new 16 --repeats 3` |
| Long Context (GPU) | `GPU_BENCHMARK_PENDING` | `python3 src/eval/bench_long_context.py --device cuda` |
| Dense vs MoE (GPU) | `GPU_BENCHMARK_PENDING` | `python3 src/eval/bench_dense_moe.py --device cuda --repeats 3` |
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
- **Dense vs MoE:** different layer counts (12 vs 8) and token budgets (1.57B vs 1.13B) —
  a CPU comparison under identical inference conditions but **not a fully equal comparison**
  (stated); **no GPU speed claim** (GPU not measured).
- **CPU vs GPU:** CPU results not directly comparable to GPU; GPU runbook authoritative for speed.
- **NIAH test set:** small 20-code pool reused 20× — a single code-dependent mismatch
  accounts for 20 of 22 sample errors (systematic code-dependent mismatch; cause undetermined,
  not asserted as a memorization artifact).

## 11. Grading matrix (ma trận đánh giá) — Hướng A

| Tiêu chí | Trọng số | Code hiện có | Bằng chứng | Trạng thái | Việc còn thiếu |
|---|---:|---|---|---|---|
| Kiến trúc decoder-only (GQA, RoPE, SwiGLU) | — | `src/model/` | 43 unit test PASS; config verified | ✅ verified | — |
| Tokenizer tự xây (BPE 32K) | — | `src/tokenizer/` | round-trip EN lossless; EN-only verified | ✅ verified | — |
| Pretraining Dense 129M | — | `logs/dense_129m.jsonl` | val PPL 3.431, 1.57B tok | ✅ verified | — |
| Long Context 4096 (RoPE ×2) | — | `logs/dense_129m_lc4096.jsonl` | val PPL 3.288, test 3.480 | ✅ verified | — |
| **KV Cache** (nâng cao) | ~20% | `src/kv_cache.py`, `bench_kv_cache.py` | CPU 4.1–12.2× speedup (exploratory); ON=OFF tokens | ✅ CPU_BENCHMARKED | GPU run pending |
| **MoE Top-2 + aux loss** (nâng cao) | ~20% | `src/model/moe.py` | per-expert util 25.21/25.25/24.80/24.73% (training log, no collapse); aux 0.080 | ✅ CPU_BENCHMARKED | GPU run pending |
| **RoPE scaling / Long Context** (nâng cao) | ~20% | `src/model/rope.py`, `bench_long_context.py` | sampled PPL 3.15–3.75 by L (4-window); 4096 OK | ✅ CPU_BENCHMARKED | GPU run pending |
| **INT8 quantization** (cải tiến) | ~10% | `src/quant/quantize.py` | 4.0× weight payload; PPL +0.023% (8192 tok); storage-only | ✅ CPU_BENCHMARKED | GPU runtime N/A (no kernel) |
| **Needle-FT v2 + Error Analysis** (cải tiến) | ~10% | `experiments/07_needle_ft/` | 94.5% (Track B); 22 errors analyzed; v1 excluded | ✅ done | — |
| Dense vs MoE comparison | — | `bench_dense_moe.py` | fair bench (interleaved); fairness stated | ✅ CPU_BENCHMARKED | GPU run pending |
| Báo cáo khoa học | — | `reports/main_report.md` | 12 sections; 7 figures; refs verified | ✅ draft complete | GPU numbers TBD |
| README | — | `README.md` | updated to verified state | ✅ updated | — |
| GPU benchmark readiness | — | `docs/GPU_BENCHMARK_RUNBOOK.md` | all scripts device-aware, CPU-tested | ✅ GPU_CODE_READY | manual GPU run |

**Nâng cao (~20%):** KV Cache, MoE Top-2, RoPE/Long Context — all `CPU_BENCHMARKED`,
GPU pending. **Cải tiến (~10%):** INT8, Needle-FT v2 + Error Analysis — all done.
