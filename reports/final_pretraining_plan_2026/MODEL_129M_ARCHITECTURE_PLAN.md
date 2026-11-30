# MODEL 129M ARCHITECTURE PLAN

Ngày: 2026-11-22. Trạng thái: **PLAN ONLY** — không sửa config, không sửa code.
Quy ước: **ĐO** = đã đo thực tế · **EST** = ước tính · **GIẢ ĐỊNH** = cần verify/profiling.

---

## 1. Cấu hình mục tiêu (Dense 129M)

| Tham số | Giá trị | Ghi chú |
|---|---|---|
| `n_layers` | 12 | (hiện tại: 8) |
| `d_model` | 768 | giữ |
| `n_heads` | 12 (Q) | GQA giữ |
| `n_kv_heads` | 4 (KV) | n_rep = 3 |
| `head_dim` | 64 | giữ |
| `intermediate_size` | **3072** (SwiGLU) | (hiện tại: 2048) |
| `vocab_size` | 32,768 | giữ (tied) |
| `tie_weights` | **true** | verify `model.py:27–28` — lm_head.weight = embed.weight |
| `max_context` | 2048 (baseline) → 4096 (long-context experiment) | RoPE ext_factor / interpolation |
| `rope_theta` | 10000.0 | base-frequency scaling: `theta × ext_factor` (`rope.py:32–35`) |
| **QK-Norm** | **KHÔNG** | ❌ NOT IMPLEMENTED trong code hiện tại; **quyết định: không thêm** — không bằng chứng cần cho model 129M; thêm = thay đổi kiến trúc + checkpoint không tương thích. (Nếu sau này cần: 2 RMSNorm 768-dim trước q_proj/k_proj tại `attention.py:49–51`.) |

## 2. Parameter count — tính chính xác (công thức verify)

**Công thức verify:** áp dụng cho config 75.5M hiện tại cho ra **75,510,528** — khớp chính xác số đã báo cáo (orchestrator log + `count_params()` `config.py:39–60`).

**Dense 129M (12L, D768, 12Q/4KV, hd64, I3072, V32768, tied):**

| Thành phần | Công thức | Params |
|---|---|---|
| Attention/layer | Q 768×768 + K 768×256 + V 768×256 + O 768×768 | 1,572,864 |
| FFN/layer (SwiGLU) | 3 × 768 × 3072 | 7,077,888 |
| Norms/layer (2 × RMSNorm) | 2 × 768 | 1,536 |
| **12 layers** | 12 × (1,572,864 + 7,077,888 + 1,536) | 103,827,456 |
| Embedding (tied với LM head — đếm 1 lần) | 32,768 × 768 | 25,165,824 |
| Final RMSNorm | 768 | 768 |
| **TOTAL** | | **128,994,048 ≈ 129.0M** |

**MoE 12L/eI1536/top-2** (expert FFN = 3×768×1536 = 3,538,944; router = 768×E, tính trên **toàn bộ E logits**):

| Config | Per-layer total | **Total** | **Active/token** |
|---|---|---|---|
| MoE-4 (E=4) | 1,572,864 + 4×3,538,944 + 3,072 + 1,536 = 15,733,248 | **213,965,568 (213.97M)** | 12×(1,572,864 + 2×3,538,944 + 3,072 + 1,536) + 25,165,824 + 768 = **129,030,912 (129.03M)** |
| MoE-8 (E=8) | 1,572,864 + 8×3,538,944 + 6,144 + 1,536 = 29,892,096 | **383,871,744 (383.87M)** | 12×(1,572,864 + 2×3,538,944 + 6,144 + 1,536) + 25,165,824 + 768 = **129,067,776 (129.07M)** |

**Phân biệt config cũ 8L/eI1024** (README/pilot — KHÔNG trộn lẫn với config mới):
MoE-4: total 113,283,840 (113.28M) / active 56,660,736 (56.66M) · MoE-8: total 188,805,888 (188.81M) / active 56,685,312 (56.69M).

**NEEDS EXECUTION (khi implementation được phép):** verify bằng `count_params()` (`config.py:39–60`) trên model instance (CPU) cho 129M / MoE-4 / MoE-8.

## 3. Memory analysis (EST — cần benchmark verify)

**Autocast bf16 ≠ model bf16:** params + gradients giữ **fp32** (model tạo fp32, `autocast` chỉ cast compute); optimizer moments fp32.
**Fixed memory/GPU = N_params × 4B × 4 tensors** (params + grads + 2 AdamW moments):

| Model | Params | Fixed/GPU |
|---|---|---|
| 75.5M (ĐO: batch-8 host peak 7.2GB) | 75,510,528 | 1.21GB (→ activations ≈ 6.0GB) |
| Dense 129M | 128,994,048 | **2.06GB** |
| MoE-4 12L | 213,965,568 | **3.42GB** |
| MoE-8 12L | 383,871,744 | **6.14GB** |

**Activation memory (EST):** scale ×1.709 (129/75.5) từ 75.5M (grad checkpointing ON — activation ∝ layers×batch, không ∝ layers×batch×seq): 0.75GB/batch-unit (75.5M) → 1.28GB/batch-unit (129M active compute).

| Config | Fixed | Batch 4 | Batch 8 | Batch 10 | Batch 12 |
|---|---|---|---|---|---|
| Dense 129M | 2.06GB | **≈7.2GB (45%)** | ≈12.3GB (77%) | ≈14.9GB (93% ⚠) | ≈17.4GB (109% ❌ OOM risk) |
| MoE-4 12L | 3.42GB | ≈8.5GB (53%) | ≈13.7GB (85% — đỉnh target) | ≈16.2GB (101% ❌) | — |
| MoE-8 12L | 6.14GB | ≈11.2GB (70%) | ≈16.4GB (102% ❌) | — | — |

**Target VRAM: 12.8–13.6GB (80–85% của 16GB nominal)** (13.7–14.5GB nếu tính trên 17.1GB actual). **Throughput là tiêu chí chọn batch; VRAM là ràng buộc an toàn — không ép occupancy.** Batch matrix D3 sẽ quyết định (EST trên — chưa phải số đo).

**Gradient memory:** fp32, = params size (516MB cho 129M) — đã gồm trong fixed.
**Communication (DDP):** all-reduce gradients **toàn bộ params** (fp32/bf16) mỗi step — 129M ≈ 0.52GB/step/rank; MoE-8 ≈ 1.54GB/step/rank (**3× Dense — GIẢ ĐỊNH cần profiling, không phải số đo**). RCCL over PCIe (P2P=True nhưng DDP không phụ thuộc P2P).

## 4. Changes required (checklist — KHÔNG thực hiện ở giai đoạn plan)

| # | Thay đổi | File | Ghi chú |
|---|---|---|---|
| 1 | Config mới `config/dense129.yaml` (n_layers 12, intermediate 3072; train section theo `PRETRAINING_STRATEGY.md`) | `config/` | File mới — không đụng config cũ |
| 2 | Test param count 129M/MoE (extend `tests/test_model.py::test_param_count_matches_formula`) | `tests/` | Verify mục 2 |
| 3 | KV cache `max_len` = context + max_new_tokens (đã dynamic theo prompt length — `generate.py:59–61`) | — | Không cần sửa |
| 4 | NIAH lengths 1024/2048/4096 (đã support qua CLI `--lengths`) | `src/eval/niah.py` | Mở rộng: nhiều needle lengths, cache on/off, TTFT/TPOT |
| 5 | Evaluation scripts (PPL, NIAH) đọc `model_cfg` từ checkpoint — đã support (`ppl.py:75`, `niah.py:65`) | — | Không cần sửa |
| 6 | **Checkpoint cũ 75.5M KHÔNG tương thích với 129M** (shape khác) — giữ riêng, không overwrite | `checkpoints/` | Policy trong `CHECKPOINT_AND_RECOVERY_PLAN.md` |
| 7 | Data mixing module (mới) | `src/data/mixture.py` | `DATASET_AND_TOKENIZER_PLAN.md` mục 4 |
| 8 | Early stopping + signal handling + checkpoint system (atomic/retention/RNG per-rank) | `src/train.py` | `CHECKPOINT_AND_RECOVERY_PLAN.md` |
| 9 | MoE metrics (routing entropy, load imbalance, per-layer utilization) | `src/model/moe.py` + `train.py` | `MOE_LONG_CONTEXT_QUANTIZATION_PLAN.md` |

**Không thay đổi:** kiến trúc model (không thêm QK-Norm, không đổi GQA/RoPE/SwiGLU), tokenizer (trừ khi decision retrain — mục 5 `DATASET_AND_TOKENIZER_PLAN.md`), dataset splits.

## 5. Vấn đề còn tồn tại (UNRESOLVED)

1. **Param counts 129M/MoE-4/MoE-8: tính tay, khớp công thức `count_params()`** — verify bằng model instance khi implementation được phép (NEEDS EXECUTION).
2. **Activation VRAM scaling ×1.709: EST** — batch matrix D3 verify (không assume tuyến tính hoàn toàn — grad checkpointing + ops memory-bound).
3. **DDP communication cost: GIẢ ĐỊNH** (all-reduce ∝ params) — profiling D3.
