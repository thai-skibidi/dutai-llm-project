# PRETRAINING STRATEGY

Ngày: 2026-11-22. Trạng thái: **PLAN ONLY** — chưa chạy training, chưa benchmark.
Quy ước: **ĐO** = đã đo thực tế · **EST** = ước tính · **GIẢ ĐỊNH** = cần verify/profiling.

---

## 1. Training objective

**Causal next-token prediction** (loss = cross-entropy, targets đã shift sẵn — `dataset.py:27–28`, `train.py:192–194`).
**KHÔNG SFT. KHÔNG DPO/RLHF. KHÔNG Alpaca/HH-RLHF** (quyết định đã chốt). GSM8K/Open-R1: không mặc định sử dụng.

## 2. Token budget

**Chinchilla 20 tokens/parameter = 2.58B tokens — REFERENCE, không phải yêu cầu bắt buộc.**

**Đề xuất chính: 2.58B tokens trong ~2.04 ngày (expected throughput) + margin** (D4–D6, 3 ngày). Extend tới 5–6 epoch-equivalent (2.77B–3.32B) **chỉ nếu** validation còn cải thiện (mục 5).

**Định nghĩa: 1 epoch ≡ 1 lượt tiêu thụ toàn bộ TinyStories train split = 387.63M tokens từ TS.**
Mix 70/30: mỗi TS-epoch → tổng mixture 553.76M (TS 387.63M + WT103 166.13M).
**T_wt103 (BPE tokens): CHƯA BIẾT — đo sau tokenize thực tế (D1–D2).** BPE/word ratio 1.0–1.3 (T ≈ 128M–166M) = **sensitivity estimate only** — không dùng để chốt sampling.

| Budget | TS tokens | WT103 tokens | Tổng | Thời gian (exp/cons/opt) | Lặp WT103 (T ≈ 128M–166M — EST) |
|---|---|---|---|---|---|
| 1 epoch | 387.63M | 166.13M | 553.76M | 10.5h/11.4h/9.9h | 1.00–1.30× |
| 3 epoch | 1.163B | 498.4M | 1.661B | 31.5h/34.1h/30.3h | 3.01–3.90× |
| 5 epoch | 1.938B | 830.7M | 2.769B | 52.4h/56.8h/49.7h | 5.00–6.49× |
| 6 epoch | 2.326B | 996.8M | 3.323B | 63.1h/68.5h/59.9h | 6.00–7.80× |
| **Chinchilla 2.58B (4.66 epoch TS)** | **1.806B** | **774M** | **2.58B** | **2.04d/2.22d/1.93d** | **4.66–6.05×** |
| 8-day | 7.098B | 3.042B | 10.14B | 8d/8.7d/7.9d | 18.3–23.7× |
| 10-day | 8.869B | 3.801B | 12.67B | 10d/10.8d/9.8d | 22.9–29.7× |

**Throughput 129M (EST — không phải fact):** reference 75.5M DDP = 25,068.984 tok/s (ĐO, 300 measured steps, ok=true); FLOPs ∝ active params (129/75.5 = 1.709×): **expected ~14,670 · conservative ~13,500 · optimistic ~15,500 tok/s**. Giới hạn scaling: ops memory-bound (norm, embedding, attention softmax) không scale tuyến tính; grad checkpointing overhead; kernel efficiency thay đổi → **batch matrix D3 calibrate trước khi commit schedule**.

**Epoch-equivalent báo riêng per dataset.** Sampling with replacement → **không gọi repeated samples là "unique training tokens"**; unique exposure ≈ min(tokens consumed, corpus size).

## 3. Batch size & VRAM (matrix D3 — GPU sạch, LLM server dừng, tuần tự, không song song)

**Target: 12.8–13.6GB (80–85% của 16GB nominal).** **Throughput là tiêu chí chọn; VRAM là ràng buộc an toàn — không ép occupancy.**

| Config | Fixed (EST) | Batch 4 | Batch 8 | Batch 10 | Batch 12 |
|---|---|---|---|---|---|
| Dense 129M | 2.06GB | ≈7.2GB (45%) | ≈12.3GB (77%) | ≈14.9GB (93% ⚠) | ≈17.4GB (109% ❌) |
| MoE-4 12L | 3.42GB | ≈8.5GB (53%) | ≈13.7GB (85%) | ≈16.2GB (101% ❌) | — |
| MoE-8 12L | 6.14GB | ≈11.2GB (70%) | ≈16.4GB (102% ❌) | — | — |

**Quy trình search (mỗi config, tuần tự):**
1. Smoke test (1 step — VRAM peak, shape check).
2. Short benchmark: 50 warmup + 100 measured (wall-clock, `perf_counter`, sync trước dt — pattern đã fix trong `ddp_bench.py`).
3. Record: peak VRAM (torch + host rocm-smi), throughput global/per-GPU, step time (mean/median/p95), GPU util, RAM, OOM behavior, validation loss stability.
4. Reject OOM hoặc unstable (VRAM > 90% hoặc loss spike).
5. **Chọn best throughput/stability** — không nhất thiết batch cao nhất.
- Dense: bắt đầu batch 8 → thử 10 nếu 8 ổn (VRAM 77% → 93%).
- MoE-4: batch 8 (85% — đỉnh target).
- MoE-8: **chỉ batch 4** (70%); thử 6 (≈13.8GB, 86%) chỉ nếu 4 ổn và throughput tốt.
- Gradient accumulation: **tách riêng khỏi local batch** — tăng effective batch không tăng activation VRAM; effective batch thay đổi optimization behavior → LR có thể cần retune (mặc định: giữ grad_accum=1, local batch = effective batch).

## 4. Training schedule

| Tham số | Giá trị | Ghi chú |
|---|---|---|
| Warmup | **500 steps** (cố định) | `lr_at` `config.py:100–106` |
| LR peak | **1e-4** | |
| LR min | **1e-5** | cosine floor |
| Scheduler | **cosine 1 giai đoạn**, `total_steps` = **budget thực** | **KHÔNG giữ 1e9 horizon** (sai cho budget hữu hạn); `lr_at` clamped progress → **resume không reset LR** |
| Weight decay | 0.1 | |
| β | (0.9, 0.95) | |
| Grad clip | 1.0 | |
| Precision | bf16 (autocast, fp32 master) | |
| Grad checkpointing | ON | |
| DDP | 2 GPU, `HIP_VISIBLE_DEVICES=0,1` | DistributedSampler (verify zero overlap) |
| Validation interval | mỗi 2,000 steps | mục 5 |
| Checkpoint interval | `round(1800s / step_time)` per-config | `CHECKPOINT_AND_RECOVERY_PLAN.md` |

**Hai-giai-đoạn schedule / LR decay riêng: KHÔNG CẦN** — cosine đơn giai đoạn phù hợp (budget ngắn ~2–3 ngày, mixed small corpora; hai giai đoạn chỉ có lợi khi budget rất dài hoặc domain shift lớn). Ghi nhận: nếu extend budget giữa chừng (5→6 epoch), cosine recompute với total_steps mới — LR tiếp tục decay, không reset (clamped progress).

**LR cho effective batch lớn hơn:** giữ 1e-4 (linear scaling rule gợi ý 1e-4×1.5 cho batch 24, nhưng với model nhỏ + cosine + budget ngắn, 1e-4 là starting point an toàn — **tunable, không phải universal truth**).

## 5. Validation-driven training & early stopping

**Track (JSONL + TensorBoard):** train loss · **TinyStories val loss (riêng)** · **WT103 val loss (riêng)** · weighted val (0.7×TS + 0.3×WT103 — tương ứng mix chọn; nếu mix 80/20: 0.8/0.2) · **WikiText-2 PPL (RIÊNG — chỉ final evaluation, KHÔNG vào stopping loop, KHÔNG dùng điều chỉnh training)** · generalization gap (train vs val) · loss trend · LR · grad norm · NaN/Inf · tokens processed · **tokens consumed per dataset**.

**Không dùng test set cho early stopping. Không so loss khác domain trực tiếp** (domain/normalization khác — báo cáo riêng per-domain; nếu 1 domain cải thiện + domain khác degrade → **report**, không tự quyết).

**Validation design:**
- **Mỗi 2,000 steps:** **fixed representative subset 2M tokens/domain** (seed cố định, **cùng subset mọi lần** — cho stopping: nhanh, ổn định, comparable).
- **Full validation** (TS val 3.89M tokens + WT103 official val full) — cho **đánh giá cuối** (không mỗi interval — quá chậm: ~80s + WT103 val).
- Validation batch: batch 8, shuffle=False (khả repeat), bf16, rank-0 only + barrier.

**Early stopping policy (initial thresholds — TUNABLE, không phải universal truth):**
- **min_delta = 0.01** (trên weighted val, smoothed 2 consecutive measurements — không stop trên 1 điểm noisy).
- **patience = 5 validation intervals (10,000 steps)** không cải thiện ≥ min_delta.
- **KHÔNG stop trước 1B tokens** (minimum training budget) — trừ severe overfitting (train loss giảm + val tăng > 0.5 liên tục 3 intervals).
- **Plateau policy:** (1) giữ LR floor 1e-5 (cosine đã decay — không giảm thêm); (2) chờ recovery (patience window); (3) stop sau 5 intervals không cải thiện.
- **Best checkpoint** theo weighted val (separate từ periodic checkpoints — retention policy `CHECKPOINT_AND_RECOVERY_PLAN.md`).
- **Maximum budgets:** token budget (2.58B hoặc extend cap) + wall-clock budget (3 ngày cho Dense D4–D6) — stop khi chạm, save final checkpoint.

## 6. Leakage prevention (honest framing)

- **WikiText-2 và WikiText-103 CÙNG NGUỒN Wikipedia** → **WT2 KHÔNG PHẢI benchmark độc lập với WT103** (overlap nội dung có thể). WT2 val/test = **reference benchmark chuẩn để so sánh PPL với nghiên cứu trước** — không gọi là "độc lập".
- **NEEDS EXECUTION (sau khi có WT103):** đo **10-gram overlap** WT103-train vs WT2 val/test → report caveat trong final report.
- **WT103 test split: HOÀN TOÀN NGOÀI training và early stopping** (chỉ final evaluation nếu dùng).
- **Primary validation cho stopping:** TinyStories val (3.89M, disjoint by construction — split document-level seed 42) + WT103 official val (disjoint từ train split của nó).
- Tokenizer training corpus: TinyStories train only (val/test không dùng) — policy ghi trong manifest.
- **Split isolation:** mỗi split có file .bin riêng (mục 2 `DATASET_AND_TOKENIZER_PLAN.md`) — không sequence nối train/val/test.

## 7. Vấn đề còn tồn tại (UNRESOLVED)

1. **Throughput 129M: EST** — batch matrix D3 calibrate.
2. **Mix ratio cuối: chưa chốt** — chờ T_wt103 (mặc định 80/20 hoặc capped).
3. **T_wt103: chưa biết** — đo sau tokenize (D1–D2).
4. **LR cho effective batch lớn: tunable** — không có bằng chứng cần retune; monitor loss stability D4.
