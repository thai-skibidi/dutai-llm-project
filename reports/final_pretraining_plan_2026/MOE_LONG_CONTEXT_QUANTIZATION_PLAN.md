# MOE, LONG-CONTEXT & QUANTIZATION PLAN

Ngày: 2026-11-22. Trạng thái: **PLAN ONLY** — chưa chạy benchmark, chưa training.
Quy ước: **ĐO** = đã đo thực tế · **EST** = ước tính · **GIẢ ĐỊNH** = cần profiling/verify.

---

## 1. MoE research plan

### 1.1. Config (12L/eI1536 — active ≈ Dense 129M)

| Tham số | Giá trị | Ghi chú |
|---|---|---|
| Layers | 12 | như Dense 129M |
| Experts/layer | **4 (MoE-4)** / **8 (MoE-8)** | |
| Expert FFN | SwiGLU, eI = **1536** (3×768×1536 = 3,538,944/expert) | 2 experts × 1536 = 3072 = dense FFN width |
| Gating | **Top-2 softmax** (Switch-style renormalize — `moe.py:45–46`) | có sẵn |
| Auxiliary loss | Switch formula, **coef 0.01** (`moe.py:48–53`) | có sẵn |
| Router | `Linear(768 → E, bias=False)` — logits **toàn bộ E experts** (`moe.py:34`) | có sẵn |
| **Router precision** | **bf16** (autocast — router chạy trong compute graph) | ghi nhận |
| **Capacity factor / token dropping** | **KHÔNG CÓ trong code** (`moe.py:56–62` — tất cả token được xử lý bởi 2 experts chọn) | **GIỮ** (không thêm token dropping — ghi rõ trong report) |
| **Router init** | hiện: `normal(0.02)` (qua `_init_weights` `model.py:32–38`) | **ĐỀ XUẤT: init gần uniform** (giảm risk routing collapse sớm) — **chờ phê duyệt** |

**Parameter counts (tính chính xác — verify bằng `count_params()` khi implementation được phép):**

| Config | Total | Active/token |
|---|---|---|
| Dense 129M (baseline) | 128,994,048 | 128,994,048 |
| MoE-4 12L/eI1536 | **213,965,568 (213.97M)** | **129,030,912 (129.03M)** |
| MoE-8 12L/eI1536 | **383,871,744 (383.87M)** | **129,067,776 (129.07M)** |

*(Phân biệt config cũ 8L/eI1024 — README/pilot: MoE-4 113.28M/56.66M; MoE-8 188.81M/56.69M — KHÔNG trộn lẫn.)*

### 1.2. Metrics cần thêm (chưa implement)

| Metric | Định nghĩa | Vị trí |
|---|---|---|
| **Routing entropy** | `−Σ p_i log p_i` trên router probs (mean over tokens) — collapse → entropy → 0 | `moe.py` (buffer mới) |
| **Load imbalance** | `max(utilization) − min(utilization)` (utilization = `moe.py:71–74`) | `moe.py` |
| **Expert utilization per layer** | hiện chỉ block[0] (`train.py:259`) → **mọi layer** | `train.py` |
| Aux loss | có sẵn (log mỗi 100 steps — `train.py:197`) | |

### 1.3. Performance risk (bắt buộc benchmark trước khi train)

- **Dispatch = Python per-expert loop** (`moe.py:56–62`) — không có grouped GEMM / fused kernel → **có thể chậm đáng kể** trên hardware này.
- **MoE-8 VRAM (EST):** fixed **6.14GB** (383.87M × 4B × 4 tensors) → **batch 8 ≈ 16.4GB (102% — OOM)**; **chỉ batch 4 ≈ 11.2GB (70%) an toàn**; batch 6 ≈ 13.8GB (86%) borderline.
- **MoE-8 communication: all-reduce trên TOÀN BỘ 383.87M params = 3× Dense — GIẢ ĐỊNH CẦN PROFILING, không phải số đo.**
- **MoE-8 throughput: EST 10–12k tok/s** (active compute ≈ Dense 129M + dispatch loop overhead + 3× communication) — **không phải số đo**.
- **Thời gian MoE-8 (EST):** 2.58B tokens ≈ **2.7–3.3 ngày — KHÔNG fit 1 ngày** → **MoE-8 = conditional** (budget 0.75B, batch 4, chỉ nếu MoE-4 xong + VRAM benchmark pass + còn ≥24h).

### 1.4. Fair comparison design

| Biến kiểm soát | Giá trị |
|---|---|
| Dataset | cùng mixture (chốt sau D2) |
| Tokenizer | cùng (decision D2) |
| Sequence length | 1024 |
| Token budget | **cùng budget** (Dense 2.58B vs MoE-4 1.5B nếu time-constrained — **report honestly: budget khác**; extend MoE-4 nếu time cho phép) |
| Optimizer/schedule | cùng (mục 4 `PRETRAINING_STRATEGY.md`) |
| Report | **total params vs active params riêng**; **quality (val loss/PPL) và throughput so sánh riêng** — không trộn |

**KHÔNG tuyên bố MoE nhanh hơn Dense nếu benchmark không chứng minh** (routing/dispatch/communication có thể đắt trên hardware này).

### 1.5. Experiment order

1. **MoE-4 benchmark** (D8 đầu): 50 warmup + 100 measured, batch 8 → throughput + VRAM + dispatch overhead vs Dense.
2. **MoE-4 training** (D8–D9): budget 1.5B (≈1.3 ngày ở ~13k tok/s — EST) + eval.
3. **MoE-8 benchmark** (D10 đầu, nếu conditional pass): batch 4 → VRAM + throughput.
4. **MoE-8 training** (D10, conditional): budget 0.75B.

## 2. Long-context research plan

### 2.1. Baseline & methods

- **Baseline context: 1024** (training seq_len).
- **Experiments: 1024 (baseline) → 2048 (2×) → 4096 (4×, nếu feasible).**
- **2 methods đã implement sẵn** (`rope.py`):
  - **Base frequency scaling** (32–35): `theta' = theta × ext_factor` (config `rope_ext_factor`).
  - **Position interpolation (PI)** (50–51): `positions / ext_factor` (config `rope_interpolation`).
- **Zero-shot eval TRƯỚC** khi quyết định có cần extension training/fine-tuning không (đề tài là pretraining — extension training chỉ đề xuất nếu zero-shot fail nặng; không mặc định).

### 2.2. KV cache memory (tính: layers × 2 × L × batch × n_kv_heads × head_dim × bytes)

12L × 2 × L × 1 × 4 × 64 × 2B (bf16) = **12,288 B/token** (batch 1):

| Context L | KV cache |
|---|---|
| 128 | 1.57MB |
| 512 | 6.29MB |
| 1024 | 12.58MB |
| 2048 | 25.17MB |
| 4096 | 50.33MB |

**Kèm đo peak VRAM THỰC trong prefill** (cache + attention activations + model) — không chỉ số tính. Prefill 4096 tokens: attention O(L²) — expect peak VRAM prefill 4096 ≈ 1.5–3GB thêm (EST — đo thực).

### 2.3. NIAH (mở rộng `niah.py`)

| Biến | Giá trị |
|---|---|
| Context length | 1024, 2048, 4096 |
| Needle depth | 10%, 25%, 50%, 75%, 90% (có sẵn) |
| **Needle length** | **4 / 8 / 16 tokens** (mới — hiện 1 length cố định ~10 tokens) |
| **Cache** | **ON và OFF** (mới — hiện luôn ON) |
| **TTFT / TPOT** | mới (script `infer_bench.py`) |
| VRAM | peak prefill + decode |
| Metric | exact match code (có sẵn) |

**Không assume context extension hoạt động chỉ vì tensor nhận input dài** — phải eval (PPL per context + NIAH accuracy matrix).

## 3. Quantization research plan

### 3.1. Scope & distinctions

| Loại | Mô tả | Trạng thái |
|---|---|---|
| BF16 baseline | hiện tại | ✅ |
| **INT8 weight-only** | quantize weights, compute dequant → fp16/bf16 | ❌ NOT IMPLEMENTED — module mới `src/quant/` |
| **INT8 W+A** | weights + activations quantized | ❌ NOT IMPLEMENTED |
| **Fake quantization** | simulate quantization error (PyTorch, compute fp32) | ❌ — **label rõ "không phải GPU acceleration"** |
| **Real low-precision kernel** | INT8/FP8 kernel chạy trên GPU | ❌ — **phân biệt rõ** |
| **FP8** | **CHỈ nếu ROCm 10.2/gfx1200 thật sự support** | ❌ **SUPPORT CHƯA VERIFY — NEEDS EXECUTION** (kiểm tra `torch.float8` + ROCm kernel trong container) |

**KHÔNG claim GPU acceleration nếu chỉ fake quantization hoặc CPU fallback.**

### 3.2. Metrics (mỗi config: BF16 baseline / INT8 weight-only / INT8 W+A / FP8 nếu available)

- **WikiText-2 PPL trước/sau** (reference benchmark — so sánh cross-paper; caveat: không độc lập với WT103 domain).
- Validation loss (TS val + WT103 val).
- **Generation tokens/s, TTFT, TPOT** (`infer_bench.py`).
- **VRAM** (model + KV cache).
- **Numerical stability** (max abs error logits trước/sau; output quality — manual check 5 samples).

### 3.3. Fallback (nếu FP8 unavailable)

1. **Document limitation** (FP8 không support trên gfx1200/ROCm 10.2 — ghi rõ trong report).
2. **Chạy INT8 experiment** (weight-only + W+A — nếu kernel support; nếu không, fake-quant study).
3. **Optional: software fake-quantization** — numerical study, **label rõ "không phải GPU acceleration"**.

## 4. Issues / UNRESOLVED

1. **MoE throughput (4 & 8): EST** — benchmark D8/D10.
2. **MoE-8 communication cost: GIẢ ĐỊNH** — profiling.
3. **FP8 support: chưa verify** — NEEDS EXECUTION.
4. **INT8 kernel support trên ROCm 10.2: chưa verify** — NEEDS EXECUTION.
5. **Prefill peak VRAM 4096: EST** — đo thực D7/D10.
6. **Router init uniform: đề xuất — chờ phê duyệt.**
