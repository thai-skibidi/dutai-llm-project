# FINAL AGENT SUMMARY

Ngày: 2026-11-22. Trạng thái: **PLAN ONLY — chưa implement, chưa chạy, chưa download.**
Executive summary tiếng Việt cho chủ dự án. **Không claim không có bằng chứng** — mọi số liệu label ĐO/EST/GIẢ ĐỊNH.

---

## 1. Trạng thái repository thực tế (audit verify)

**Đã có và hoạt động (verify code + log + runtime test):**
- **Kiến trúc model đầy đủ** (tự build bằng PyTorch): decoder-only, causal GQA attention (12Q/4KV), RMSNorm, RoPE (+ base-frequency scaling + position interpolation — cả 2 methods long-context), SwiGLU, tied embeddings, gradient checkpointing. `src/model/` — chi tiết trong `PROJECT_SOURCE_CODE_MAP.md`.
- **MoE** (router + top-2 softmax + Switch aux loss + utilization) — `src/model/moe.py`. ⚠ Dispatch = Python loop (performance risk — benchmark trước).
- **KV cache** (pre-allocated — docstring nói "dynamic" nhưng code pre-alloc) + **inference engine** (cache on/off, greedy/temp/top-k/top-p, EOS).
- **Training loop** (single-GPU + DDP, AdamW, warmup+cosine, clip, grad accumulation, bf16 autocast, checkpoint/resume cơ bản, JSONL+TensorBoard).
- **Tokenizer BPE 32,768** (byte-level, tự train trên TinyStories — verify vocab).
- **Data pipeline** (ingest + dedup sha1 + split 99/1 + tokenize uint32) — TinyStories: **1,781,213 train + 17,992 val docs; 387,626,502 / 3,886,630 tokens (ĐO)**.
- **Evaluation**: WikiText-2 PPL (genuine, verify nội dung) + NIAH (cơ bản) + pilot (smoke/warmup/bench/soak).
- **8 unit test files, 41 test functions, 8/8 PASSED** (đã chạy trước đó).
- **Benchmarks chính thức (ĐO):** single-GPU 12,313.18 tok/s (75.5M, bf16); **DDP 300-step: 25,068.984 tok/s global (12,534.492/GPU), step 0.640528s, VRAM host 7.195/7.201GB, util 59.96%, ok=true**. DDP stability 30 phút (2,597 steps) PASS.
- **Verify runtime (audit này):** DDP `init_sync=True` default → params broadcast rank 0 (test gloo 2-rank, seed khác nhau → identical=True); DistributedSampler `drop_last=True` → **zero overlap** (test: 50/50, union=100/100); param count công thức khớp chính xác 75,510,528.

**Chưa có (NOT IMPLEMENTED — cần code mới):**
- Data mixing (weighted sampler per-dataset).
- Early stopping.
- Signal handling (SIGINT/SIGTERM graceful shutdown).
- Checkpoint robust (atomic write, retention, RNG per-rank, full state).
- TTFT/TPOT profiling.
- INT8/FP8 quantization (FP8 support trên gfx1200/ROCm 10.2 **chưa verify**).
- Routing entropy / load imbalance metrics (MoE).
- WikiText-103 pipeline (dataset **chưa có trên máy**).
- QK-Norm — **quyết định: không thêm** (không bằng chứng cần).

**Bugs/deficiencies (phân loại sau verify):**
- `train.py:91` `set_seed(42+rank)`: **KHÔNG PHẢI BUG** (init_sync verify) — design hygiene minor, fix optional.
- Resume không restore RNG/sampler/tokens; checkpoint không atomic/retention; không signal handling; không early stopping; không data mixing; LR off-by-one nhỏ; tokenize chunk-boundary artifact; sliding window không có doc boundary (thiết kế — có phương án EOS/separator).

## 2. Decisions cần owner approve (approval gates)

| Gate | Scope | Trạng thái |
|---|---|---|
| **#1** | Tạo 8 file Markdown (report này) | **ĐÃ APPROVE — đang thực hiện** |
| #2 | Download WikiText-103 (ghi version/license/source) + tokenizer decision (retrain chỉ nếu metrics chứng minh) | Chờ |
| #3 | Code fixes (checkpoint + signals + mixing + MoE metrics + NIAH/TTFT-TPOT scripts) + batch size matrix (GPU ~4h, LLM server dừng) | Chờ |
| #4 | **Training Dense 129M — 3 ngày** (2.58B tokens = Chinchilla reference; GPU trống 3 ngày) | Chờ |
| #5 | MoE-4 (2 ngày, budget 1.5B — time-constrained) | Chờ |
| #6 (conditional) | MoE-8 (budget 0.75B, batch 4 — chỉ nếu MoE-4 xong + VRAM pass + còn ≥24h) | Chờ |
| #7 | Evaluation D7 (Dense full) + D10 (long-context + quantization) | Chờ |

**Không tự động chuyển gate.** Mỗi gate cần approval riêng.

## 3. Code locations chính (xem `PROJECT_SOURCE_CODE_MAP.md` đầy đủ)

| Module | Vị trí |
|---|---|
| Model | `src/model/model.py:19–86` (tied weights 27–28; grad ckpt 43–53) |
| Attention GQA | `src/model/attention.py:23–77` (GQA 60–62; causal mask 67–72) |
| RoPE + long-context | `src/model/rope.py:21–57` (base scaling 32–35; PI 50–51) |
| MoE | `src/model/moe.py:25–74` (dispatch loop 56–62) |
| KV cache | `src/kv_cache.py:15–45` (pre-allocated 25–26) |
| Inference | `src/generate.py:18–84` |
| Training | `src/train.py:76–303` (DDP 46–55; ckpt 272–285; resume 137–144) |
| LR scheduler | `src/config.py:100–106` |
| Param counting | `src/config.py:39–60` |
| Tokenizer | `src/tokenizer/train_tokenizer.py:25–39` + `data/tokenizer/tokenizer.json` |
| Dataset | `src/data/dataset.py:14–41` |
| PPL / NIAH | `src/eval/ppl.py:32–62` / `src/eval/niah.py:51–115` |

## 4. Số liệu chính (label rõ)

**ĐO (thực tế):**
- 75.5M: 75,510,528 params · 12,313.18 tok/s (single-GPU) · 25,068.984 tok/s (DDP, 300 steps, ok=true) · VRAM host 7.195/7.201GB · 387,626,502 / 3,886,630 tokens (TinyStories) · 568GB disk free · 14Gi RAM.
- DDP stability 30 phút: 2,597 steps, loss 8.92→2.12, val 2.5229 (ppl 12.46), resume 20 steps PASS.

**EST (ước tính — chưa phải số đo):**
- 129M: **128,994,048 params** (tính tay, khớp công thức `count_params()` — verify bằng model instance khi implementation được phép) · throughput **~14,670 tok/s** (cons 13,500 / opt 15,500) · VRAM batch 8 ≈ 12.3GB (77%), batch 4 ≈ 7.2GB (45%).
- MoE-4: 213,965,568 / 129,030,912 active · MoE-8: 383,871,744 / 129,067,776 active (tính tay — verify khi implementation).
- Budget 2.58B (Chinchilla reference) = TS 1.806B (4.66 epoch) + WT103 774M → **lặp WT103 ≈ 4.66–6.05×** (T ≈ 128M–166M — sensitivity EST).
- Thời gian: 2.04d (exp) / 2.22d (cons) / 1.93d (opt) cho 2.58B.

**GIẢ ĐỊNH (cần profiling/verify):**
- MoE-8 communication 3× Dense (all-reduce trên 383.87M params) — **cần profiling, không phải số đo**.
- MoE-8 throughput 10–12k tok/s — EST dựa trên giả định trên.
- BPE/word ratio WT103 1.0–1.3 — **sensitivity only** (tokenizer train trên TinyStories, fertility trên Wikipedia chưa biết) — **không dùng để chốt sampling trước tokenize thực tế**.
- FP8/INT8 kernel support trên gfx1200/ROCm 10.2 — **chưa verify**.

**UNVERIFIED (cần measurement):**
- T_wt103 (BPE tokens) — sau tokenize thực tế (D1–D2).
- Overlap 10-gram WT103-train vs WT2 val/test (WT2 & WT103 cùng nguồn Wikipedia — **WT2 không phải benchmark độc lập với WT103**).
- Mix ratio cuối (70/30 vs 80/20 vs capped) — chốt sau T_wt103.

## 5. Risks & estimated costs

| Risk | Cost/impact |
|---|---|
| GPU bị chiếm giữa training (3 lần trước) | Mất time; mitigation: checkpoint 30 phút + resume |
| Throughput 129M estimate sai | Schedule lệch; D3 calibrate |
| WT103 download lớn | D2 delay; fallback: Dense trước với TS-only |
| MoE dispatch loop chậm | MoE throughput thấp; benchmark trước |
| Overfitting WT103 (lặp 4.66–6.05×) | Val degrade; mix 80/20 hoặc capped |
| FP8/INT8 không support | Quantization fail; fallback: document + fake-quant |

**Chi phí training (EST):** Dense 2.58B ≈ 2.04d GPU (3 ngày với margin) · MoE-4 1.5B ≈ 1.3d · MoE-8 0.75B ≈ 1.1d (nếu chạy).

## 6. Không claim (rõ ràng)

- Không claim MoE nhanh hơn Dense (chưa benchmark).
- Không claim FP8/INT8 GPU acceleration (chưa verify kernel).
- Không claim WT2 độc lập với WT103 (cùng nguồn Wikipedia).
- Không claim throughput 129M là số đo (EST — cần D3 calibrate).
- Không claim T_wt103 (chưa tokenize).
- Không claim resume bit-exact (RNG/sampler không restore trong code hiện tại).
