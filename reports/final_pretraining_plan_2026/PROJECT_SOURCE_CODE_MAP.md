# PROJECT SOURCE CODE MAP

Ngày: 2026-11-22. Trạng thái: **AUDIT — PLAN ONLY** (không code, không benchmark, không training).
Mục đích: cho sinh viên biết chính xác **đâu là đâu** trong codebase — file, dòng, class/function, trạng thái — để kiểm tra và hiểu implementation, kể khi phần lớn code do AI agent viết.

**Quy ước label:**
- ✅ **IMPLEMENTED + VERIFY** — đã đọc code và xác nhận function thực hiện (không suy luận từ tên file).
- ⚠ **PARTIAL / CAVEAT** — có nhưng thiếu metric hoặc thiết kế ≠ docstring.
- ❌ **NOT IMPLEMENTED** — không tồn tại trong codebase (kèm vị trí đề xuất thêm).
- Số liệu: **ĐO** = đã đo thực tế (log/benchmark); **EST** = ước tính; **GIẢ ĐỊNH** = cần profiling/verify.

---

## 1. Bảng map đầy đủ

| Requirement | File | Lines | Class/function | Trạng thái |
|---|---|---|---|---|
| Decoder-only model | `src/model/model.py` | 19–59 | `MiniLLM.__init__` (19–30), `forward` (40–59) | ✅ embed (23), blocks (24), final RMSNorm (25), lm_head no-bias (26), **tied weights (27–28)**, init normal(0.02) (32–38), gradient checkpointing hook (43–53, `use_reentrant=False`) |
| RMSNorm | `src/model/rmsnorm.py` | 14–22 | `RMSNorm` | ✅ compute fp32 → cast về dtype input; weight only (no bias) |
| RoPE | `src/model/rope.py` | 21–57 | `RoPE` | ✅ rotation [x1,x2]→[x1·cos−x2·sin, x2·cos+x1·sin] (55–57); **base-frequency scaling** (32–35, `theta × ext_factor`); **position interpolation** (50–51, `positions / ext_factor`) — cả 2 methods long-context đã implement |
| GQA attention | `src/model/attention.py` | 23–77 | `CausalAttention` | ✅ Q/K/V/O proj no-bias (30–33); GQA `repeat_interleave(n_rep=3)` (60–62); RoPE trên Q+K (53–55); KV cache hook (57–58) |
| Causal masking | `src/model/attention.py` | 67–72 | absolute-position aware (`qi` vs `kj`) | ✅ hoạt động đúng cả khi có KV cache (start_pos) |
| **QK-Norm** | — | — | — | ❌ **NOT IMPLEMENTED** (attention.py không có; ModelConfig không có field). **Quyết định: KHÔNG thêm** — không bằng chứng cần cho model 129M; thêm = thay đổi kiến trúc + checkpoint không tương thích. Nếu sau này cần: thêm 2 RMSNorm (768-dim) trước `q_proj`/`k_proj` tại `attention.py:49–51` |
| SwiGLU FFN | `src/model/ffn.py` | 15–23 | `SwiGLU` | ✅ `down(silu(gate(x)) × up(x))`, 3 Linear no-bias; params = 3×D×I |
| Decoder block | `src/model/block.py` | 17–37 | `DecoderBlock` | ✅ pre-norm: `x + Attn(RMSNorm(x))`; `x + FFN(RMSNorm(x))`; dense hoặc MoE theo config (24–27) |
| MoE router | `src/model/moe.py` | 34 | `nn.Linear(d_model → n_experts, bias=False)` | ✅ tính logits **toàn bộ E experts** (không chỉ top-2) |
| MoE top-2 + softmax gate | `src/model/moe.py` | 45–46 | `torch.topk` + `softmax(topk_vals)` (Switch-style renormalize) | ✅ gate sum = 1 trên 2 experts chọn |
| MoE auxiliary loss | `src/model/moe.py` | 48–53 | Switch formula: `coef × E × (Σ f_i·P_i)²` | ✅ `f` = fraction tokens (đếm multiplicity, sum = top_k); `P` = mean router prob |
| MoE expert dispatch | `src/model/moe.py` | 56–62 | **Python per-expert loop** + `index_add_` | ⚠ **có thể chậm** (loop Python, không có grouped GEMM) — **phải benchmark trước khi train dài** |
| MoE expert metrics | `src/model/moe.py` | 71–74 | `utilization()` (buffer `expert_token_counts`, `total_routed_tokens` 36–37) | ⚠ **chỉ utilization**; **routing entropy / load imbalance (max−min): NOT IMPLEMENTED**; `train.py:259` chỉ log **block[0]** |
| Tokenizer training | `src/tokenizer/train_tokenizer.py` | 25–39 | `train()` — BPE via `tokenizers` (Rust), **byte-level pre-tokenizer** (27), ByteLevel decoder (28), `min_frequency=2` (32), 4 special tokens (22) | ✅ **tự train từ scratch** (không phải pretrained tokenizer ngoài) |
| Tokenizer artifact | `data/tokenizer/tokenizer.json` | — | — | ✅ **verify: vocab = 32,768**; special `<unk>=0, <bos>=1, <eos>=2, <pad>=3`; train trên **TinyStories only** |
| Tokenization pipeline | `src/data/tokenize_corpus.py` | 19–43 | stream chunk 1M chars → `uint32` .bin + `.meta.json` (token count) | ⚠ word cắt tại **chunk boundary** bị tách (artifact nhỏ, ghi nhận) |
| Corpus ingest | `src/data/ingest_local.py` | 150–225 | `normalize` (39–43), dedup **sha1 exact-match** (187–190), split `val_frac=0.01 seed=42` (197–200), manifest (209–221) | ✅ |
| Dataset loader | `src/data/dataset.py` | 14–28 | `MMapTextDataset` — uint32 memmap, block = `seq_len+1` fixed, **sliding window, KHÔNG có document boundary** | ✅ (⚠ boundary — xem `DATASET_AND_TOKENIZER_PLAN.md`) |
| DataLoader | `src/data/dataset.py` | 31–41 | `make_dataloader` — `num_workers=2`, `pin_memory=True`, `drop_last=True`, generator seeded | ✅ |
| **Data mixing** | — | — | — | ❌ **NOT IMPLEMENTED** (chỉ 1 `train.bin`). Vị trí đề xuất: module mới `src/data/mixture.py` (weighted per-epoch block list + DistributedSampler shard + per-dataset token tracking) |
| Training entry | `src/train.py` | 76–303 | `main()` | ✅ |
| DDP init | `src/train.py` | 46–55, 121–124 | `setup_ddp()`; `DistributedDataParallel(model, device_ids=[local_idx])` | ✅ `device_ids` = int local index (bug cũ đã fix); **`init_sync=True` default → params broadcast rank 0** (verify runtime test) |
| DistributedSampler | `src/train.py` | 98–105 | `DistributedSampler(..., shuffle=True, seed=42, drop_last=True)` | ✅ **verify: zero overlap giữa ranks** (test: 50/50, union=100/100) |
| Optimizer | `src/train.py` | 129–134 | `AdamW(lr, betas=(β1,β2), weight_decay)` | ✅ |
| LR scheduler | `src/config.py` | 100–106 | `lr_at()` — linear warmup + cosine → `min_lr`, progress clamped [0,1] | ✅ resume không reset LR (deterministic from step). ⚠ off-by-one nhỏ: `lr_at(step)` áp dụng **sau** `opt.step()` (`train.py:223–224`) — LR của step N dùng cho step N+1 |
| Gradient accumulation | `src/train.py` | 191–211 | micro-batch loop, `loss / grad_accum_steps` | ✅ |
| Mixed precision | `src/train.py` | 162–164, 195–211 | `torch.autocast("cuda", bf16/fp16)`; `GradScaler` chỉ cho fp16 | ✅ **autocast bf16 ≠ model bf16**: params + grads giữ **fp32**, chỉ compute cast bf16 |
| Gradient checkpointing | `src/model/model.py` | 43–53 | `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`; chỉ khi `training && kv_cache is None && not track_stats` | ✅ |
| Gradient clipping | `src/train.py` | 215 | `clip_grad_norm_(1.0)` | ✅ |
| Logging | `src/train.py` | 232–260 | JSONL + TensorBoard mỗi `log_interval`; MoE utilization (block[0] only) 258–260 | ✅ |
| Validation | `src/model/model.py` | 62–86 | `compute_val_loss()` — mean CE batch-weighted, `@no_grad`, `eval()`, bf16/fp32 | ✅ |
| **Early stopping** | — | — | — | ❌ **NOT IMPLEMENTED**. Vị trí đề xuất: `src/train.py` sau validation block (263–269) — controller với min_delta/patience/min-budget (thiết kế trong `PRETRAINING_STRATEGY.md`) |
| Checkpoint save | `src/train.py` | 272–285 | rank-0 only, `torch.save` trực tiếp | ⚠ **không atomic write, không retention/rotation, không validate** (thiết kế đầy đủ trong `CHECKPOINT_AND_RECOVERY_PLAN.md`) |
| Checkpoint load/resume | `src/train.py` | 137–144 | chỉ restore **model + optimizer + step** | ⚠ RNG state được save (281) **nhưng không restore**; không sampler state, không tokens_processed, không mixture state |
| **Signal handling (SIGINT/SIGTERM)** | — | — | — | ❌ **NOT IMPLEMENTED** (Ctrl+C/docker stop mất tiến trình). Vị trí đề xuất: `src/train.py` — signal handler đặt flag → loop dừng sau step hiện tại → save → flush → destroy process group |
| KV Cache | `src/kv_cache.py` | 15–45 | `KVCache` — **PRE-ALLOCATED** `(B, H, max_len, D)` (25–26); `update()` append + overflow check (30–38); `reset()` chỉ pos (40–41) | ⚠ **thiết kế ≠ docstring** (docstring nói "dynamic tensor" nhưng code pre-allocate). Giữ pre-allocation làm primary (deterministic memory, không reallocation cost); optional: dynamic variant cho comparison experiment |
| Autoregressive generation | `src/generate.py` | 18–84 | `InferenceEngine.generate()` — cache on/off (57–79), greedy/temperature/top-k/top-p (26–43), EOS stop (72–73) | ✅ |
| **TTFT/TPOT profiling** | — | — | — | ❌ **NOT IMPLEMENTED** (không có timing measurement nào trong codebase). Vị trí đề xuất: script mới `src/eval/infer_bench.py` (prefill timing = TTFT; per-token decode timing = TPOT; VRAM peak prefill/decode) |
| WikiText-2 PPL | `src/eval/ppl.py` | 32–62 | `compute_ppl()` — sliding window 1024, no overlap, `PPL = exp(min(mean_loss, 20))` | ✅ |
| NIAH | `src/eval/niah.py` | 51–115 | depths 0.1–0.9, exact match code, seeded haystack | ⚠ **1 needle length cố định (~10 tokens), luôn `use_cache=True`** — cần mở rộng: nhiều needle lengths (4/8/16), cache on/off, TTFT/TPOT |
| Pilot (smoke/warmup/benchmark/soak) | `src/pilot.py` | 1–330 | `one_step()` (238–263), benchmark mode (294–330) | ✅ nguồn của single-GPU baseline 12,313.18 tok/s |
| **INT8 quantization** | — | — | — | ❌ **NOT IMPLEMENTED**. Vị trí đề xuất: module mới `src/quant/` (weight-only + W+A; phân biệt fake-quant vs real kernel) |
| **FP8** | — | — | — | ❌ **NOT IMPLEMENTED** + **support trên gfx1200/ROCm 10.2 CHƯA VERIFY** — NEEDS EXECUTION (kiểm tra `torch.float8` + ROCm kernel trong container). **Không claim GPU acceleration** trước khi verify |
| Unit tests | `tests/test_*.py` (8 files) | — | 41 test functions: attention 6, ffn 3, generate 3, kv_cache 5, model 8, moe 7, rmsnorm 3, rope 6 | ✅ 8/8 files PASSED (đã chạy trước đó) |
| Config | `src/config.py` | 11–121 | `ModelConfig` (11–60, gồm `count_params()` 39–60), `TrainConfig` (63–97), `load_config` (109–115), `save_config` (118–120) | ✅ `count_params()` **verify: cho ra 75,510,528 — khớp chính xác** số đã báo cáo cho 75.5M |
| Scripts | `scripts/` | — | `run_pilot.sh`, `run_train.sh`, `run_train_ddp.sh`, `run_ddp_bench.sh`, `run_ddp_stability.sh`, `ddp_check.py`, `ddp_smoke.py`, `ddp_stability.py`, `ddp_bench.py`, `gpu_check.py`, `tokenize.sh`, `train_tokenizer.sh`, `build_corpus.sh`, `check_data.sh`, `make_pilot_report.py`, `make_stability_summary.py` | ✅ (ddp_bench.py + ddp_stability.py đã fix 2 bug logging/timing 2026-11-22 — xem `DDP_FINAL_AUDIT_REPORT.md`) |

---

## 2. Giải thích tiếng Việt từng module chính

- **`src/model/model.py` — `MiniLLM`**: toàn bộ model decoder-only. Input token ids → embedding (32,768 × 768) → 8 (hoặc 12) `DecoderBlock` → RMSNorm cuối → LM head (tied với embedding — cùng 1 ma trận weight, tiết kiệm 25.17M params). Trả về `(logits (B,S,V), aux_loss)`. `compute_val_loss()` chạy validation: mean cross-entropy trên dataloader, không gradient, mode eval.
- **`src/model/attention.py` — `CausalAttention`**: attention causal với GQA: 12 query heads chia sẻ 4 KV heads (mỗi KV head phục vụ 3 query heads). RoPE xoay Q và K theo position. Mask causal dùng **absolute position** (hỗ trợ KV cache: query tại position `start_pos+i` chỉ nhìn keys `j ≤ start_pos+i`).
- **`src/model/moe.py` — `MoELayer`**: thay FFN dense bằng N experts SwiGLU. Router (Linear 768→N, không bias) chấm điểm **tất cả** experts; mỗi token chọn top-2; gate = softmax trên 2 điểm chọn (Switch-style — tổng gate = 1). Auxiliary loss (Switch formula) penalize load imbalance. Dispatch: **loop Python** — mỗi expert chỉ nhận tokens được gán cho nó (`index_add_`). Buffer đếm tokens/expert cho utilization.
- **`src/kv_cache.py` — `KVCache`**: bộ nhớ K/V cho generation. **Pre-allocated** tensor `(B, H, max_len, D)` — toàn bộ max_len được reserve trước (không phải dynamic growing dù docstring ghi vậy). `update()` append K/V mới tại `pos`, trả về cache đầy đủ tới `pos`. Overflow check khi vượt `max_len`. `reset()` chỉ đặt `pos=0` (không zero-out — an toàn vì `update()` ghi đè).
- **`src/generate.py` — `InferenceEngine`**: autoregressive generation. 2 mode: `use_cache=True` (prefill prompt 1 lần, mỗi step decode chỉ tính K/V token mới) / `use_cache=False` (mỗi step tính lại attention toàn bộ — chậm, cho so sánh). Sampling: greedy, temperature, top-k, top-p. Dừng sớm khi gặp EOS.
- **`src/train.py`**: training loop (single-GPU hoặc DDP qua torchrun). AdamW + LR schedule (warmup + cosine) + gradient clipping + gradient accumulation + mixed precision (autocast bf16/fp16, fp32 master weights) + gradient checkpointing. Log JSONL + TensorBoard. Validation định kỳ. Checkpoint định kỳ (rank 0). Resume từ checkpoint (model + optimizer + step).
- **`src/data/dataset.py` — `MMapTextDataset`**: đọc `.bin` uint32 qua memory-map (không load toàn bộ vào RAM). Mỗi sample = block cố định `seq_len+1` tokens: input = `seq_len` đầu, target = `seq_len` cuối (shift 1). **Sliding window cố định — không có document boundary** (block có thể cắt ngang document; không bao giờ cắt ngang file — block nằm trong 1 `.bin`).
- **`src/tokenizer/train_tokenizer.py`**: train BPE byte-level (vocab 32,768, min_frequency=2, 4 special tokens) bằng thư viện `tokenizers` (Rust) trên corpus text. Lưu `tokenizer.json`.
- **`src/data/ingest_local.py`**: ingest raw data (parquet/jsonl/txt/zip/gz) → normalize (whitespace) → drop docs < 200 chars → dedup sha1 → split 99/1 (seed 42) → `train.txt`/`val.txt` + manifest.
- **`src/data/tokenize_corpus.py`**: tokenize text → `.bin` uint32 (chunk 1M chars) + `.meta.json` (token count).
- **`src/eval/ppl.py`**: WikiText-2 PPL — tokenize test file, sliding window 1024 (no overlap), mean CE → PPL = exp(loss).
- **`src/eval/niah.py`**: NIAH — build haystack từ corpus (seeded), insert needle (secret code) tại depth 10–90%, prompt hỏi code, generate (greedy, cache ON), exact match.
- **`src/pilot.py`**: benchmark tool — smoke (1 step), warmup (N steps), benchmark (50 warmup + N measured, per-step time + tokens/s + VRAM + RAM + GPU util), soak (T minutes, monitor OOM/NaN/drift).

---

## 3. Bugs & deficiencies (phân loại sau verify)

| # | Vấn đề | Vị trí | Phân loại | Bằng chứng |
|---|---|---|---|---|
| 1 | `set_seed(42 + rank)` — seed khác nhau mỗi rank | `train.py:91` | **KHÔNG PHẢI BUG (verify runtime)** — PyTorch 2.15 `init_sync=True` (default) → DDP broadcast params rank 0 khi wrap. Test: 2 process gloo, seed 42/43 → sau wrap `identical=True`. Còn lại: RNG state per-rank khác nhau — **không impact** (không dropout; DistributedSampler seed riêng; DataLoader generator riêng) → design hygiene minor, fix optional | runtime test gloo 2-rank |
| 2 | DistributedSampler overlap | `train.py:98–105` | **Không có overlap** với `drop_last=True` | test: 50/50, union=100/100 |
| 3 | Resume không restore RNG/sampler/tokens | `train.py:137–144` | ⚠ Deficiency — không bit-exact (RNG state save 281 nhưng không restore) | đọc code |
| 4 | Checkpoint không atomic/retention/validate | `train.py:272–285` | ⚠ Deficiency | đọc code |
| 5 | Không signal handling | — | ❌ Missing | đọc code |
| 6 | Không early stopping | — | ❌ Missing | đọc code |
| 7 | Không data mixing | — | ❌ Missing | đọc code |
| 8 | LR off-by-one nhỏ (LR step N dùng cho step N+1) | `train.py:223–224` | ⚠ Ghi nhận (không chặn) | đọc code |
| 9 | Tokenize chunk-boundary artifact (word tại boundary 1M chars bị tách) | `tokenize_corpus.py:31–39` | ⚠ Ghi nhận (artifact nhỏ) | đọc code |
| 10 | Sliding window không có document boundary | `dataset.py:14–28` | ⚠ Thiết kế có chủ đích — xem phương án EOS/separator trong `DATASET_AND_TOKENIZER_PLAN.md` | đọc code |
| 11 | MoE metrics: chỉ utilization, chỉ block[0] | `moe.py:71–74`, `train.py:259` | ⚠ Thiếu routing entropy / load imbalance / per-layer | đọc code |
| 12 | MoE dispatch = Python loop | `moe.py:56–62` | ⚠ Performance risk — benchmark trước khi train dài | đọc code |
| 13 | KV cache docstring ≠ code (nói "dynamic", code pre-allocate) | `kv_cache.py:1–9` vs 25–26 | ⚠ Ghi nhận — giữ pre-allocation làm primary | đọc code |

**UNRESOLVED — cần verify khi implementation được phép:**
- Param counts 129M/MoE-4/MoE-8 (tính tay, khớp công thức `count_params()`; verify bằng `count_params()` trên model instance — CPU).
- FP8 kernel support trên gfx1200/ROCm 10.2.
- Overlap 10-gram WikiText-103 train vs WikiText-2 val/test (sau khi có WT103).
- T_wt103 (BPE tokens) — sau tokenize thực tế.
