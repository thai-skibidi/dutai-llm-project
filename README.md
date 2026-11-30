# Mini LLM — Building, Optimizing & Aligning LLMs from Scratch

Đồ án: xây dựng, tối ưu và căn chỉnh mô hình ngôn ngữ lớn từ số 0.
Hướng A: so sánh **Dense vs MoE** (throughput & VRAM), **Long Context (RoPE scaling)**,
**KV Cache**, **INT8 quantization**, và **Needle-in-a-Haystack (NIAH) fine-tuning**
trên 2× AMD RX 9060 XT 16GB (ROCm / gfx1200).

> **Nguồn sự thật:** source code, config, training logs, checkpoint metadata, và result
> JSON. README này phản ánh trạng thái **đã xác minh** — không copy thông tin lỗi thời.
> Chi tiết: `docs/PROJECT_AUDIT.md` và `reports/main_report.md`.

## Trạng thái tổng quan

| Hạng mục | Trạng thái | Bằng chứng |
|---|---|---|
| Kiến trúc decoder-only (GQA, RoPE, SwiGLU, MoE) | ✅ Đã xác minh | `src/model/`, 174 test functions (26 files); pytest: 173 passed, 1 skipped (GPU self-skip) |
| Tokenizer tự xây (BPE 32K) | ✅ Đã xác minh (EN) | `src/tokenizer/`, round-trip EN lossless |
| Pretraining Dense 129M (1.57B tok full run; best ckpt 118k ≈ 1.45B) | ✅ Đã xác minh | `logs/dense_129m.jsonl`, val PPL 3.431 |
| Long Context 4096 (RoPE scaling ×2) | ✅ Đã xác minh | `logs/dense_129m_lc4096.jsonl`, val PPL 3.288, test PPL 3.480 |
| MoE-4 (Top-2, aux loss, không collapse) | ✅ Đã xác minh | `logs/moe4.jsonl`, val PPL 3.590 (best ckpt 86k ≈ 1.057B; run ended 92k = 73.6% plan) |
| INT8 weight-only (storage) | ✅ Đã xác minh | `reports/final_pretraining_plan_2026/QUANTIZATION_RESULTS.md`, 4.0× weight payload, PPL ≤0.023% (8192 test tok) |
| **KV Cache benchmark (GPU, final)** | ✅ **GPU đã chạy 2026-11-30** (2×2 matrix, 3 repeats) | `experiment_results/gpu/kv_cache/kv_cache_benchmark_20261130_080358.json` (1.18–8.78× end-to-end, 1.19–18.10× per-token; Manual > SDPA ở mọi L) |
| **KV Cache ON/OFF (CPU, exploratory — lịch sử)** | ✅ CPU đã chạy (1 lần đo) | `experiment_results/cpu/kv_cache/` (4.1–12.2× end-to-end, 12.9–48.3× per-token) |
| **Long Context benchmark (GPU, final)** | ✅ **GPU đã chạy 2026-11-30** (official profile, 32 samples) | `experiment_results/gpu/long_context/long_context_benchmark_20261130_081148.json` (PPL 3.2149→3.1645; prefill 0.0122→0.4326 s; VRAM 0.346→2.277 GB) |
| **Long Context (CPU, exploratory — lịch sử)** | ✅ CPU đã chạy | `experiment_results/cpu/long_context/` (sampled PPL 3.15–3.75, 4-window) |
| **INT8 LC4096 checkpoint** | ✅ **CPU đã chạy** | `checkpoints/dense_129m_lc4096_final_int8.pt` (4.0×, PPL +0.023%) |
| **Dense vs MoE (GPU, final)** | ✅ **GPU đã chạy 2026-11-30** (sequential, 3 repeats) | `experiment_results/gpu/dense_moe/dense_moe_benchmark_20261130_081237.json` (Dense 180.46 vs MoE 134.99 tok/s; PPL 3.8409 vs 4.0449, 4 windows; VRAM 0.346 vs 0.309 GB) |
| **Dense vs MoE (CPU, exploratory — lịch sử)** | ✅ CPU đã chạy | `experiment_results/cpu/dense_moe/` (sampled PPL 3.84 vs 4.05, +5.44%; per-expert util 25.21/25.25/24.80/24.73% training log) |
| **Needle-FT v2** | ✅ Đã xác minh | Track A 18/20 (90%), Track B 378/400 (94.5% sample-level), 17/20 (85% code-level); scoring = substring presence |
| **Needle-FT v2 Error Analysis** | ✅ **Hoàn thành** | 22/400 wrong — all digit-level near-misses; 3 codes; no "lost in middle" |
| Báo cáo khoa học | ✅ Draft v3 + PDF typeset | `reports/main_report.md` + `reports/main_report.pdf` (academic-style layout; IEEE two-column template không có trong môi trường — ghi rõ) + 10 figures |
| GPU benchmark runbook | ✅ | `docs/GPU_BENCHMARK_RUNBOOK.md` |

## Kiến trúc

Toàn bộ kiến trúc được tự lập trình bằng PyTorch `torch.nn.Module` (không dùng
`AutoModelForCausalLM` hay inference engine có sẵn):

| Module | File | Ghi chú |
|---|---|---|
| Tokenizer Byte-Level BPE 32K | `src/tokenizer/train_tokenizer.py` | tự huấn luyện, special tokens, decoder ByteLevel |
| RMSNorm | `src/model/rmsnorm.py` | tính trong fp32, cast về dtype input |
| RoPE | `src/model/rope.py` | + base-frequency scaling / position interpolation (mở rộng context 2–4x) |
| Causal GQA Attention | `src/model/attention.py` | 12 Q heads / 4 KV heads (n_rep=3), causal mask, KV cache hook, backend selectable: SDPA (default) / manual (reference) |
| SwiGLU FFN | `src/model/ffn.py` | dense FFN |
| MoE Layer | `src/model/moe.py` | router + top-2 softmax gating + auxiliary load balancing loss + expert utilization |
| Decoder Block | `src/model/block.py` | pre-norm, residual |
| Model | `src/model/model.py` | embedding + N blocks + final RMSNorm + LM head (tied weights) |
| KV Cache (dynamic) | `src/kv_cache.py` | tensor (B, H, max_len, D), update/reset/overflow check |
| Inference engine | `src/generate.py` | greedy/temperature/top-k/top-p, có & không có KV cache, EOS stop |
| Training loop | `src/train.py` | fp32/bf16/fp16, grad accumulation, warmup+cosine, clip, checkpoint/resume, DDP |

## Cấu hình model

| Model | d / L / Q / KV / head / inter | Tổng params | Active/token | max_context |
|---|---|---|---|---|
| **Dense 129M** | 768 / 12 / 12 / 4 / 64 / 3072 | 128,994,048 | 128,994,048 | 2048 |
| **Dense 129M LC4096** | 768 / 12 / 12 / 4 / 64 / 3072 | 128,994,048 | 128,994,048 | **4096** |
| MoE-4 | 768 / 8 / 12 / 4 / 64 / 1024×4exp | 113.28M | ~75.5M | 2048 |

## Môi trường

- Docker: `rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0`
- Container: `dutai-llm` (mount `/home/liltide/dutai-llm-project` → `/workspace`, `/dev/kfd` + `/dev/dri`, `--ipc=host --network=host --shm-size=8g`)
- PyTorch 2.15.0+rocm10.2.0, Python 3.12.3, 2× RX 9060 XT (cuda:0, cuda:1), 16 CPU threads, 16 GB DDR5

## Yêu cầu & cài đặt

**Python:** 3.12. **Dependencies:** `requirements.txt` (tokenizers, numpy,
pyarrow, PyYAML, pytest — pinned to the official container versions).

> ⚠️ **PyTorch:** không pin trong `requirements.txt` — build đúng phụ thuộc
> phần cứng. **Không cài nhầm bản CUDA trên máy AMD.**

**Cách 1 — Docker (khuyến nghị, môi trường đã chạy tất cả kết quả):**
```bash
docker pull rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0
# chạy container với flags như mục "Môi trường" ở trên
```

**Cách 2 — CPU-only (chạy unit tests, không cần GPU):**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest tests/ -q
```

**Cách 3 — AMD ROCm (thủ công, GPU):**
```bash
pip install torch --index-url https://download.pytorch.org/whl/rocm6.2  # điều chỉnh tag theo ROCm của bạn
pip install -r requirements.txt
```

**Giới hạn phần cứng/ROCm:** INT8 chỉ là storage-only trên gfx1200 (không có
INT8 GEMM kernel trong ROCm 10.2) — không có compute speedup; FP8 không có
kernel → chưa implement. Benchmark GPU dùng 1 GPU (device 0); không hỗ trợ
dual-GPU (xem `docs/GPU_BENCHMARK_RUNBOOK.md`).

## Pipeline dữ liệu

1. TinyStories (parquet) → `data/raw/`
2. `./scripts/check_data.sh` — kiểm tra file
3. `./scripts/build_corpus.sh` — ingest → `data/corpus/{train,val}.txt` (99/1, dedup sha1, manifest)
4. `python3 src/tokenizer/train_tokenizer.py --text data/corpus/train.txt --out data/tokenizer/tokenizer.json` — BPE 32K
5. `python3 src/data/tokenize_corpus.py` — pre-tokenize → `data/tokenized/{train,val,test}.bin`

**Dataset: TinyStories** (1.79M docs, 1.6B chars), processed for this project
(HF parquet → corpus → BPE tokenization).

## Model Weights

Model checkpoints **không được lưu trong repository Git này** (file `.pt` bị
`.gitignore` loại trừ). External hosting **chưa được cấu hình** — không có URL
tải chính thức; các checkpoint phải được lấy riêng (từ máy/backup gốc của
project) và đặt vào đúng đường dẫn sau:

| Checkpoint | Đường dẫn | Dùng cho |
|---|---|---|
| `dense_129m_best.pt` | `checkpoints/dense_129m_best.pt` | Dense vs MoE benchmark |
| `dense_129m_lc4096_final.pt` | `checkpoints/dense_129m_lc4096_final.pt` | KV-cache 2×2, long-context benchmark, inference demo |
| `moe4_best.pt` | `checkpoints/moe4_best.pt` | Dense vs MoE benchmark |
| `dense_129m_best_int8.pt` | `checkpoints/dense_129m_best_int8.pt` | INT8 (tạo lại được qua `src/quant/quantize.py`) |
| `dense_129m_lc4096_final_int8.pt` | `checkpoints/dense_129m_lc4096_final_int8.pt` | INT8 (tạo lại được qua `src/quant/quantize.py`) |
| `moe4_best_int8.pt` | `checkpoints/moe4_best_int8.pt` | INT8 (tạo lại được qua `src/quant/quantize.py`) |
| `needle_ft_v2.pt` | `experiments/07_needle_ft/runs/RETRAIN_20261129_120632/checkpoints/needle_ft_v2.pt` | NIAH v2 evaluation |

## Data and Provenance

- **TinyStories — dataset duy nhất trong corpus training chính thức:**
  dataset công khai `roneneldan/TinyStories` trên Hugging Face (4 parquet
  shards, 1.79M docs, 1.6B chars) — tải về `data/raw/` rồi chạy pipeline dữ
  liệu ở trên. Corpus được ghi nhận (`data/corpus/manifest.json`) chỉ chứa
  nguồn TinyStories; mix 70/30 với dataset thứ hai (WikiText-103) đã được lên
  kế hoạch nhưng **không áp dụng cho run chính thức** (xem
  `reports/final_pretraining_plan_2026/DATASET_SPLIT_AND_MIXING_DECISION.md`).
  Pipeline ingest (`src/data/ingest_local.py`) là dataset-agnostic (hỗ trợ HF
  parquet, jsonl, txt, zip, gz) — đây là khả năng của pipeline, **không phải
  bằng chứng** các dataset khác đã được dùng. Raw corpus và các file sinh ra
  (`data/raw/`, `data/corpus/`, `data/tokenized/`) **bị loại khỏi Git** và
  phải được tải lại hoặc tái tạo qua `scripts/`.
- **SFT data:** `data/sft/sft_train.bin` (76,950 tokens, 150 samples, seq 512) —
  data do chính project tạo (project-generated), kèm meta file.
- **NIAH data:** sinh tự động bởi `experiments/07_needle_ft/scripts/generate_needle_data.py`
  (synthetic, seeded — xem `metadata_v2.json`), kèm test/val data trong
  `experiments/07_needle_ft/runs/RETRAIN_20261129_120632/data/`.

## Chạy

> **Ghi chú về tái lập:** các lệnh benchmark bên dưới **bắt đầu một experiment
> mới** (kết quả được ghi vào file timestamped mới — không ghi đè kết quả cũ).
> Để **xem lại kết quả đã chạy** (không chạy lại), đọc trực tiếp các file
> JSON/CSV/LOG trong `experiment_results/` (đường dẫn ở bảng "Kết quả đã xác
> minh"). Lệnh `python3 src/generate.py ...` chạy inference một lần (không
> tạo kết quả benchmark).

```bash
# Unit tests (CPU) — canonical: pytest (173 passed, 1 skipped GPU self-skip)
docker exec dutai-llm bash -c "cd /workspace && python3 -m pytest tests/ -q"

# Unit tests (CPU) — script mode (cùng 174 test functions)
docker exec dutai-llm bash -c "cd /workspace && for t in tests/test_*.py; do python3 \$t; done"

# Core correctness (tokenizer EN, GQA, RoPE, MoE, KV cache equivalence)
docker exec dutai-llm bash -c "cd /workspace && python3 tests/test_core_correctness.py"

# KV Cache ON/OFF benchmark (CPU)
docker exec dutai-llm bash -c "cd /workspace && python3 src/eval/bench_kv_cache.py --device cpu --lengths 128 512 1024 2048 --max-new 8 --repeats 1"

# KV Cache 2x2 benchmark (GPU — lệnh đã chạy 2026-11-30; kết quả: experiment_results/gpu/kv_cache/kv_cache_benchmark_20261130_080358.*)
docker exec dutai-llm bash -c "cd /workspace && python3 src/eval/bench_kv_cache.py --device cuda --lengths 128 512 1024 2048 --max-new 16 --repeats 3 --backends manual sdpa --out experiment_results/gpu/kv_cache"

# Long Context benchmark (GPU — lệnh đã chạy 2026-11-30, official profile; kết quả: experiment_results/gpu/long_context/long_context_benchmark_20261130_081148.*)
docker exec dutai-llm bash -c "cd /workspace && python3 src/eval/bench_long_context.py --device cuda --lengths 512 1024 2048 4096 --max-new 16 --repeats 3 --profile official --out experiment_results/gpu/long_context"

# Dense vs MoE benchmark (GPU — lệnh đã chạy 2026-11-30; kết quả: experiment_results/gpu/dense_moe/dense_moe_benchmark_20261130_081237.*)
docker exec dutai-llm bash -c "cd /workspace && python3 src/eval/bench_dense_moe.py --device cuda --max-new 16 --repeats 3 --ppl-samples 4 --seq-len 512 --out experiment_results/gpu/dense_moe"

# INT8 quantize LC4096 checkpoint (CPU)
docker exec dutai-llm bash -c "cd /workspace && python3 src/quant/quantize.py --ckpt checkpoints/dense_129m_lc4096_final.pt --out checkpoints/dense_129m_lc4096_final_int8.pt"

# Inference (demo một lệnh)
docker exec dutai-llm bash -c "cd /workspace && python3 src/generate.py --ckpt checkpoints/dense_129m_lc4096_final.pt --prompt 'Once upon a time'"
```

## Kết quả đã xác minh

| Metric | Giá trị | Nguồn |
|---|---|---|
| Dense 129M val PPL | 3.431 | `logs/dense_129m.jsonl` |
| LC4096 val PPL | 3.288 | `logs/dense_129m_lc4096.jsonl` |
| LC4096 test PPL (TinyStories) | 3.480 | `logs/ppl_dense_129m_lc4096_final.txt` |
| MoE-4 val PPL | 3.590 | `logs/moe4.jsonl` |
| INT8 weight payload compression | 4.0× (weight bytes, not file size) | `QUANTIZATION_RESULTS.md` |
| INT8 PPL degradation | ≤0.023% (on 8192 test tokens) | `QUANTIZATION_RESULTS.md` + LC4096 (this goal) |
| INT8 LC4096 checkpoint | 616.6→154.9 MB (4.0×), PPL +0.023% | `checkpoints/dense_129m_lc4096_final_int8.pt` |
| NIAH v2 Track A | 18/20 (90%) | `experiments/07_needle_ft/runs/RETRAIN_20261129_120632/results/niah_finetuned_v2.json` |
| NIAH v2 Track B | 378/400 (94.5% sample-level), 17/20 (85% code-level); substring scoring | `experiments/07_needle_ft/runs/RETRAIN_20261129_120632/results/needle_test_finetuned_v2.json` |
| **KV cache speedup (GPU, final)** | **1.18–8.78× end-to-end, 1.19–18.10× per-token (L=128→2048); Manual > SDPA ở mọi L; greedy_consistent=true** | `experiment_results/gpu/kv_cache/kv_cache_benchmark_20261130_080358.json` |
| **Long context (GPU, final, official profile 32 samples)** | **PPL 3.2149 (L=512) → 3.1645 (L=4096); prefill 0.0122→0.4326 s; gen latency (prefill+decode) 0.0882→0.5681 s; peak VRAM 0.346→2.277 GB** | `experiment_results/gpu/long_context/long_context_benchmark_20261130_081148.json` |
| **Dense vs MoE (GPU, final, sequential)** | **Dense 180.46 vs MoE 134.99 tok/s (Dense +33.7%); PPL 3.8409 vs 4.0449 (4 windows = 2044 tok); peak VRAM 0.346 vs 0.309 GB (MoE −10.9%); params 128.99M vs 113.28M total (75.54M active)** | `experiment_results/gpu/dense_moe/dense_moe_benchmark_20261130_081237.json` |
| KV cache speedup (CPU, exploratory — lịch sử) | 4.1–12.2× end-to-end, 12.9–48.3× per-token (single timed measure per config) | `experiment_results/cpu/kv_cache/` |
| Long context PPL (CPU, exploratory — lịch sử) | 3.15 (L=4096) → 3.75 (L=512); 4-window sampled (NOT full val; no causal length claim) | `experiment_results/cpu/long_context/` |
| Dense vs MoE (CPU, exploratory — lịch sử) | sampled PPL 3.842 (129M) vs 4.051 (113.28M), +5.44%; per-expert util 25.21/25.25/24.80/24.73% (training log); aux 0.080 | `experiment_results/cpu/dense_moe/` |
| NIAH v2 error analysis | 22/400 wrong — all digit-level near-misses; 3 codes, of which 20 errors concentrate on the same code (systematic code-dependent mismatch, cause undetermined); no clear length- or depth-dependent degradation in the current test matrix | `experiments/07_needle_ft/runs/RETRAIN_20261129_120632/results/needle_test_finetuned_v2_errors.json` |

## Giới hạn đã biết

- **INT8 compute:** không có INT8 GEMM kernel trên gfx1200 (ROCm 10.2) — chỉ weight-tensor payload compression (storage-only). **Không tuyên bố compute speedup hay VRAM-resident INT8 runtime.**
- **FP8:** không có kernel — không triển khai.
- **Tokenizer:** chỉ yêu cầu tiếng Anh; Vietnamese round-trip không lossless (không phải yêu cầu đề).
- **Dense vs MoE (GPU, final 2026-11-30):** phép đo **fair** (cùng điều kiện inference, verified line-by-line) nhưng **checkpoint không bằng nhau**: 12 vs 8 layers; budget checkpoint 1.45B (step 118k) vs 1.057B (step 86k, +37.2%); MoE run kết thúc ở 73.6% kế hoạch, val loss vẫn giảm (1.2800→1.2782) → **không phải controlled architecture comparison**; gap PPL 5.3% (4 windows = 2044 tok) **không quy được cho kiến trúc**. MoE chậm hơn 33.7% throughput do **Python expert dispatch** (loop + `nonzero()` sync + dynamic gather + `index_add_` scatter; không có grouped GEMM / fused kernel trong code — confirmed by source audit); **phân chia thời gian sync/GEMM/launch là giả thuyết, chưa profile**. Kết luận: "với implementation hiện tại, MoE-4 chậm hơn Dense — không suy ra MoE nói chung chậm hơn".
- **Đề bài gốc:** không tìm thấy trong repository — checklist compliance (§12 của `reports/main_report.md`) là theo danh sách yêu cầu đã biết, không phải đối chiếu với bản đề bài gốc; yêu cầu FP8 do đó không thể xác minh là bắt buộc (xử lý như future work optional).
- **CPU vs GPU:** kết quả CPU không trực tiếp so sánh với GPU.

## Cấu trúc project

```
src/            # code core (model, tokenizer, kv_cache, quant, train, generate, eval)
config/         # config model + training
data/           # corpus, tokenized, tokenizer, sft, eval
checkpoints/    # checkpoint (dense, moe, int8, lc4096, sft, needle-ft) — KHÔNG nằm trong Git (xem "Model Weights")
experiments/    # 00..07 packages (kể cả NIAH v2 runs)
experiment_results/  # kết quả (gpu/ + cpu/ + archive)
logs/           # training log (jsonl) + run dir
reports/        # main_report.md + main_report.pdf + figures + tables
tests/          # unit test (174 test functions) + core correctness
docs/           # PROJECT_AUDIT.md, GPU_BENCHMARK_RUNBOOK.md,
                # DENSE_MOE_FAIRNESS_AUDIT.md, FINAL_BENCHMARK_AND_PROJECT_AUDIT.md
scripts/        # run_*.sh, monitor_gpu_benchmark.sh, make_report_pdf.py, ...
requirements.txt  # dependencies (torch cài riêng — xem "Yêu cầu & cài đặt")
.github/        # CI: cpu-tests.yml (unit tests CPU, không cần GPU/checkpoint)
```
