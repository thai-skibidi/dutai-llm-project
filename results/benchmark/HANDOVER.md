# BÀN GIAO PILOT — Chạy độc lập, không cần LLM agent

Ngày: 2026-11-22. Trạng thái: toàn bộ phần không cần GPU đã hoàn thành và kiểm chứng.
Pilot chỉ chờ VRAM trống (dừng radiance) rồi chạy 1 lệnh duy nhất.

## 1. Trạng thái đã kiểm chứng (số liệu thực)

| Hạng mục | Trạng thái | Bằng chứng |
|---|---|---|
| Container `dutai-llm` | OK, mount `/workspace` | PyTorch 2.15.0+rocm10.2.0, 3 devices (2× 9060 XT + iGPU), matmul+backward OK |
| Code + tests | 8/8 unit tests PASSED | `tests/test_*.py` |
| Corpus | 1.799M docs, 1.60B chars, 99/1 | `data/corpus/manifest.json` |
| Tokenizer BPE 32K | roundtrip 100% | `data/tokenizer/tokenizer.json` |
| Pre-tokenize | train 387.626M tokens, val 3.887M tokens | `data/tokenized/*.bin.meta.json` |
| WikiText-2 (eval) | test + valid | `data/eval/wikitext2/` |
| GPU check script | chạy được, phát hiện VRAM bị chiếm | `results/benchmark/gpu_check.json` |
| Orchestrator abort an toàn | đã test: abort khi VRAM < 8GB | `results/benchmark/orchestrator_*.log` |

## 2. Danh sách file đã tạo/chỉnh sửa (bàn giao)

**Tạo mới:**
- `scripts/gpu_check.py` — GPU detection + VRAM pre-check (JSON)
- `scripts/make_pilot_report.py` — tổng hợp JSON → `REPORT.md`
- `scripts/run_pilot_full.sh` — orchestrator pilot độc lập (7 bước)
- `scripts/check_data.sh`, `build_corpus.sh`, `train_tokenizer.sh`, `tokenize.sh`, `run_train.sh`, `run_train_ddp.sh`
- `src/data/ingest_local.py` (+ `--exclude`), `src/data/tokenize_corpus.py`
- `src/pilot.py` (JSONL per-step, VRAM host sampling, OOM handling, default report paths)
- `src/train.py`, `src/model/*`, `src/kv_cache.py`, `src/generate.py`, `src/eval/*`, `src/tokenizer/*`
- `tests/test_*.py` (8 file), `config/{dense,moe4,moe8}.yaml`, `README.md`

**Chỉnh sửa (bug fix qua test):** RMSNorm dtype, count_params, generate() shape,
GQA test, greedy sampling, aux-loss test, tokenizer ByteLevel decoder, makedirs,
import bootstrap (script + module mode) cho pilot/train/eval, dataset uint32→int64,
loss alignment (bỏ `logits[:, :-1]` — targets đã shift sẵn; + shape assert + test alignment).

**Mọi thứ nằm trên ổ đĩa host** `/home/liltide/dutai-llm-project/` (container chỉ mount,
không có state riêng — mất container không mất data).

## 3. Lệnh chạy pilot (sau khi dừng radiance)

```bash
# 1) Dừng radiance (tên container hiện tại: hungry_blackburn — kiểm tra lại bằng docker ps)
docker ps
docker stop hungry_blackburn

# 2) Chạy TOÀN BỘ pilot (1 lệnh duy nhất, ~1.5-2.5 giờ)
cd /home/liltide/dutai-llm-project
./scripts/run_pilot_full.sh dense
```

### Lệnh chạy TỪNG bước riêng (nếu muốn kiểm soát từng bước)

```bash
# 0. GPU detection + VRAM check
docker exec dutai-llm bash -c "cd /workspace && python3 scripts/gpu_check.py"

# 1. Smoke test
docker exec dutai-llm bash -c "cd /workspace && python3 src/pilot.py --config config/dense.yaml --mode smoke"

# 2. Warmup 100 steps
docker exec dutai-llm bash -c "cd /workspace && python3 src/pilot.py --config config/dense.yaml --mode warmup --steps 100"

# 3. Benchmark 300 steps FP32
docker exec dutai-llm bash -c "cd /workspace && python3 src/pilot.py --config config/dense.yaml --mode benchmark --steps 300 --precision fp32"

# 4. Benchmark 300 steps BF16
docker exec dutai-llm bash -c "cd /workspace && python3 src/pilot.py --config config/dense.yaml --mode benchmark --steps 300 --precision bf16"

# 5. Soak 45 phút
docker exec dutai-llm bash -c "cd /workspace && python3 src/pilot.py --config config/dense.yaml --mode soak --minutes 45"

# 6. Markdown report
docker exec dutai-llm bash -c "cd /workspace && python3 scripts/make_pilot_report.py"
```

Chạy MoE sau khi Dense xong (cùng lệnh, đổi config):
`./scripts/run_pilot_full.sh moe4` rồi `./scripts/run_pilot_full.sh moe8`

### Multi-GPU (DDP) — 2× RX 9060 XT, iGPU bị loại

```bash
# 1. Kiểm tra distributed communication (RCCL all-reduce, P2P, iGPU exclusion)
docker exec dutai-llm bash -c "cd /workspace && HIP_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 scripts/ddp_check.py"

# 2. Multi-GPU smoke test (1 bước DDP: forward/backward/all-reduce/optimizer,
#    kiểm tra gradient sync + VRAM từng GPU)
docker exec dutai-llm bash -c "cd /workspace && HIP_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 scripts/ddp_smoke.py"

# 3. DDP training (khi đã được phép): global batch = 2x local batch
./scripts/run_train_ddp.sh dense
```

## 4. Theo dõi tiến trình

```bash
# Log orchestrator (real-time)
tail -f results/benchmark/orchestrator_dense_*.log

# JSONL per-step (loss, step time, VRAM, RAM — mỗi dòng 1 step)
tail -f results/benchmark/pilot_dense_benchmark_bf16.jsonl

# VRAM GPU trong khi chạy
watch -n 5 "rocm-smi --showmeminfo vram --showuse | grep -E 'GPU|VRAM'"

# Log container
docker logs -f dutai-llm
```

## 5. Vị trí lưu kết quả

Tất cả trong `/home/liltide/dutai-llm-project/results/benchmark/`:
- `gpu_check.json` — GPU detection
- `pilot_<cfg>_<mode>_<precision>.json` — report từng bước (JSON)
- `pilot_<cfg>_<mode>_<precision>.jsonl` — log từng step
- `orchestrator_<cfg>_<ts>.log` — log đầy đủ của orchestrator
- `REPORT.md` — **báo cáo tổng hợp Markdown**

## 6. Kiểm tra benchmark đã hoàn tất

```bash
# 1) REPORT.md có đủ 4 mục (smoke, warmup, benchmark, soak) + Safety Summary
cat results/benchmark/REPORT.md

# 2) orchestrator log có dòng "PILOT DONE"
grep "PILOT DONE" results/benchmark/orchestrator_dense_*.log

# 3) đủ file JSON (5 file cho 1 config: smoke, warmup, bench fp32, bench bf16, soak)
ls results/benchmark/pilot_dense_*.json | wc -l   # kỳ vọng: 5

# 4) kiểm tra OOM/NaN
grep -A2 "Safety Summary" results/benchmark/REPORT.md
#   "OOM events: none" và "NaN/Inf events: none" = pilot sạch
```

## 7. Đảm bảo an toàn (đã kiểm chứng)

- Orchestrator **không gọi** `src/train.py` (không train chính thức).
- Orchestrator **không xóa** data/checkpoint/container (audit: không có `rm`, `docker rm/stop` thực thi — chỉ có trong echo hướng dẫn).
- **Abort an toàn trước khi chạy** nếu VRAM trống < 8GB (đã test: abort ở 0.54GB).
- OOM/NaN/Inf trong benchmark/soak được **ghi nhận nguyên nhân** vào JSON/JSONL/MD, không crash im lặng.
- Pilot không tạo checkpoint, không ghi đè data.

## 8. Checklist bàn giao

- [x] Code, tokenizer, corpus, dataset đã lưu trên ổ đĩa host (không chỉ trong container)
- [x] Container `dutai-llm` truy cập đầy đủ code + dataset qua `/workspace` (6/6 file kiểm tra OK)
- [x] Script pilot độc lập: GPU detection → smoke → warmup 100 → bench 300 FP32 → bench 300 BF16 → soak 45'
- [x] Script tổng thể (`run_pilot_full.sh`) + lệnh riêng từng bước (mục 3)
- [x] Mỗi bài tự ghi log JSON + JSONL + Markdown vào `results/benchmark/`
- [x] Script tự xử lý lỗi: OOM/NaN/Inf, thời gian, throughput, peak VRAM từng GPU (torch + rocm-smi)
- [x] Xác nhận không chạy training chính thức, không xóa checkpoint/dữ liệu (audit + test abort)
- [x] OOM phòng ngừa: VRAM pre-check abort an toàn (đã test)
- [ ] **Chờ bạn:** dừng radiance → chạy `./scripts/run_pilot_full.sh dense`
- [ ] Sau benchmark: tôi phân tích số liệu + 3 kịch bản ngân sách token + cấu hình chính thức
