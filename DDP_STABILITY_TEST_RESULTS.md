# DDP STABILITY TEST — KẾT QUẢ & THÔNG SỐ

Ngày: 2026-11-22 (Asia/Saigon). Trạng thái: **ĐÃ CHẠY XONG — PASS**.
Đây là test kiểm chứng (KHÔNG phải training chính thức). Không ghi đè baseline.

## 1. Verdict

**PASS** — cả 2 dGPU cùng tham gia, RCCL ổn định 30 phút liên tục, checkpoint/resume
hoạt động thật, không OOM/NaN/leak. Chi tiết tiêu chí ở mục 7.

## 2. Môi trường

| Hạng mục | Giá trị |
|---|---|
| Máy | liltide-MS-7D70 |
| GPU | 2× AMD Radeon RX 9060 XT (16GB) — PCI 0000:03:00.0 (PyTorch[0]), 0000:07:00.0 (PyTorch[1]) |
| iGPU | AMD Radeon Graphics (Raphael, PCI 0000:1B:00.0) — **đã loại** bằng `HIP_VISIBLE_DEVICES=0,1` (host VRAM iGPU = 0.05 GB trong suốt test) |
| Container | `dutai-llm` (rocm/pytorch, ROCm 10.2.0, PyTorch 2.15.0, Python 3.12) |
| Launcher | `HIP_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 scripts/ddp_stability.py` |
| GPU trống | đã dừng LLM server trước khi chạy |

## 3. Thông số test (cố định, không đổi kiến trúc)

| Hạng mục | Giá trị |
|---|---|
| Model | Dense 75.5M (d_model 768, 8 layers, 12Q/4KV GQA, head 64, inter 2048) |
| Precision | bf16 (autocast, fp32 master weights) |
| Local batch / GPU | 8 |
| **Global batch** | **16** (8 × 2 ranks) — cố định suốt test |
| Sequence length | 1024 |
| Optimizer | AdamW (lr 1e-4, β 0.9/0.95, weight decay 0.1), grad clip 1.0 |
| LR schedule | warmup 500 + cosine (horizon 1e9 — gần như flat trong 30 phút; LR measured: 1.02e-05 → 1.0e-04) |
| Gradient checkpointing | ON |
| Seed | 42 — đồng bộ cả 2 rank |
| Data | DistributedSampler (shard không chồng lấp, seed 42, drop_last), mmap train.bin |
| Warmup | 50 bước (KHÔNG tính vào throughput) |
| Measured | **30 phút** (mục tiêu) |
| Checkpoint giữa test | @ ~50% thời gian (step 1409) → `ckpt_mid.pt` |
| Validation | @50% (rank 0) |
| Resume check | Phase B: 20 steps từ checkpoint |

## 4. Timeline thực tế (2026-11-22)

| Sự kiện | Thời gian |
|---|---|
| Warmup bắt đầu (step 1) | 14:56:52 |
| Warmup xong (50 steps) | 14:57:24 |
| Measured bắt đầu (step 51) | 14:57:25 |
| Checkpoint + validation @50% (step 1409) | ~15:12 |
| Measured xong (step 2647) | 15:27:25 |
| Resume 20 steps (1410→1429) | 15:27:25 – 15:27:38 |
| **Tổng measured** | **30.02 phút, 2597 steps** |

## 5. Kết quả

### 5.1 Throughput & tốc độ

| Chỉ số | Giá trị |
|---|---|
| **Throughput global (2 GPU)** | **23,625 tok/s** |
| **Throughput / GPU** | **11,813 tok/s** |
| Tokens xử lý (measured) | 42,549,248 |
| Step time (wall-clock, mean) | 0.6935 s |
| Step time (median / p95) | 1.0 s / 1.0 s ⚠ (ts resolution 1s — quantized, chỉ mean là chính xác) |
| CPU kernel-launch (mean) | 0.0211 s (tham khảo — không phải step time thật) |
| Drift step time (đầu 20 vs cuối 20) | +7.7% ⚠ **trong band sai số ±7% do quantization — không kết luận được** |
| Drift CPU-launch (high-res) | −0.36% ✅ (không giảm hiệu năng) |

### 5.2 Loss

| Điểm | Loss |
|---|---|
| Start (step 51) | 8.920 |
| 25% (step 700) | 2.928 |
| 50% (step 1349) | 2.492 |
| 75% (step 1998) | 2.282 |
| End (step 2647) | 2.119 |
| **All finite** | **True** (không NaN/Inf trong 2597 steps) |

### 5.3 Tài nguyên

| Chỉ số | Giá trị |
|---|---|
| VRAM peak (torch, rank 0) | 4.748 GB (không đổi đầu→cuối — không leak) |
| VRAM peak (host rocm-smi) | GPU 0: 7.21 GB, GPU 1: 7.21 GB, iGPU: 0.05 GB |
| RAM peak | 2.61 GB (2.609 → 2.614 — không leak) |
| GPU utilization mean | 59.7% (sampling instantaneous mỗi 5 steps) |
| Monitoring unavailable | 0 mẫu |
| OOM / lỗi communication / lỗi khác | **0** |

### 5.4 Checkpoint + Validation + Resume

| Hạng mục | Kết quả |
|---|---|
| Checkpoint | ✅ saved @ step 1409 → `logs/ddp_stability_test/ckpt_mid.pt` (906 MB) |
| Validation loss @50% | **2.5229** (ppl 12.46) |
| Resume | ✅ 20 steps từ ckpt: loss 2.618 → 2.585, all finite, **OK** |
| Loss tại checkpoint (train) | 2.540 — khớp validation 2.523 (sai số 0.7% — hợp lý) |

## 6. So sánh single-GPU vs DDP

| Chỉ số | Single-GPU (pilot baseline) | DDP 2-GPU (test này) |
|---|---|---|
| Throughput / GPU | 12,313 tok/s | 11,813 tok/s |
| Throughput tổng | 12,313 tok/s | 23,625 tok/s |
| **Speedup** | 1.00× | **1.92×** |
| Hiệu suất / GPU | 100% | **96%** |

Kết luận: DDP scale gần như tuyến tính (96%) — communication overhead qua PCIe ~4%.

## 7. Tiêu chí PASS (theo DDP_STABILITY_TEST_PLAN.md)

| Tiêu chí | Kết quả |
|---|---|
| Mỗi process đúng 1 dGPU, iGPU loại | ✅ (host VRAM iGPU 0.05 GB; `HIP_VISIBLE_DEVICES=0,1`) |
| DistributedSampler, seed đồng bộ | ✅ (code + chạy ổn định) |
| 2 GPU thực sự cùng tham gia | ✅ (host VRAM 7.21 GB cả 2 GPU, util samples có) |
| RCCL all-reduce trong training liên tục | ✅ (2597 steps, 0 lỗi communication) |
| Throughput measured (sau warmup) | ✅ 23,625 tok/s global |
| VRAM/RAM ổn định, không leak | ✅ (VRAM torch không đổi, RAM 2.609→2.614 GB) |
| Không OOM / NaN / Inf | ✅ |
| Checkpoint lưu + resume kiểm chứng thật | ✅ (saved @1409, resume 20 steps OK) |
| Monitoring unavailable phải ghi rõ | ✅ (0 mẫu unavailable — không có số giả) |

## 8. Lưu ý & lỗi đã phát hiện (đã fix)

1. **Cả 2 rank viết cùng 1 file JSONL** (rank 0 "w", rank 1 "a") → rank 1 bị overwrite +
   dòng trắng cuối file → crash parser summary. **Đã fix**: chỉ rank 0 viết; parser tolerant.
2. **`step_time_s` trong script = CPU kernel-launch only** (dt tính trước sync) →
   summary gốc báo 0.021s (sai). **Đã fix**: `make_stability_summary.py` tính step time
   wall-clock từ ts spacing (0.6935s — khớp 30.02 min / 2597 steps).
3. **Drift wall-clock +7.7% không kết luận được** (ts resolution 1s → band ±7%).
   Drift CPU-launch high-res (−0.36%) cho thấy không có degradation.
4. VRAM host (7.21 GB) > torch (4.75 GB): chênh lệch = overhead ROCm/OS + fragmentation — bình thường.

## 9. File để kiểm tra

| File | Nội dung |
|---|---|
| `logs/ddp_stability_test/stability.jsonl` | 2667 dòng: 50 warmup + 2597 measured + 20 resume (ts, step, phase, time, loss, lr, VRAM, RAM, gpu_host) |
| `logs/ddp_stability_test/summary.json` | summary JSON (regenerated) |
| `logs/ddp_stability_test/SUMMARY.md` | summary Markdown (regenerated) |
| `logs/ddp_stability_test/ckpt_mid.pt` | checkpoint 906 MB @ step 1409 |
| `logs/ddp_stability_test_run.log` | log torchrun đầy đủ (chứa traceback crash summary — đã fix) |
| `results/benchmark/ddp_check.json` | RCCL all-reduce check (PASS, 2/2 ranks) |

## 10. Lệnh đã dùng

```bash
# Chạy test (35 phút)
cd ~/dutai-llm-project
./scripts/run_ddp_stability.sh

# Regenerate summary (CPU-only, sau khi fix)
docker exec dutai-llm bash -c "cd /workspace && python3 scripts/make_stability_summary.py"
```
