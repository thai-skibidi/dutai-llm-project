# DDP STABILITY TEST — PLAN

Mục tiêu: kiểm chứng DDP trên 2× RX 9060 XT TRƯỚC KHI training chính thức.
Không phải training chính thức — không tạo checkpoint chính thức, không ghi đè baseline.

## 1. Thiết kế test

| Hạng mục | Giá trị |
|---|---|
| Model | Dense 75.5M (768/8L/12Q/4KV GQA/64hd/2048 inter) — không đổi kiến trúc |
| Precision | bf16 (autocast, fp32 master weights) |
| Local batch / GPU | 8 |
| **Global batch** | **16** (8 × 2 ranks) — cố định suốt test |
| Sequence length | 1024 |
| Optimizer | AdamW (lr 1e-4, β 0.9/0.95, wd 0.1), clip 1.0 |
| LR schedule | warmup 500 + cosine (horizon dài — gần như flat trong 30 phút) |
| Gradient checkpointing | ON |
| Seed | 42 — **đồng bộ trên cả 2 rank** (yêu cầu DDP) |
| Data | DistributedSampler (shard không chồng lấp, seed 42, drop_last) |
| iGPU | loại khỏi thiết bị (`HIP_VISIBLE_DEVICES=0,1`) |
| Thời lượng measured | **30 phút** (sau 50 bước warmup — không tính vào throughput) |

## 2. Các phase

**Phase A — 50 bước warmup + 30 phút measured:**
- JSONL từng bước: step, phase, step_time, loss, lr, VRAM peak (torch, device của rank), RAM, gpu_host (rocm-smi: util + VRAM cả 3 GPU, rank 0 sample mỗi 5 bước)
- **Checkpoint giữa test** (~phút 15) → `logs/ddp_stability_test/ckpt_mid.pt` (model + optimizer + step + sampler epoch + seed)
- **Validation loss @50%** (rank 0, val split 3.89M tokens)
- OOM/NaN/Inf → **dừng an toàn**, ghi lỗi, vẫn viết summary

**Phase B — Resume check:**
- Load `ckpt_mid.pt`, chạy tiếp **20 bước**
- Verify: step count tiếp tục, loss finite, không crash
- Kết quả ghi vào `resume` trong summary

## 3. Metric chính

- **Throughput**: tokens/s global + tokens/s/GPU (chỉ measured steps)
- **Step time**: mean / median / p95
- **Drift**: `step_time_drift_pct` = (mean last 20 / mean first 20, loại startup step 1) − 1; `throughput_drift_pct` = nghịch đảo
- **VRAM peak**: torch (per rank) + host (per GPU, rocm-smi)
- **RAM peak**, **GPU utilization mean**
- **Cả 2 GPU tham gia**: VRAM host GPU0 > 1GB AND GPU1 > 1GB + util samples > 0
- **monitoring_unavailable**: đếm mẫu telemetry rỗng — không điền số giả

## 4. Tiêu chí PASS

1. Chạy đủ 30 phút measured không OOM/NaN/Inf.
2. Cả 2 dGPU tham gia (telemetry host + VRAM peak 2 rank).
3. Loss giảm đều, finite.
4. Checkpoint giữa test lưu được; **resume chạy tiếp 20 bước thành công** (bằng chứng thực, không tuyên bố PASS khi chưa thử).
5. VRAM ổn định (không leak: peak cuối ≈ peak đầu, RAM không tăng dần).
6. Throughput ổn định (|drift| < ~15%).
7. Gradient sync: (kiểm chứng gián tiếp — loss giảm đều trên 2 rank; DDP all-reduce đã PASS trong ddp_check).

## 5. Lệnh chạy (từ thư mục dự án, GPU đã trống)

```bash
cd ~/dutai-llm-project
./scripts/run_ddp_stability.sh
# theo dõi: tail -f logs/ddp_stability_test/stability.jsonl
# kết quả:  logs/ddp_stability_test/SUMMARY.md
```

## 6. Thời lượng dự kiến

30 phút measured + 50 bước warmup (~35s) + resume 20 bước (~15s) + init (~1–2 phút) ≈ **33–35 phút**.

## 7. File đầu ra

- `logs/ddp_stability_test/stability.jsonl` — log từng bước
- `logs/ddp_stability_test/ckpt_mid.pt` — checkpoint giữa test
- `logs/ddp_stability_test/summary.json` + `SUMMARY.md` — tổng kết
- `logs/ddp_stability_test_run.log` — log torchrun đầy đủ
