# DDP FINAL AUDIT & BENCHMARK — PRE-TRAINING VERIFICATION

Ngày: 2026-11-22 (Asia/Saigon). Trạng thái: **AUDIT HOÀN TẤT — BENCHMARK 300 BƯỚC CHƯA CHẠY ĐƯỢC (GPU BỊ CHIẾM)**.

## 1. Executive Summary

- **Audit dữ liệu stability test: PASS** — toàn bộ 2667 dòng JSONL đã phân tích (không phải mẫu); throughput 23,625 tok/s được **tính lại độc lập và khớp chính xác** (42,549,248 tokens; 0.6935s/step).
- **Cả 2 dGPU tham gia thật** — telemetry host (VRAM 7.21 GB cả 2 GPU + utilization samples) + gradient sync trực tiếp (ddp_smoke: grad norm **giống hệt 15 chữ số thập phân** trên 2 rank) + 2597 steps DDP liên tục không lỗi communication.
- **Checkpoint/resume: PASS (functional)** — model + optimizer + step + sampler_epoch được lưu/khôi phục; **KHÔNG phải bit-exact** (RNG state và vị trí data trong epoch không restore; model không có dropout nên không ảnh hưởng tính toán).
- **Validation 2.5229 (ppl 12.46): PASS** — tính trên **toàn bộ val set** (3,886,630 tokens, 473 batches), split val.bin riêng (99.01/0.99), PPL = exp(loss). **Không phải** WikiText-2.
- **ddp_bench.py có 2 bug nghiêm trọng** (cả 2 rank viết 1 file JSONL → crash parser; step_time_s = CPU launch only) + 3 vấn đề minor — **đã fix tối thiểu** (không đụng training logic), compile OK.
- **BENCHMARK 300 BƯỚC: BLOCKED** — GPU 0 và 1 đang bị LLM server `funny_murdock` chiếm (16.54 GB/17.1 GB, khởi động 24 phút trước audit). Theo quy tắc an toàn: **không tự dừng process** — chờ bạn giải phóng.
- **Kết luận: READY WITH CONDITIONS** (mục 12).

## 2. Verdict Tổng Thể

| Hạng mục | Verdict |
|---|---|
| Audit stability JSONL (A1) | ✅ PASS |
| Throughput độc lập (A2) | ✅ PASS — khớp |
| GPU telemetry (A3) | ✅ PASS |
| Checkpoint/resume (A4) | ✅ PASS (functional, không bit-exact) |
| Validation (A5) | ✅ PASS |
| Audit ddp_bench.py (B) | ⚠ 2 bug nghiêm trọng + 3 minor — **đã fix** |
| Benchmark 300 bước (C) | ⛔ **BLOCKED** — GPU bị chiếm |
| So sánh baseline (D) | ✅ (dựa trên stability 30 phút — số liệu robust) |
| Training readiness (E) | **READY WITH CONDITIONS** |

## 3. Môi Trường & GPU Mapping

| Hạng mục | Giá trị | Nguồn |
|---|---|---|
| Máy | liltide-MS-7D70 | — |
| GPU 0 (PyTorch[0]) | AMD Radeon RX 9060 XT, PCI **0000:03:00.0**, 17.1 GB | `gpu_check.json` + lspci |
| GPU 1 (PyTorch[1]) | AMD Radeon RX 9060 XT, PCI **0000:07:00.0**, 17.1 GB | `gpu_check.json` + lspci |
| GPU 2 (PyTorch[2]) | AMD Radeon Graphics (iGPU Raphael), PCI **0000:1B:00.0** | `gpu_check.json` |
| Container | `dutai-llm` — ROCm 10.2.0, PyTorch 2.15.0+rocm, HIP 7.17.26434, Python 3.12 | orchestrator log |
| iGPU exclusion | `HIP_VISIBLE_DEVICES=0,1` → `visible_devices: 2` (cả 2 rank, `ddp_check.json`) | ✅ |
| Lệnh benchmark/stability | `HIP_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 scripts/<script>.py` | — |

## 4. Audit JSONL (A1) — phân tích TOÀN BỘ file

File: `logs/ddp_stability_test/stability.jsonl` — **2668 dòng, 2667 entry hợp lệ, 1 dòng lỗi**.

| Kiểm tra | Kết quả |
|---|---|
| Dòng hợp lệ | 2667/2668 (dòng 2668 = **trống** — artifact race 2-rank-write, đã fix; không chứa dữ liệu) |
| Phase counts | warmup **50** (steps 1–50, sequential) · measured **2597** (steps 51–2647, sequential) · resume **20** (steps 1410–1429, sequential) |
| Trùng step | 1410–1429 xuất hiện 2 lần — **resume reuse step numbers** (resume bắt đầu từ step 1409), không phải double-write |
| Thứ tự file | monotonic non-decreasing ✅ |
| Rank ghi log | **Chỉ rank 0** — bằng chứng: (a) không có field `rank` trong entry; (b) `gpu_host` = 533 entry = đúng 50/5 + 2597/5 + 20/5 (sampling rank-0-only mỗi 5 steps cả 3 phase); (c) tổng entry = đúng số steps (không có double) |
| Field thiếu | 0 (8 field required đủ 100%) |
| Timestamp | hợp lệ, monotonic non-decreasing, range 14:56:52 → 15:27:38 |
| NaN/Inf | **0** (loss, lr) |
| OOM / communication error | **0** |
| Giá trị bất thường | step_time_s 0.0199–0.1174 (CPU launch — xem mục 11); loss 2.04–8.92 (giảm đều); lr 1.02e-05 → 1.0e-04 (warmup cosine); VRAM torch **4.748 GB không đổi** (max_memory_allocated monotonic); RAM 2.609–2.614 GB |
| Zero/negative | 0 |

**Phân biệt phase:** resume (20 steps) **không** được tính vào throughput measured — đã tách riêng trong mọi phép tính.

## 5. Kiểm Chứng Throughput Bằng Phép Tính Độc Lập (A2)

Công thức: `tokens = n_measured × global_batch × seq_len`; `throughput = tokens / wall_duration`.

| Đại lượng | Phép tính độc lập | Báo cáo | Khớp? |
|---|---|---|---|
| n_measured | 2597 (đếm từ JSONL, phase="measured" only) | 2597 | ✅ |
| Tokens/step | 16 × 1024 = 16,384 | 16,384 | ✅ |
| **Tổng tokens** | 2597 × 16,384 = **42,549,248** | 42,549,248 | ✅ **chính xác** |
| Wall duration | ts(last measured) − ts(last warmup) = 15:12:25→… = **1801s** (ts ghi cuối step, resolution 1s → bound 1800–1802s) | 30.02 min | ✅ |
| **Throughput global** | 42,549,248 / 1801 = **23,625.3 tok/s** (bound: 23,612.2–23,638.5) | 23,625 | ✅ **trong bound** |
| Throughput/GPU | 23,625.3 / 2 = **11,812.7 tok/s** | 11,813 | ✅ |
| **Mean step time** | 1801 / 2597 = **0.6935s** | 0.6935s | ✅ **chính xác** |
| Cross-check | 2597/1801 = 1.4420 steps/s × 16,384 = 23,625.3 tok/s | — | ✅ |

**Median/p95:** timestamp resolution 1s → step time quantized 0/1s → median/p95 = 1.0s là **artifact quantization, không phải số liệu thật** — không báo cáo làm số chính thức (mean là số chính xác).

**Kết luận: throughput 23,625 tok/s được tính ĐÚNG** (wall-clock, measured-only, không gồm warmup/resume).

## 6. Kiểm Tra GPU Telemetry (A3)

| Kiểm tra | Bằng chứng | Kết quả |
|---|---|---|
| GPU 0 = RX 9060 XT PCI 0000:03:00.0 | `gpu_check.json` (pci_bus_ids) + `ddp_check.json` (gpu_name cả 2 rank) | ✅ |
| GPU 1 = RX 9060 XT PCI 0000:07:00.0 | như trên | ✅ |
| iGPU PCI 0000:1B:00.0 không tham gia | `HIP_VISIBLE_DEVICES=0,1` → `visible_devices: 2`; host VRAM iGPU = **0.05 GB** trong suốt test | ✅ |
| VRAM telemetry hợp lệ | host: GPU 0 = 7.21 GB, GPU 1 = 7.21 GB (cả 2 > 1 GB → cả 2 alloc bộ nhớ thật) | ✅ |
| Utilization telemetry hợp lệ | 533 mẫu `gpu_host` (mỗi 5 steps), mean 59.7%, 0 mẫu `monitoring_unavailable` | ✅ |
| Không có số 0 giả tạo | 0 mẫu monitoring_unavailable; mọi entry có giá trị thật | ✅ |

**Phân biệt VRAM vs utilization (yêu cầu audit):** VRAM 7.21 GB chỉ chứng minh cả 2 GPU **đang giữ bộ nhớ** (model + optimizer + activations). Bằng chứng **tính toán** đến từ: (a) utilization samples 59.7% trên cả 2 GPU; (b) gradient all-reduce mỗi step (2597 steps, 0 lỗi); (c) **gradient sync trực tiếp** — `ddp_smoke.json`: grad_norm rank 0 = rank 1 = **11.920936499907736** (giống hệt 15 chữ số) + `optimizer_step_applied: true` cả 2 rank; (d) throughput 1.92× single-GPU (nếu 1 GPU idle, max = 1.0×). → **Cả 2 GPU thực sự tính toán.**

## 7. Kiểm Tra Checkpoint/Resume (A4)

Code: `scripts/ddp_stability.py` dòng 250–278.

| Thành phần | Lưu? | Khôi phục? | Ghi chú |
|---|---|---|---|
| Model state | ✅ `raw.state_dict()` | ✅ `load_state_dict` | |
| Optimizer state (AdamW momentum) | ✅ `opt.state_dict()` | ✅ `load_state_dict` | |
| Global step | ✅ `step` | ✅ | |
| Sampler/data position (epoch) | ✅ `sampler_epoch` | ✅ `set_epoch` | **Vị trí trong epoch KHÔNG restore** — DataLoader restart từ đầu epoch |
| LR scheduler | ❌ (không lưu) | ✅ tương đương | LR tính deterministic từ step qua `lr_at()` — không cần lưu |
| RNG state (torch/CUDA) | ❌ | ❌ | **Không ảnh hưởng: model KHÔNG có dropout** (grep xác nhận) — không op ngẫu nhiên trong training |
| Seed | ✅ | ✅ (kiểm tra) | 42 |

**Resume 20 steps kiểm chứng được:** checkpoint load được; optimizer state restore (loss continuity: 2.618 → 2.585, gần 2.540 tại checkpoint); loss finite; LR schedule đúng.

**KHÔNG kiểm chứng được:** bit-exact continuation (data position trong epoch + RNG state không restore). **Không tuyên bố exact resume.** Với model không dropout, resume là **functionally equivalent** (trừ thứ tự data: 20 steps đầu sau resume lấy batch đầu của epoch-shuffle, không phải batch tiếp theo).

## 8. Dataset & Validation Methodology (A5)

| Hạng mục | Giá trị |
|---|---|
| Dataset validation | `data/tokenized/val.bin` — **file riêng** từ `train.bin` (meta: val 3,886,630 tok / train 387,626,502 tok = split 99.01/0.99) — **không phải train split** |
| Số lượng | **Toàn bộ val set**: 3,886,630 tokens → 3,791 sequences (block 1025) → **473 batches** (batch 8, drop_last, shuffle=False, seed 0) |
| Cách tính loss | `compute_val_loss()`: mean cross-entropy, batch-weighted (`total += loss × batch_size; n += batch_size` → trung bình per-token), `@torch.no_grad()`, `eval()`, bf16 autocast, targets đã shift sẵn (dùng full logits) |
| Perplexity | `PPL = exp(loss) = exp(2.5229) = 12.46` |
| Thời gian | 79s (gap step 1409→1410, gồm checkpoint save + barrier) ≈ 167 ms/batch — hợp lý cho inference bf16 |
| **Lưu ý** | PPL 12.46 là **val set nội bộ (corpus val.txt)** — **KHÔNG phải** WikiText-2 (không có bằng chứng liên quan) |

## 9. DDP Benchmark 300 Bước (C) — **CHƯA CHẠY ĐƯỢC**

**Lý do (xác minh 16:00 +07):**
- Container `dutai-llm`: ✅ Up 2 hours
- GPU 0: **16,542,732,288 B / 17,095,983,104 B used (16.54 GB)** — use 2%
- GPU 1: **16,549,081,088 B used (16.54 GB)** — use 2%
- Container `funny_murdock` (LLM server): **Up 24 minutes** — đang chiếm cả 2 GPU

Theo quy tắc an toàn: **không tự dừng process** → benchmark bị block. **Không giả lập kết quả.**

**Lệnh chạy khi GPU trống** (script đã fix + compile OK):
```bash
cd ~/dutai-llm-project
rocm-smi --showmeminfo vram | grep "Used"   # xác nhận ~0 GB trên GPU 0,1
docker exec dutai-llm bash -c "cd /workspace && DDP_BENCH_OUT_DIR=results/benchmark/ddp_final_audit_2026-11-22 HIP_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 scripts/ddp_bench.py"
```
Output: `results/benchmark/ddp_final_audit_2026-11-22/ddp_bench_bf16.json` (+ `.jsonl`) — **thư mục riêng, không ghi đè** baseline/stability.

## 10. So Sánh Single-GPU vs DDP (D)

Số liệu: single-GPU = baseline chính thức (pilot 300 measured steps, `orchestrator_dense_20261122_183340.log`); DDP = stability test 30 phút (2597 measured steps, GPU sạch).

| Chỉ số | Single-GPU (baseline) | DDP 2-GPU | Chênh lệch |
|---|---|---|---|
| Throughput | 12,313.18 tok/s | 23,625.3 tok/s | — |
| **Speedup (global)** | 1.00× | **1.9187×** | — |
| **Scaling efficiency** | — | 23,625.3 / (12,313.18 × 2) = **95.93%** | — |
| Throughput/GPU | 12,313.18 | 11,812.7 | −4.07% |
| Mean step time | 0.641103s (batch 8) | 0.6935s (global batch 16) | +0.0524s (+8.17%) |
| Median step time | 0.641137s | 1.0s ⚠ (quantized — không so sánh) | — |
| p95 step time | 0.642359s | 1.0s ⚠ (quantized — không so sánh) | — |
| Peak VRAM | 4.44 GB (torch) | 4.748 GB (torch rank0) / 7.21 GB (host) | +0.31 GB torch (+6.9%) |

**Cùng cấu hình?** ✅ Model Dense 75.5M, bf16, seq 1024, local batch 8/GPU, grad checkpointing ON, cùng data (train.bin), cùng optimizer (AdamW 1e-4, β 0.9/0.95, wd 0.1, clip 1.0), seed 42. **Khác biệt:** (a) 2 run ở thời điểm khác (pilot 18:40, stability 14:57 — cùng ngày, cả 2 GPU sạch); (b) DDP thêm all-reduce + DistributedSampler; (c) mean step time so được (cả 2 = full step — xem mục 11 về timing semantics); median/p95 DDP không so được (quantization).

**Chú thích (theo yêu cầu):** chênh lệch 4.1% throughput là **tổng overhead so với baseline** (all-reduce + data sharding + variance) — **KHÔNG** gọi là PCIe communication overhead chính xác.

## 11. Các Lỗi Phát Hiện & Cách Xử Lý

| # | Lỗi | Nơi | Mức độ | Xử lý |
|---|---|---|---|---|
| 1 | **Cả 2 rank viết 1 file JSONL** (rank 0 "w", rank 1 "a") → rank 1 bị overwrite + dòng trắng cuối → crash parser summary | `ddp_stability.py` (đã fix) + `ddp_bench.py` (phát hiện trong audit, **đã fix**) | Nghiêm trọng (crash cuối run; dữ liệu stability vẫn đầy đủ) | Chỉ rank 0 viết + parser tolerant + `jsonl_bad_lines` |
| 2 | **`step_time_s` = CPU kernel-launch only** — `dt` tính TRƯỚC `loss.item()`/`sync` → async GPU tail (0.67s) không được tính | `ddp_stability.py` (summary đã fix bằng wall-clock ts) + `ddp_bench.py` (**đã fix**: sync trước dt) | Nghiêm trọng (số liệu per-step sai 33×) | `ddp_bench.py`: `torch.cuda.synchronize(dev)` + `loss.item()` trước `dt`; throughput (wall-clock `dt_total`) vốn đã đúng |
| 3 | `time.time()` thay vì `time.perf_counter()` | `ddp_bench.py` | Minor | **Đã fix** (perf_counter monotonic) |
| 4 | Không sync/barrier trước vùng measured (async tail warmup tràn vào step 1) | `ddp_bench.py` | Minor | **Đã fix** (sync + `dist.barrier()` trước `t_bench`) |
| 5 | `OUT_DIR` hardcode — không thể redirect output | `ddp_bench.py` | Minor | **Đã fix** (env `DDP_BENCH_OUT_DIR`) |
| 6 | Drift wall-clock +7.7% không kết luận được (ts resolution 1s → band ±7%) | `ddp_stability.py` summary | Thông tin | Ghi rõ giới hạn; drift CPU-launch high-res (−0.36%) cho thấy không degradation |

**Timing semantics (quan trọng cho mục 10):** pilot (single-GPU) tính `dt` SAU `loss.item()` (item() nằm trong window) — trong build PyTorch 2.15+rocm này, `item()` thực hiện full device sync (bằng chứng: pilot dt 0.641s ≈ wall step 0.665s; nếu item() chỉ sync tới loss, dt ≈ 0.02s như DDP launch). → Pilot per-step = **full step**. DDP wall-clock (ts spacing) = **full step**. **Cả 2 cùng đo full step → so sánh hợp lệ.**

**Không sửa** (theo quy tắc — không đụng training logic): model, optimizer, data, config. Mọi fix chỉ ở logging + timing window + timer + barrier + output path.

## 12. Training Readiness (E)

| Tiêu chí | Verdict | Bằng chứng |
|---|---|---|
| GPU mapping | **PASS** | `gpu_check.json` PCI + lspci + `ddp_check.json` |
| iGPU exclusion | **PASS** | `visible_devices: 2`; iGPU 0.05 GB trong test |
| RCCL communication | **PASS** | `ddp_check.json` all_reduce value-verified (2/2 ranks, 11ms) + 2597 steps 0 lỗi |
| DDP forward/backward | **PASS** | 30 phút liên tục, loss 8.92→2.12 |
| Gradient synchronization | **PASS** | `ddp_smoke.json`: grad norm **giống hệt 15 chữ số** (11.920936499907736) + optimizer step applied cả 2 rank |
| 30-minute stability | **PASS** | 2597 steps, 0 OOM/NaN/comm error, VRAM/RAM ổn định |
| No OOM/NaN | **PASS** | 2597 steps + 20 resume, all finite |
| Checkpoint save | **PASS** | `ckpt_mid.pt` 906 MB @ step 1409 |
| Checkpoint resume | **PASS (functional)** | 20 steps OK; **không bit-exact** (RNG/position — không ảnh hưởng, model không dropout) |
| Validation correctness | **PASS** | full val set, split đúng, PPL = exp(loss) |
| DDP throughput | **PASS** | 23,625 tok/s — tính lại độc lập, khớp |
| Long-run readiness (8–12 giờ) | **UNKNOWN** | 30 phút PASS ≠ 12 giờ PASS: chưa chứng minh thermal stability, RCCL stability qua nhiều giờ, epoch rollover dài, host OS/driver events. VRAM/RAM không leak trong 30 phút (tín hiệu tốt nhưng không ngoại suy) |

### Kết luận: **READY WITH CONDITIONS**

Điều kiện trước training chính thức:
1. **(Khuyến nghị, không block)** Chạy DDP benchmark 300 bước khi GPU trống (mục 9) — số liệu stability 30 phút đã đủ robust cho quyết định, benchmark là phép đo chuyên biệt bổ sung.
2. **Cho run 8–12 giờ:** monitor 1–2 giờ đầu (VRAM, util, loss); chuẩn bị checkpoint interval ngắn; có sẵn lệnh kill an toàn. Không ngoại suy 30 phút → 12 giờ.
3. Không có blocker kỹ thuật nào ngăn bắt đầu training.

## 13. Những Điều Chưa Được Chứng Minh

1. **DDP benchmark 300 bước chuyên biệt** — chưa chạy (GPU bị chiếm). Số liệu DDP hiện có từ stability 30 phút (2597 steps — robust hơn về thống kê, nhưng mix training + checkpoint + validation events).
2. **Long-run 8–12 giờ** — chưa test (thermal, RCCL dài hạn, host events).
3. **Bit-exact resume** — không (RNG state + data position trong epoch không restore; không ảnh hưởng do model không dropout).
4. **PPL trên benchmark chuẩn (WikiText-2)** — PPL 12.46 là val set nội bộ, không phải WikiText-2.
5. **Drift hiệu năng dài** — drift wall-clock +7.7% không kết luận được (quantization); drift CPU-launch −0.36% (không degradation) — cần benchmark 300 bước (step time high-res) để khẳng định.
6. **P2P** — `ddp_check.json` báo P2P=True, nhưng DDP không phụ thuộc P2P (chạy được cả khi False) — không phải bằng chứng cần thiết.

## 14. Đề Xuất Bước Tiếp Theo

1. **Bạn giải phóng GPU** (dừng `funny_murdock`) → chạy lệnh benchmark mục 9 (~10 phút) → gửi tôi `ddp_bench_bf16.json` để hoàn tất mục 13.1 + 13.5.
2. **Chốt cấu hình training chính thức** (sẵn sàng đề xuất 3 kịch bản ngân sách token khi bạn yêu cầu) — DDP 2-GPU, Dense 75.5M, bf16, global batch 16, ~23.6k tok/s.
3. **Trước run dài (8–12h):** chạy 1–2 giờ đầu với monitor; checkpoint interval 30–60 phút.
4. **Tùy chọn:** thêm `torch.cuda.empty_cache()` + logging VRAM reserved (không chỉ allocated) cho run dài — chỉ khi cần, không bắt buộc.

---

### Phụ lục: File & Lệnh

| File | Nội dung |
|---|---|
| `logs/ddp_stability_test/stability.jsonl` | 2667 entry (dữ liệu gốc — không sửa) |
| `logs/ddp_stability_test/summary.json` / `SUMMARY.md` | summary (regenerated, CPU-only) |
| `logs/ddp_stability_test/ckpt_mid.pt` | checkpoint 906 MB @ step 1409 |
| `logs/ddp_stability_test_run.log` | log torchrun (chứa traceback crash — đã fix) |
| `results/benchmark/ddp_check.json` | RCCL all_reduce value-verified |
| `results/benchmark/ddp_smoke.json` | gradient sync trực tiếp (post-fix) |
| `results/benchmark/gpu_check.json` | PCI mapping |
| `results/benchmark/orchestrator_dense_20261122_183340.log` | baseline single-GPU chính thức |
| `results/benchmark/ddp_final_audit_2026-11-22/` | **thư mục audit này** (report + benchmark output sau này) |

Lệnh đã chạy (audit): phân tích JSONL (python3, host), `rocm-smi --showuse --showmeminfo vram`, `docker ps`, đọc code + log. **Không chạy GPU** (audit CPU-only; benchmark blocked).
