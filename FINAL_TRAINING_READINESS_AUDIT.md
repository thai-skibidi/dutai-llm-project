# FINAL TRAINING READINESS AUDIT

Ngày: 2026-11-22. Trạng thái: CHUẨN BỊ — chưa chạy test, chưa training chính thức.

## 1. Bằng chứng đã có (PASS)

| Hạng mục | Bằng chứng | Trạng thái |
|---|---|---|
| GPU mapping | `gpu_check.json` + lspci + /dev/dri/by-path: PyTorch[0]=PCI 03:00.0, PyTorch[1]=PCI 07:00.0 (2× RX 9060 XT), PyTorch[2]=PCI 1B:00.0 (iGPU Raphael) | ✅ |
| RCCL distributed communication | `ddp_check.json`: all_reduce **kiểm chứng giá trị** 2/2 ranks (11–17ms), matmul+backward OK, P2P=True, iGPU excluded (visible_devices=2) | ✅ |
| Unit tests | 8/8 PASSED (RMSNorm, RoPE, Attention+GQA+cache, SwiGLU, MoE, KVCache, Model+loss alignment, InferenceEngine) | ✅ |
| Single-GPU pilot (baseline) | Dense bf16: **12,313 tok/s**, fp32: 8,538 tok/s; soak 45 phút 4,043 steps ổn định; VRAM peak 4.44GB; không OOM/NaN | ✅ |
| DDP chạy được (ban đầu) | Run 220 steps: loss 9.98→5.16, 25.39k tok/s global (~12.7k/GPU ≈ 2× single-GPU) — ⚠ **chưa phải đo sạch** (chạy chung GPU với LLM server) | ⚠ |
| Tokenizer | BPE 32K, roundtrip 100%, special tokens OK | ✅ |
| Data | 387.626M tokens train / 3.887M val (99/1, dedup sha1, manifest) | ✅ |
| WikiText-2 (eval) | test + valid đã tải, không nằm trong training | ✅ |

## 2. Chưa có bằng chứng (cần test trước khi training)

| Hạng mục | Trạng thái | Cách kiểm chứng |
|---|---|---|
| **DDP smoke 1 bước + gradient sync** | ❌ `ddp_smoke.json` chưa tồn tại | `scripts/ddp_smoke.py` (sẵn sàng) |
| **DDP stability 30 phút** | ❌ chưa chạy | `scripts/ddp_stability.py` (sẵn sàng) |
| **DDP benchmark so sánh** | ❌ chưa chạy (run 220-step chưa sạch) | `scripts/ddp_bench.py` (sẵn sàng) |
| **Checkpoint/resume trong DDP** | ⚠ code có (train.py + stability Phase B) nhưng **chưa thử thực tế** | Phase B của stability test |
| **Validation loss pipeline** | ⚠ code có (compute_val_loss, đã fix alignment) chưa chạy trên pipeline cuối | stability test @50% |
| **WikiText-2 PPL** | ⚠ script sẵn (đã fix alignment) — cần model đã train | chạy sau training |
| **VRAM DDP sạch** | ⚠ số 12.29GB/GPU từ run chung GPU — **không tin cậy** | stability test (GPU trống) |

## 3. Audit training readiness (theo mục 5)

| Component | Trạng thái | Ghi chú |
|---|---|---|
| Validation loss | ✅ code + val split 3.89M tokens | chạy ở stability test @50% |
| WikiText-2 PPL | ✅ script `eval/ppl.py` (alignment đã fix + shape assert) | chạy sau training |
| Checkpoint/resume | ⚠ implement (train.py) — **chưa verify thực tế** | stability Phase B verify |
| Optimizer | ✅ AdamW (β 0.9/0.95, wd 0.1) | |
| LR scheduler | ✅ warmup 500 + cosine → 1e-5 | `lr_at()` |
| Gradient clipping | ✅ clip 1.0 | |
| Dataset split | ✅ 99/1, seed 42, dedup sha1, manifest | WikiText-2 không trong training |
| Token budget | ✅ **387.6M tokens** khả dụng | chưa chốt ngân sách |
| Loss alignment | ✅ fix + unit test (`test_loss_alignment_causal`) | logits[t] ↔ token t+1 |
| GPU monitoring | ✅ fix parser + `monitoring_unavailable` flag | rocm-smi trong container hoạt động |

## 4. Đề xuất cấu hình training chính thức (CHƯA CHỐT — chờ user)

Dựa trên số liệu đã đo (single-GPU sạch + DDP ban đầu):

| Hạng mục | Đề xuất | Lý do |
|---|---|---|
| Mode | **DDP 2 GPU** (nếu stability test PASS) | 25.4k tok/s global ≈ 2× single; VRAM 12.3GB/GPU fit 16GB |
| Fallback | Single-GPU (12.3k tok/s) nếu DDP không ổn định | baseline đã đo sạch |
| Precision | bf16 | 12.3k vs 8.5k tok/s (fp32), ổn định trong soak 45' |
| Model | Dense 75.5M → MoE-4 113.3M → MoE-8 188.8M (active 75.5M) | fair: MoE active = Dense |
| Global batch | 16 (DDP) / 8 (single) — **ghi rõ khi so sánh** | không âm thầm nhân đôi |
| Seq | 1024 | đã benchmark |
| Token budget | **chờ benchmark DDP sạch + stability PASS** | 3 kịch bản sau đó |
| Checkpoint | mỗi 1,000 steps + final | resume-ready |
| Validation | mỗi 500 steps | |

## 5. Thứ tự các bước còn lại (đề xuất)

1. **User giải phóng GPU** (dừng LLM server).
2. `ddp_smoke.py` (1 phút) — gradient sync + VRAM sạch.
3. `run_ddp_stability.sh` (35 phút) — stability + checkpoint/resume + val loss.
4. `run_ddp_bench.sh` (~10 phút) — benchmark so sánh chính thức.
5. Tôi phân tích 3 file kết quả → **3 kịch bản ngân sách token** + cấu hình chính thức.
6. User chốt → training chính thức (Dense → MoE-4 → MoE-8).

## 6. Rủi ro đã biết

1. **Docker daemon restart** (3 lần: 16:42, 21:04, ...) kill container — training dài cần giám sát + resume (checkpoint mỗi 1000 steps).
2. **LLM server tự khởi động lại** giữa các test → OOM (đã xảy ra 2 lần) — cần đảm bảo GPU trống suốt test.
3. **VRAM DDP 12.29GB/GPU** (chưa verify sạch) — nếu đúng, MoE-8 (340M params → optimizer states ~2.7GB) vẫn fit 16GB nhưng cần verify.
4. **RAM 14Gi không swap** — dataloader streaming OK (2.6GB), nhưng không chạy thêm process nặng.
