# FINAL MASTER IMPLEMENTATION PLAN

Ngày: 2026-11-22. Trạng thái: **PLAN ONLY** — chưa implement, chưa chạy.
Quy ước: **ĐO** = đã đo thực tế · **EST** = ước tính · **GIẢ ĐỊNH** = cần verify/profiling.

---

## 1. 10-day schedule (ưu tiên Dense pretraining + đánh giá đầy đủ)

| Ngày | Việc | GPU | Approval gate | Ghi chú |
|---|---|---|---|---|
| **D1** | (Sau approval #2) **Bắt đầu download WikiText-103 sớm** (lớn); tokenizer comparison (8 metrics, cả 2 corpus — CPU) | không | **#2** | LLM server có thể chạy |
| **D2** | (ĐK) retrain BPE 32K mixed + re-tokenize toàn bộ (CPU); **đo T_wt103 thật → CHỐT MIX** (70/30 vs 80/20 vs capped); implement data mixing module + per-dataset tracking; `config/dense129.yaml`; smoke test 129M | ~1h | | GPU trống 1h |
| **D3** | Code fixes (checkpoint system + signal handling + mixing + MoE metrics + NIAH extensions + `infer_bench.py`); **BATCH SIZE MATRIX** (Dense 8→10; MoE-4 8; MoE-8 4 — tuần tự, GPU sạch, LLM server dừng) | ~4h | **#3** | Calibrate throughput 129M trước khi commit schedule |
| **D4–D6** | **DENSE 129M PRETRAINING — 3 NGÀY** (2.58B tokens = 2.04d expected + margin cho interruption/resume + mid-eval D5) | 3 ngày | **Ưu tiên #1 — KHÔNG HY SINH** | Checkpoint ~30 phút; monitor 1–2h đầu |
| **D7** | **DENSE FULL EVALUATION**: WikiText-2 PPL (final — reference benchmark, so sánh cross-paper; **không gọi độc lập với WT103**), NIAH matrix (1024/2048/4096 × depths × needle lengths 4/8/16 × cache on/off), KV cache profiling (TTFT/TPOT, context 128–4096, **prefill peak VRAM**) | ~8h | | |
| **D8–D9** | **MoE-4 (ưu tiên #2)**: benchmark (throughput + VRAM batch 8 + dispatch overhead) → train **budget giảm 1.5B** (≈1.3d ở ~13k tok/s — EST) + eval; extend toward 2.58B nếu xong sớm | 2 ngày | | Report honestly nếu budget < Dense |
| **D10** | **MoE-8 — CHỈ NẾU**: (a) MoE-4 xong, (b) VRAM batch 4 benchmark pass, (c) còn ≥24h → budget 0.75B, batch 4. **Nếu KHÔNG**: long-context zero-shot (RoPE 2×/4× + NIAH) + quantization quick study (FP8 support check + INT8 weight-only) + final report | ≤24h | | **Cắt MoE-8 trước, rồi mới giảm depth quantization** |

**Không hy sinh Dense pretraining để chạy đủ mọi thí nghiệm.** Nếu time tight: cắt MoE-8 → cắt quantization depth → giữ Dense + Dense eval + MoE-4.

## 2. Dependencies

```
Approval #1 (8 reports) ──► Approval #2 (download WT103 + tokenizer decision)
                              │
                              ▼
                          D2 (mixing + config + smoke)
                              │
                              ▼
                          D3 (code fixes + batch matrix) ──► calibrate throughput
                              │
                              ▼
                    D4–D6 (Dense 129M training)
                              │
                              ▼
                          D7 (Dense full eval)
                              │
                              ▼
                    D8–D9 (MoE-4) ──► D10 (MoE-8 conditional | long-context + quantization)
```

- D2 cần D1 (WT103 downloaded + tokenizer decision).
- D3 cần D2 (mixing module + config).
- D4 cần D3 (batch matrix → config final; code fixes → checkpoint/signal robust).
- D7 cần D4 (checkpoint final/best).
- D8 cần D7 (Dense baseline cho comparison).
- D10 cần D8 (MoE-4 xong) + VRAM benchmark pass.

## 3. Critical path

**D1 → D2 → D3 → D4–D6 (Dense 129M)** — đây là phần không thể cắt. MoE-4/D10 là optional-if-time.

## 4. Risks & mitigations

| # | Risk | Xác suất | Impact | Mitigation |
|---|---|---|---|---|
| 1 | GPU bị LLM server chiếm giữa training (đã xảy ra 3 lần) | Cao | Training dừng, mất time | Checkpoint ~30 phút + resume; monitor; yêu cầu owner giữ GPU trống 3 ngày |
| 2 | Throughput 129M estimate sai (14,670 EST) | Trung bình | Schedule lệch | D3 batch matrix calibrate trước khi commit |
| 3 | WT103 download lớn + chậm | Trung bình | D2 delay | Bắt đầu D1 sớm; fallback: chạy Dense trước với TinyStories-only, thêm WT103 sau (mixing module support) |
| 4 | MoE dispatch Python loop chậm hơn dự kiến | Trung bình | MoE-4/8 throughput thấp | Benchmark D8 trước khi commit training |
| 5 | RAM 14GiB không đủ (2 rank × dataloader workers) | Thấp | OOM host | Verify 2.6GB/run (ĐO — stability test); monitor |
| 6 | Disk đầy (568GB free — ĐO) | Thấp | Checkpoint fail | 5 kept ≤ 33GB; monitor |
| 7 | Overfitting WT103 (lặp 4.66–6.05× ở 70/30) | Trung bình | Val WT103 degrade | Mix 80/20 hoặc capped (D2 decision); monitor per-domain val |
| 8 | FP8/INT8 không support trên ROCm 10.2 | Cao | Quantization experiment fail | Verify support trước (NEEDS EXECUTION); fallback: document + fake-quant study |

## 5. Acceptance criteria (per phase)

| Phase | Pass criteria |
|---|---|
| D1–D2 | WT103 downloaded + manifest + SHA256; T_wt103 measured; mix decision documented; smoke 129M pass (1 step, shape + VRAM) |
| D3 | Batch matrix: ≥1 config pass (VRAM ≤ target, throughput recorded); code fixes: resume test pass (5/5 verify — `CHECKPOINT_AND_RECOVERY_PLAN.md` mục 8) |
| D4–D6 | 2.58B tokens processed; 0 OOM/NaN; checkpoint ~30 phút hoạt động; val loss giảm; best checkpoint saved |
| D7 | PPL WikiText-2 recorded; NIAH matrix complete; TTFT/TPOT + prefill peak VRAM recorded |
| D8–D9 | MoE-4 benchmark pass; 1.5B tokens processed; expert utilization/entropy/imbalance logged; val loss recorded |
| D10 | MoE-8 (nếu chạy): 0.75B tokens; HOẶC long-context + quantization results + final report |

## 6. What must be completed BEFORE official training (D4)

1. ✅ (D3) Batch size matrix → config final (batch, global batch, checkpoint interval).
2. ✅ (D3) Code fixes: checkpoint system (atomic + retention + RNG per-rank + full state), signal handling, data mixing module, resume test pass.
3. ✅ (D2) Mix ratio chốt (sau T_wt103 measured).
4. ✅ (D2) `config/dense129.yaml` + smoke test pass.
5. ✅ GPU trống 3 ngày (owner confirm).

## 7. What can be deferred

- MoE-8 (D10 conditional).
- Quantization depth (nếu D10 bận với MoE-8).
- Long-context 4096 (nếu 2048 đủ kết luận).
- Router init uniform (chờ phê duyệt — không block).

## 8. Approval gates (bắt buộc)

| Gate | Scope |
|---|---|
| **#1 (đã approve)** | Tạo 8 file Markdown — **DỪNG sau khi xong** |
| #2 | Download WT103 + tokenizer decision (retrain nếu metrics chứng minh) |
| #3 | Code fixes + batch matrix (GPU) |
| #4 | Training Dense 129M (3 ngày) |
| #5 | MoE-4 (2 ngày) |
| #6 (conditional) | MoE-8 |
| #7 | Evaluation D7/D10 |

**Không tự động chuyển sang gate tiếp theo.** Mỗi gate cần approval riêng của owner.
