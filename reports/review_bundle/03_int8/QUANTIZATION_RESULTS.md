# INT8 QUANTIZATION — RESULTS

Ngày: 2026-11-28. Trạng thái: **DONE (CPU)** — module + tests + quantize + PPL degradation. VRAM/throughput measurement → GPU phase (user frees GPU).

## 1. Method

**INT8 weight-only, symmetric, per-channel:**
```
scale[c] = max(|W[c, :]|) / 127          (per output channel c)
Q[c, :] = round(W[c, :] / scale[c]).clamp(-127, 127).int8
Dequant: W_hat[c, :] = Q[c, :] * scale[c]
```
- Symmetric: zero_point = 0. Per-channel: 1 scale per output row.
- Scope: all 2D `*.weight` (Linear + embedding) quantized; 1D (RMSNorm gamma) passthrough.
- Max quantization error/element: scale[c]/2 = max(|W[c]|)/254.

## 2. Unit tests (CPU) — 8/8 PASS

| Test | Kết quả |
|---|---|
| Round-trip error bound (≤ max\|W\|/254) | ✅ PASS (max_err=3.589e-04 ≤ bound 3.593e-04) |
| Per-channel scale (10x ratio verified) | ✅ PASS |
| Save/load equivalence (bitwise) | ✅ PASS |
| Size reduction (< 0.30x) | ✅ PASS (ratio=0.2507) |
| Determinism (bitwise) | ✅ PASS |
| Passthrough bitwise (1D norm) | ✅ PASS |
| Zero-row edge case (no NaN/Inf) | ✅ PASS |
| Checkpoint pipeline (report fields) | ✅ PASS (ratio=0.2835) |

## 3. Real checkpoint quantization (measured)

**IMPORTANT — tensor payload size vs actual file size (DISTINCT):**
- The "size" numbers below are **tensor payload sizes** (`sum(element_size × numel)`,
  i.e. the raw weight bytes), NOT the on-disk file size. `measure_size()` in
  `quantize.py` computes the payload, not the file size.
- The **4.0x** ratio is the **weight-payload compression** (fp32 → int8 = 4x).
- The on-disk file-size reduction is LARGER (≈10x) but is **inflated** because the
  original checkpoint includes the AdamW optimizer state (2 momentum buffers per
  param) while the INT8 weight-only checkpoint does NOT. The weight-only
  compression is 4.0x; the extra factor comes from dropping the optimizer state.

| Model | Quantized | Passthrough | Payload orig | Payload quant | **Payload ratio** | File orig | File quant | Max err | Mean err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense 129M (`dense_129m_best`) | 86 | 25 | 588.1 MB | 147.8 MB | **0.2512 (4.0x)** | 1548.1 MB | 154.98 MB | 0.00178 | 0.000320 |
| MoE-4 (`moe4_best`) | 138 | 49 | 528.1 MB | 132.6 MB | **0.2513 (4.0x)** | 1359.6 MB | 139.28 MB | 0.00203 | 0.000364 |

**Weight-payload reduction: 4.0x** (int8 + scales + passthrough vs fp32). Output:
`checkpoints/dense_129m_best_int8.pt`, `checkpoints/moe4_best_int8.pt`.

## 4. PPL degradation (measured, CPU, independent test set)

Sample: 8192 tokens từ `data/tokenized/test.bin` (independent test set). Both models fp32 (isolates quantization error, no precision confound).

| Model | PPL original (fp32) | PPL quantized (int8→fp32) | **Degradation** |
|---|---:|---:|---:|
| Dense 129M | 2.6393 | 2.6398 | **+0.0005 (+0.020%)** |
| MoE-4 | 2.7397 | 2.7396 | **−0.0002 (−0.006%)** |

**Kết luận: INT8 weight-only gây degradation PPL negligible** (≤ 0.02%) — model quality gần như không đổi.

## 5. Three inference modes (DISTINCT — không trộn lẫn)

| Mode | Description | Benefit | Cost | Status |
|---|---|---|---|---|
| **storage-only** | int8 file → dequant to bf16/fp32 → normal inference | Storage/transfer compression 4x (weight payload) | None (dequant at load) | ✅ **Implemented + measured** (payload size, PPL degradation) |
| **vram-resident** | int8 weights kept in VRAM, dequant per-layer per-forward | (potential) VRAM reduction for weights | Dequant overhead (typically slower) | ❌ **NOT implemented** — no dequant-at-forward runtime exists in `src/model/` or `src/generate.py` (verified by search). The `src/quant/` module provides the quantize/dequantize primitives, but NO code path keeps int8 weights resident in VRAM. **Do NOT claim a VRAM reduction** (no implementation, no measurement). |
| **int8-compute** | INT8 GEMM | Compute speedup | — | ❌ **NOT AVAILABLE on gfx1200** (no INT8 GEMM kernel in ROCm 10.2) — **do NOT claim compute speedup** |

**Scope statement (honest):** Only **storage-only** INT8 weight quantization is
implemented and measured (weight-payload size 4.0x + PPL degradation ≤ 0.02%).
There is **no vram-resident INT8 runtime** and **no INT8 compute**. No VRAM
reduction or throughput benefit is claimed or measured.

**FP8:** chưa triển khai (không có FP8 GEMM kernel cho gfx1200 → chỉ software
dequant, không có hardware acceleration; không trì hoãn hạng mục chính).

## 6. Files created

| File | Action |
|---|---|
| `src/quant/__init__.py` | **NEW** |
| `src/quant/quantize.py` | **NEW** — quantize/dequantize/save/load/measure/quantize_checkpoint |
| `tests/test_quant.py` | **NEW** — 8 tests (all PASS) |
| `src/eval/quant_ppl.py` | **NEW** — PPL degradation measurement |
| `checkpoints/dense_129m_best_int8.pt` | **NEW** (147.8 MB) |
| `checkpoints/moe4_best_int8.pt` | **NEW** (132.6 MB) |
| `checkpoints/dense_129m_best.pt`, `moe4_best.pt` | **UNCHANGED** (originals intact) |

## 7. Reproduce

```bash
# Unit tests (CPU):
docker exec dutai-llm bash -c "cd /workspace && python3 tests/test_quant.py"
# Quantize a checkpoint (CPU):
docker exec dutai-llm bash -c "cd /workspace && python3 src/quant/quantize.py --ckpt checkpoints/dense_129m_best.pt --out checkpoints/dense_129m_best_int8.pt"
# PPL degradation (CPU, ~5 min):
docker exec dutai-llm bash -c "cd /workspace && python3 src/eval/quant_ppl.py --ckpt checkpoints/dense_129m_best.pt --quant checkpoints/dense_129m_best_int8.pt --config config/dense_129m.yaml --tokens 8192"
```
