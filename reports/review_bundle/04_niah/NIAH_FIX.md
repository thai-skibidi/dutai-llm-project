# NIAH FIX — RESULTS

Ngày: 2026-11-28. Trạng thái: **DONE** — 4 hạng mục fix + synthetic sanity test, 10/10 test PASS. Tiêu chí đánh giá **KHÔNG đổi**.

## 1. 4 hạng mục fix (trong `src/eval/niah.py`)

| # | Hạng mục | Fix |
|---|---|---|
| 1 | **RoPE flags** | Thêm `--rope-ext-factor` (default 1.0 = original) + `--rope-interpolation`. `apply_rope_extension()`: base scaling → recompute `inv_freq` từ `theta×factor`; PI → giữ `inv_freq` base, set `use_interpolation` + `ext_factor` (positions/factor ở forward). Factor=1.0 reproduce original (verified). |
| 2 | **Truncation check** | Thêm `prompt_truncated` (trước chỉ có `needle_truncated`). Case `invalid` nếu needle HAY prompt bị truncate — **không silently score**. |
| 3 | **Needle presence** | `needle_present`: verify needle token run là contiguous subsequence của input thực tế (sau tokenization + truncation). Assert trong test. |
| 4 | **Aggregation** | JSON output thêm `by_length` + `by_depth` (correct/wrong/invalid + accuracy per group). |

## 2. Status distinction (benchmark bug vs model capability)

| Status | Meaning | Count in accuracy? |
|---|---|---|
| `invalid` | needle/prompt truncated (benchmark issue) | ❌ excluded |
| `wrong` | model saw full input, did not return code (capability limit) | ✅ denominator |
| `correct` | model returned the code | ✅ numerator |

**Phân biệt rõ**: `invalid` = lỗi benchmark (không phải model sai); `wrong` = giới hạn năng lực base model.

## 3. Tiêu chí — KHÔNG đổi (minh bạch)

- Needle format: `The secret code is CODE-XXXXXX. Remember it.` (giữ nguyên)
- Prompt: `What is the secret code? Answer with the code only.` (giữ nguyên)
- Exact match của code (giữ nguyên)
- **Không điều chỉnh tiêu chí để làm đẹp kết quả.**

## 4. Tests (CPU) — 10/10 PASS

| Test | Kết quả |
|---|---|
| haystack reaches target length (existing) | ✅ PASS |
| decode from prompt len (existing) | ✅ PASS |
| needle not truncated (existing) | ✅ PASS |
| **base scaling factor=2.0 semantics** (a_ext(p)=a_orig(p)/2^(i/half)) | ✅ PASS |
| **interpolation factor=2.0 semantics** (PI@4096 = base@2048) | ✅ PASS |
| **factor semantics differ between methods** (BS vs PI khác nhau) | ✅ PASS |
| **apply_rope_extension on model** (fields + inv_freq) | ✅ PASS |
| **prompt truncation detected → invalid** | ✅ PASS |
| **needle present in input (synthetic sanity)** | ✅ PASS |
| **status distinction correct/wrong/invalid** | ✅ PASS |

## 5. Ý nghĩa factor=2.0 (verified, KHÔNG giả định 2 method giống nhau)

| Method | factor=2.0 meaning |
|---|---|
| **Base-Frequency Scaling** | `theta' = theta × 2`; angle at position p divided by `2^(i/half)` (low-freq band i=0 unchanged, high-freq compressed). **NOT a position rescaling.** |
| **Linear Position Interpolation** | positions divided by 2 at forward (position 4096 treated as 2048); `inv_freq` stays at base theta. **A position rescaling.** |

## 6. Files modified

| File | Action |
|---|---|
| `src/eval/niah.py` | **MODIFIED** — 4 fix + status + aggregation (criteria unchanged) |
| `tests/test_niah.py` | **EXTENDED** — 7 new tests (all PASS) |

## 7. Reproduce

```bash
docker exec dutai-llm bash -c "cd /workspace && python3 tests/test_niah.py"
# Run NIAH (GPU — user frees GPU):
docker exec dutai-llm bash -c "cd /workspace && python3 src/eval/niah.py --ckpt checkpoints/dense_129m_best.pt --tokenizer data/tokenizer/tokenizer.json --haystack data/corpus/train.txt --lengths 512 1024 2048 4096 --depths 0.1 0.25 0.5 0.75 0.9 --out logs/niah_dense.json"
```
