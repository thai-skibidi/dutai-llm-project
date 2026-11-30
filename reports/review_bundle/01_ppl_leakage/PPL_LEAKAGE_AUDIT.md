# PPL VERIFICATION & DATA LEAKAGE AUDIT

Ngày: 2026-11-28. Trạng thái: **DONE** — verified bằng code chạy thực tế (CPU, không GPU).

## 1. PPL computation verification (`src/eval/ppl.py`)

**Thuật ngữ đúng: non-overlapping chunks, context=1024, stride=1024** (không phải "sliding window").

| # | Check | Kết quả | Bằng chứng |
|---|---|---|---|
| 1 | Chunking: non-overlapping, context=1024, stride=1024 | ✅ PASS | `verify_ppl.py` CHECK 1: starts=[0, 1024], chunk i = [i×1024, (i+1)×1024+1) |
| 2 | Shifted targets: tgt[i] = token[i+1] | ✅ PASS | CHECK 2: verify tất cả 1024 positions |
| 3 | Special tokens (BOS/EOS) | ✅ PASS | Tokenizer KHÔNG có special tokens (encode với/không special cho kết quả giống nhau); `ppl.py` dùng `add_special_tokens=False` |
| 4 | Padding | ✅ PASS | Không có padding — mỗi chunk là slice liên tục của token stream (không pad) |
| 5 | CE correctness: manual float64 numpy vs torch | ✅ PASS | CHECK 4: torch CE = 0.968204, manual numpy float64 = 0.968209, max per-token diff = 4.13e-05 (trên 2048-token sample từ test.bin, model dense_129m_best trên CPU) |
| 6 | Token đầu/cuối đoạn | ✅ PASS | Token đầu chunk (trừ chunk 0) được evaluate với context trong-chunk chỉ (chuẩn cho chunk-based PPL, không cross-chunk context); token cuối chunk: tgt bao gồm token 1025 (predicted từ 1024 context) |
| 7 | Last partial chunk weighting | ⚠️ Minor bug (impact negligible) | `ppl.py` nhân `loss × seq_len (1024)` và `total_tokens += 1024` cho chunk cuối dù chunk ngắn hơn. Quantified (CHECK 5): worst case 1 chunk 499-token lệch 0.689% PPL; với file thật (hàng nghìn chunks) impact < 0.01%. **Không sửa** (giữ code gốc, ghi nhận trong report) |

**Kết luận: PPL computation ĐÚNG** (non-overlapping chunks, context=1024, stride=1024, shifted targets, no special tokens, no padding). Manual cross-check khớp torch trong 4e-05.

## 2. Data leakage audit

### 2.1. val.bin — KHÔNG phải independent test set

- `val.bin` (3,886,630 tokens, 17,992 docs) = 1% random split (seed=42) của 4 train parquets.
- **ĐÃ DÙNG CHO EARLY STOPPING** (val loss trajectory trong JSONL, ES trigger ở cả Dense và MoE).
- **Report đúng: "validation PPL (used for ES)"** — KHÔNG gọi là independent test set.

### 2.2. Independent test split — ĐÃ TẠO (mới)

**Nguồn:** `data/raw/validation-00000-of-00001-869c898b519ad725.parquet` (21,990 rows) — file này **excluded_from_training** theo corpus manifest (không trong train.txt, không trong val.txt, không dùng cho ES).

**Pipeline** (giống hệt `ingest_local.py`): normalize → filter <200 chars → sha1 dedup.

**Verification (2 checks, chạy thực tế):**

| Check | Kết quả |
|---|---|
| 1. Reproduce train/val pool từ 4 train parquets (same pipeline) | ✅ **1,799,205 docs = manifest exact** (pipeline reproduced exactly) |
| 2. Disjointness: test sha1 ∩ pool sha1 | ⚠️ **6,601 exact duplicates** (30% của 21,989 docs sau dedup) → **FILTERED OUT** |

**Kết quả sau filtering:**
- `data/corpus/test.txt`: **15,388 docs, 12.91M chars** (zero exact-duplicate overlap với train+val pool)
- `data/tokenized/test.bin`: **3,126,160 tokens** (tokenize bằng `tokenize_corpus.py`, cùng tokenizer)
- `data/corpus/test_manifest.json`: manifest đầy đủ (source, docs, filtered count, disjointness proof)

**Phạm vi độc lập:**
- **Document-level: độc lập** (zero exact sha1 overlap với train+val — verified).
- **Near-duplicate (fuzzy): KHÔNG ruled out** — TinyStories là generated data, có thể có story tương tự (không exact) giữa splits. Cùng caveat như split gốc (manifest: "sampled-fingerprint evidence only, not a full-overlap proof").
- **Tokenizer scope:** tokenizer BPE 32K train trên corpus train (4 train parquets) — test docs (validation parquet) **không trong corpus train** → tokenizer chưa thấy test docs (independent ở document level).

### 2.3. WikiText-2

- `data/eval/wikitext2/wiki.test.txt` — **hoàn toàn out-of-domain** (không train, không val, không tokenizer domain).
- **Giữ làm out-of-domain reference** — report riêng, không trộn với in-domain PPL.

## 3. Reporting terms (bắt buộc dùng trong report cuối)

| Metric | Term đúng |
|---|---|
| PPL trên val.bin | **"validation PPL (used for ES)"** |
| PPL trên test.bin (mới) | **"independent test PPL"** (document-level disjoint, fuzzy overlap not ruled out) |
| PPL trên WikiText-2 | **"out-of-domain reference PPL"** |

## 4. Files created/modified

| File | Action |
|---|---|
| `src/data/make_test_split.py` | **NEW** — tạo test split + verification (reproduce pool + disjointness check) |
| `src/eval/verify_ppl.py` | **NEW** — PPL verification (7 checks, CPU) |
| `data/corpus/test.txt` | **NEW** — 15,388 docs (independent test split) |
| `data/corpus/test_manifest.json` | **NEW** — manifest test split |
| `data/tokenized/test.bin` | **NEW** — 3,126,160 tokens |
| `data/corpus/train.txt`, `val.txt`, `manifest.json` | **UNCHANGED** (verified: pool reproduced exactly) |
| `data/tokenized/train.bin`, `val.bin` | **UNCHANGED** |

## 5. Reproduce

```bash
# Test split (CPU, ~5 min):
docker exec dutai-llm bash -c "cd /workspace && python3 src/data/make_test_split.py"
# Tokenize (CPU, ~2 min):
docker exec dutai-llm bash -c "cd /workspace && python3 src/data/tokenize_corpus.py --text data/corpus/test.txt --tokenizer data/tokenizer/tokenizer.json --out data/tokenized/test.bin"
# PPL verification (CPU, ~10 min):
docker exec dutai-llm bash -c "cd /workspace && python3 src/eval/verify_ppl.py"
```
