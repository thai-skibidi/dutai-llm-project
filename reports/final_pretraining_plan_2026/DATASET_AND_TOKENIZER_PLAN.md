# DATASET AND TOKENIZER PLAN

Ngày: 2026-11-22. Trạng thái: **PLAN ONLY** — chưa download, chưa tokenize, chưa retrain tokenizer.
Quy ước: **ĐO** = đã đo thực tế · **EST** = ước tính · **GIẢ ĐỊNH** = cần verify/profiling.

---

## 1. TinyStories (dataset hiện có — số liệu ĐO/verify)

| Hạng mục | Giá trị | Nguồn |
|---|---|---|
| Raw files | 4 parquet train shards + 1 parquet validation (`data/raw/`) | verify `ls` |
| Tổng docs | **1,799,205** = 1,781,213 train + 17,992 val | `data/corpus/manifest.json` |
| Tổng chars | 1,602,661,197 (1.6B) | manifest |
| **Tokens (ĐO)** | train **387,626,502** / val **3,886,630** (uint32 .bin) | `*.bin.meta.json` |
| Split | val_frac = 0.01, seed = 42 (document-level shuffle) | manifest |
| Dedup | sha1 exact-match (cross-file) | manifest + `ingest_local.py:187–190` |
| Cleaning | drop docs < 200 chars; normalize whitespace (`ingest_local.py:39–43`) | code |
| Tokenizer | BPE 32,768, byte-level, min_freq=2, 4 special tokens — **train trên TinyStories only** | `train_tokenizer.py` + verify `tokenizer.json` |
| Validation split | `val.bin` (3,886,630 tokens) — **không bao giờ vào training** | pipeline verify |

**Chất lượng/duplicates:** dedup sha1 exact-match đã áp dụng (manifest). Không có fuzzy dedup — ghi nhận (không chặn).

## 2. Document boundary & split isolation

**Hiện trạng (verify code `dataset.py:14–28`):** `MMapTextDataset` dùng **sliding window cố định** (block = `seq_len+1` tokens) trên stream token liên tục — **KHÔNG có document boundary**.

**Hành vi:**
- Sliding window **đi qua document boundary TRONG CÙNG SPLIT: CHẤP NHẬN** (chuẩn cho packed BPE pretraining — model học boundary như một transition token bình thường).
- Sliding window **KHÔNG BAO GIỜ đi qua train/validation/test boundary** — guarantee ở **cấp split**:
  - `tokenize_corpus.py` viết **1 `.bin` riêng cho mỗi input text** (train.txt → train.bin; val.txt → val.bin; test → test.bin riêng).
  - **Mỗi split phải có file token riêng, build chỉ từ text của split đó** — không được chỉ dựa vào "mỗi input text → 1 .bin" nếu input đó chứa nhiều split (yêu cầu bắt buộc cho pipeline WikiText-103: train/val/test tokenize thành 3 file riêng).
  - `MMapTextDataset` chỉ đọc **1 `.bin` duy nhất** → block nằm hoàn toàn trong 1 file → không sequence nào nối tokens của 2 splits.

**3 phương án EOS/document separator** (quyết định trước official training, sau D1–D2):

| Phương án | Mô tả | Chi phí | Khi dùng |
|---|---|---|---|
| **A (đề xuất chính)** | Giữ sliding window, không insert EOS — document rõ hành vi trong report | 0 (giữ pipeline) | Mặc định |
| B | Insert `<eos>` token tại document boundary khi tokenize (sửa `tokenize_corpus.py` encode per-document + append `<eos>`) | Re-tokenize toàn bộ (CPU, vài giờ); token count tăng nhẹ | Fallback nếu evaluation lộ boundary artifact (generation không dừng, loss boundary bất thường) |
| C | Document-aligned blocks (không window qua boundary, padding) | Lãng phí tokens (padding) — **không đề xuất** | — |

## 3. WikiText-103 (dataset bổ sung — pipeline reproducible)

**Trạng thái: KHÔNG CÓ trên máy** (verify: `find` toàn hệ thống 0 kết quả; `data/backup/enwikinews-*.xml.bz2` 47.5MB là enwikinews — **KHÔNG phải WikiText-103**).

**Size: UNVERIFIED — NEEDS EXECUTION (đo sau download + tokenize thực tế).**
- Dataset gốc (Merity et al. 2016, "Pointer Sentinel Mixture"): **128,063,253 word-level tokens** (tokenizer word-level của paper: lowercase, split whitespace), 2,590,340 unique word tokens.
- **BPE tokens (tokenizer 32K byte-level của chúng ta): CHƯA BIẾT.** BPE/word ratio 1.0–1.3 (→ T ≈ 128M–166M) = **sensitivity estimate only** — tokenizer hiện tại train trên TinyStories, fertility trên Wikipedia **chưa biết** → **KHÔNG dùng estimate để chốt sampling trước khi tokenize thực tế**.
- **Không dùng** các con số "hàng chục tỷ tokens" hay "100GB" làm fact (không có nguồn xác thực trong repo).

**Pipeline chuẩn bị (chưa chạy — chờ approval #2):**
1. **Download** từ HuggingFace (Wikitepth/Wikitext hoặc nguồn chính thức) — **ghi chính xác version/source URL/license** vào manifest.
2. **Giữ nguyên official train/validation/test splits** — không trộn splits.
3. **Test split: HOÀN TOÀN NGOÀI training và early stopping** (chỉ final evaluation nếu dùng).
4. Normalize text (kiểu `ingest_local.py:39–43`: whitespace, không phá nội dung).
5. Dedup sha1 (cross-article).
6. **Tokenize bằng tokenizer đã chọn** (hiện tại hoặc retrain — quyết định mục 5) → **3 file .bin riêng** (train/val/test) + `.meta.json` (token count) + **manifest + SHA256** của từng file.
7. **Đo T_wt103 thực tế** (word tokens + BPE tokens) → **chốt mix ratio** (mục 4).

## 4. Data mixing (weighted sampler)

**Định nghĩa (bắt buộc):** **1 epoch ≡ 1 lượt tiêu thụ toàn bộ TinyStories train split = 387.63M tokens từ TinyStories.**

**Mix 70/30** (phân tích chính): mỗi TS-epoch → tổng mixture = 387.63M/0.7 = **553.76M tokens** (TS 387.63M + WT103 166.13M).

**Bảng budget (129M, expected throughput 14,670 tok/s — EST; conservative 13,500; optimistic 15,500):**

| Budget | TS tokens | WT103 tokens | **Tổng** | Thời gian (exp/cons/opt) | **Lặp WT103** (WT103 tokens / T; T ≈ 128M–166M — sensitivity EST) |
|---|---|---|---|---|---|
| 1 epoch | 387.63M | 166.13M | 553.76M | 10.5h / 11.4h / 9.9h | **1.00–1.30×** |
| 3 epoch | 1.163B | 498.4M | 1.661B | 31.5h / 34.1h / 30.3h | **3.01–3.90×** |
| 5 epoch | 1.938B | 830.7M | 2.769B | 52.4h / 56.8h / 49.7h | **5.00–6.49×** |
| 6 epoch | 2.326B | 996.8M | 3.323B | 63.1h / 68.5h / 59.9h | **6.00–7.80×** |
| 7 epoch | 2.713B | 1.163B | 3.877B | 73.8h / 79.9h / 69.7h | **7.00–9.09×** |
| **Chinchilla 20 tok/param (reference) = 2.58B** | **1.806B** (4.66 epoch) | **774M** | **2.58B** | **2.04d / 2.22d / 1.93d** | **4.66–6.05×** |
| 8-day | 7.098B (18.3 epoch) | 3.042B | 10.14B | 8d / 8.7d / 7.9d | 18.3–23.7× |
| 10-day | 8.869B (22.9 epoch) | 3.801B | 12.67B | 10d / 10.8d / 9.8d | 22.9–29.7× |

**Hệ quả (70/30, budget 2.58B): WT103 lặp ≈ 4.66–6.05 lần — không thể bỏ qua.**

**So sánh 3 phương án mix (budget 2.58B):**

| Mix | TS tokens (epoch) | WT103 tokens | Lặp WT103 (T ≈ 128M–166M) | Đánh giá |
|---|---|---|---|---|
| 50/50 | 1.29B (3.33 epoch) | 1.29B | 7.77–10.08× | WT103 lặp nhiều nhất; pha loãng domain chính |
| **70/30** | **1.806B (4.66 epoch)** | **774M** | **4.66–6.05×** | Cân bằng; WT103 lặp 5–6 lần |
| **80/20 (đề xuất)** | 2.064B (5.32 epoch) | 516M | **3.11–4.03×** | Giảm lặp WT103; domain chính dominant |
| (c) Capped supplement | 100% TS sau cap | ≤ 2× size WT103 (≈256M–332M) | ≤ 2× | Kiểm soát chặt lặp; WT103 là supplement |

**Quyết định mix: CHỐT SAU KHI ĐO T_wt103 THỰC TẾ (D1–D2).** Đề xuất mặc định: **80/20 hoặc capped supplement** (giữ lặp WT103 ≤ ~4 passes). 20 tokens/param là **reference, không phải yêu cầu bắt buộc** — budget cuối có thể 2.58B hoặc extend 5–6 epoch nếu validation còn cải thiện.

**Sampler design (module mới `src/data/mixture.py` — chưa implement):**
- **Per-epoch block list**: mỗi corpus lặp `ceil(target_tokens / corpus_blocks)` lần (cap), gán block-id (corpus, index); **shuffle seed 42** → index space hỗn hợp.
- **DistributedSampler shard** index space (verify: `drop_last=True` → zero overlap giữa ranks — test: 50/50, union=100/100) → mỗi rank nhận block **không chồng lấp**.
- **Track tokens consumed per dataset** (JSONL: `ts_tokens`, `wt103_tokens` mỗi log interval) → epoch-equivalent báo **riêng per dataset**.
- Sampling **with replacement** (khi corpus lặp) → **không gọi repeated samples là "unique training tokens"**; unique exposure ≈ min(tokens consumed, corpus size).
- **Leakage prevention:** validation/test không bao giờ vào training stream (file .bin riêng per split — mục 2); tokenizer training corpus policy: tokenizer hiện tại train trên TinyStories train only (val/test không dùng) — ghi rõ trong manifest.

## 5. Tokenizer audit & decision

**Hiện trạng (verify):** BPE 32,768, byte-level, min_freq=2, 4 special tokens (`<unk>/<bos>/<eos>/<pad>` = 0–3), **train trên TinyStories only** (`train_tokenizer.sh` → `data/corpus/train.txt`). Model `vocab_size` coupled qua **config** (32,768), không tự đọc từ tokenizer file.

**Fertility nhanh (context only — KHÔNG phải kết luận):** wiki-like sample 4.07 bytes/token vs story sample 4.23 bytes/token — sample quá nhỏ, **không đủ kết luận** tokenizer có biểu diễn tốt Wikipedia không.

**Kế hoạch so sánh controlled (D1–D2, CPU — chưa chạy):**
1. Train BPE 32K **mới** trên mixed corpus (70/30 hoặc 80/20, sample ~500M tokens) — `train_tokenizer.py` (tăng `--text` sang file mixed).
2. Đo **8 metrics trên CẢ 2 corpus** (TinyStories + WikiText-103 sau download):
   (1) tokens/word · (2) bytes/token · (3) compression ratio · (4) byte-fallback rate · (5) rare-word & punctuation handling · (6) vocabulary coverage per corpus · (7) tokenization throughput · (8) vocabulary distribution per corpus.
3. **Decision:**
   - **Keep** tokenizer hiện tại nếu metrics không cho thấy cải thiện measurable trên WT103 (fertility WT103 trong tolerance).
   - **Retrain** nếu có cải thiện measurable (bytes/token WT103 giảm ≥ ~5% mà không ảnh hưởng xấu đến TinyStories).
   - **Không tự động expand vocabulary** (48K chỉ nếu có lý do memory/model design — mặc định: KHÔNG).
4. **Nếu retrain:** re-tokenize **toàn bộ** data (CPU, vài giờ); **new embedding/LM head init**; **checkpoint cũ KHÔNG tương thích** (vocab mapping khác) — ghi rõ trong manifest; tạo **tokenizer version manifest + SHA256** (version, corpus, vocab size, special tokens, hash file).

## 6. Dataset thứ ba — đánh giá

**Kết luận: KHÔNG đề xuất dataset thứ ba.**
- TinyStories (story generation, domain chính) + WikiText-103 (general knowledge/encyclopedic) đã phủ 2 domain mục tiêu.
- C4/FineWeb-Edu subset: chi phí preprocess lớn (hàng trăm GB, hàng giờ CPU), **pha loãng 2 domain mục tiêu**, không phục vụ trọng tâm đề tài (hiệu năng phần cứng, kiến trúc thưa, long context), làm phức tạp tokenizer + evaluation.
- `enwikinews` (47.5MB, đã có trong `data/backup/`): quá nhỏ, không đáng thêm.

## 7. Vấn đề còn tồn tại (UNRESOLVED)

1. **T_wt103 (BPE tokens): chưa biết** — cần download + tokenize (approval #2).
2. **Overlap 10-gram WT103-train vs WT2 val/test: chưa đo** — WT2 & WT103 cùng nguồn Wikipedia; WT2 là reference benchmark (so sánh cross-paper), **không phải benchmark độc lập với WT103** — cần đo overlap để report caveat (NEEDS EXECUTION sau khi có WT103).
3. **Fertility tokenizer trên Wikipedia: chưa đo** — BPE/word ratio 1.0–1.3 chỉ là sensitivity estimate.
4. **Mix ratio cuối: chưa chốt** — chờ T_wt103 (mặc định 80/20 hoặc capped).
