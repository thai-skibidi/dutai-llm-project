# CURRENT DATASET FACTS (read-only audit, 2026-11-23)

Labels: **FACT** = confirmed from source/artifact · **MEASURED** = runtime result · **ESTIMATE** = calculation · **NOT VERIFIED** = no evidence.

## 1. What training actually reads

**FACT** — `config/dense_129m.yaml` → `train_bin: data/tokenized/train.bin`, `val_bin: data/tokenized/val.bin`.
`src/train.py` loads them via `MMapTextDataset(path, seq_len)` (memory-mapped uint32, `src/data/dataset.py`). Nothing else is read for training.

## 2. Exact paths

| Role | Path | Size | SHA256 (full) |
|---|---|---:|---|
| Train | `data/tokenized/train.bin` | 1,550,506,008 B | `859dd8f481ac353ee0e53b66900145cf1209b9b80c0bc4a114ff6571b200ca1b` |
| Validation | `data/tokenized/val.bin` | 15,546,520 B | `818c56a5b1a64484ca34cac7823eefa5c4e4f2283dbf4d54c7e968cce0b8314c` |
| Tokenizer | `data/tokenizer/tokenizer.json` | 2,324,393 B | `3d8325885c89c42c...` (first 16 hex) |
| Corpus manifest | `data/corpus/manifest.json` | 807 B | `500276417d7540cb...` (first 16 hex) |

## 3. Is it TinyStories only?

**FACT — YES, 100% TinyStories.** `data/corpus/manifest.json` lists exactly 4 train parquet shards (`train-00000..00003-of-00004-*.parquet`, 1,781,213 docs, 1.58B chars) + 1 validation shard (`validation-00000-of-00001-*.parquet`, 17,992 docs) listed under `excluded_from_training`. No other source file appears in the manifest.

## 4. WikiText-103 on disk?

**FACT — NOT AVAILABLE.** A filesystem search for `*wt103*` / `*wikitext-103*` / `*wikitext103*` returns nothing. `data/backup/enwikinews-latest-pages-articles.xml.bz2` is a **Wikinews** dump (not WikiText-103) and sits in `backup/` — `ingest_local.py` only reads `data/raw/`, so it was never ingested. **Not tokenized, no artifact exists.** Any WT103 token count is NOT VERIFIED and must not be assumed (the strategy doc's "T ≈ 128M–166M" is explicitly a sensitivity estimate, not a measurement).

## 5. Data mixing implementation?

**FACT — NONE EXISTS.** `MMapTextDataset` reads a single `.bin`; `make_dataloader` / `DistributedSampler` operate on one dataset object. No mixing code exists in `src/`. Any mixing option (A/B/C) would require new code (not applied in this audit round).

## 6. How the loader reads train/val separately

**FACT** — separate `.bin` files, memory-mapped (`np.memmap`, mode "r"), never fully loaded into RAM. Train and val are distinct files with distinct sampled fingerprints (checked at startup by `verify_split_isolation`, all ranks, abort-all on failure).

## 7. Can val/test leak into training?

**FACT — no structural path.** (a) Document-level 99/1 split with seed 42 (`ingest_local.py`); (b) the TinyStories validation parquet is in `excluded_from_training`; (c) `verify_split_isolation` runs at startup on all ranks and aborts all ranks on failure; (d) WikiText-2 (`data/eval/wikitext2/`) is not referenced by any config. Caveat (stated by the code itself): the isolation check is sampled-fingerprint evidence, **not** a proof of full non-overlap — but the split is structurally disjoint by construction.

## 8. Random / sequential / sliding window / packed?

**FACT** — the `.bin` is a flat token stream; `MMapTextDataset` yields **sequential, non-overlapping** blocks of `seq_len+1` tokens (`start = idx * block_len`). Not a sliding window, not packed sequences with explicit boundaries. Access order is **randomized**: single-GPU via a seeded `torch.Generator` shuffle (state checkpointed); DDP via `DistributedSampler(shuffle=True, seed=42)`.

## 9. Document boundaries?

**FACT — NONE.** `tokenize_corpus.py` encodes 1,000,000-char chunks of the corpus text; documents are separated only by the tokens of `"\n\n"`. There is no EOS/boundary token. Sequences cross document boundaries freely.

## 10. Do the two DDP ranks get different samples?

**FACT — YES.** `DistributedSampler(num_replicas=world, rank=rank, shuffle=True, seed=42, drop_last=True)` (`src/train.py`) gives each rank a disjoint shard of the same permutation.

## 11. When the dataset is exhausted, does the sampler repeat?

**FACT — YES, with a fresh shuffle.** On `StopIteration`, the loop increments `sampler_epoch`, calls `train_sampler.set_epoch(epoch)` (new permutation), and restarts the iterator. Sampling is effectively **with replacement** across epochs (the strategy doc explicitly says repeated samples must not be called "unique tokens").

## 12. Does resume restore the exact data position?

**FACT + MEASURED — YES (position), documented NOT bit-exact.** The checkpoint stores `sampler = {epoch, epoch_start_step, batches_in_epoch}` (direct counter, robust to epoch-boundary straddling) and the single-GPU data-generator state; resume restores both. Runtime-verified in run `gpu-pilot-20261123-180443`: counters continued 121→130 with loss continuity. Caveat: per-rank RNG for ranks absent from the checkpoint is not restored (documented in `src/train.py` module docstring).

## Tokenizer

**FACT** — `data/tokenizer/tokenizer.json`, BPE, **vocab 32,768**, trained on `data/corpus/train.txt` (the TinyStories train corpus) by `src/tokenizer/train_tokenizer.py` (per `scripts/train_tokenizer.sh`). The `.bin` token counts (387,626,502 / 3,886,630) were produced by `tokenize_corpus.py` with this same tokenizer — i.e., counts are measured with the current tokenizer, not an external one.

## Split & token-count table

| Dataset | Split | Documents | BPE tokens | File path | SHA256 (first 16 hex) |
|---|---|---:|---:|---|---|
| TinyStories | Train | 1,781,213 | 387,626,502 | `data/tokenized/train.bin` | `859dd8f481ac353e` |
| TinyStories | Validation | 17,992 | 3,886,630 | `data/tokenized/val.bin` | `818c56a5b1a64484` |
| WikiText-103 | Train | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| WikiText-103 | Validation | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| WikiText-103 | Test | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| WikiText-2 (eval only) | valid/test | n/a | n/a (not tokenized for training) | `data/eval/wikitext2/wiki.valid.txt` / `wiki.test.txt` | not computed (eval-only, unchanged) |

Duplicate handling: sha1 exact-match dedup at ingest (**FACT**, manifest). No duplicate/leakage evidence beyond the sampled-fingerprint check (see §7 caveat).
