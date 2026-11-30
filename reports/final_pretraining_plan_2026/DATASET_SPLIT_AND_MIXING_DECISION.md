# DATASET SPLIT & MIXING DECISION (read-only audit, 2026-11-23)

Labels: **FACT** · **MEASURED** · **ESTIMATE** · **NOT VERIFIED**.

## Split verification (from CURRENT_DATASET_FACTS.md)

| Dataset | Split | Documents | BPE tokens | File | SHA256 (16 hex) |
|---|---|---:|---:|---|---|
| TinyStories | Train | 1,781,213 | 387,626,502 | `data/tokenized/train.bin` | `859dd8f481ac353e` |
| TinyStories | Validation | 17,992 | 3,886,630 | `data/tokenized/val.bin` | `818c56a5b1a64484` |
| WikiText-103 | Train/Val/Test | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |

- Tokenizer: BPE vocab 32,768, trained on the TinyStories train corpus (**FACT**).
- Token counts measured with the current tokenizer (**FACT**).
- Duplicates: sha1 exact-match dedup at ingest (**FACT**). Leakage: structurally disjoint (document-level 99/1 split, val shard excluded, startup isolation check); sampled-fingerprint evidence only, not a full-overlap proof (**FACT** — the code states this caveat).
- **Decision: keep the official splits as-is. Do not train on val. WikiText-2 stays held out for final evaluation.**

## Mixing options — exact arithmetic

**Constraint (FACT):** WikiText-103 does not exist on disk and downloading is prohibited this round. Therefore **no mixing option is executable for the official run**; the options below are computed for the record and for a future round. WT103 token count is **NOT VERIFIED** — no 25B/30B assumption is used anywhere.

Sampling model (per PRETRAINING_STRATEGY.md): **with replacement** — when one dataset is exhausted it wraps (repeats) with a fresh shuffle; the other continues. Per-epoch exposure: TinyStories = 387.63M tokens/epoch (**FACT**); WT103 = NOT VERIFIED (cannot compute epoch-equivalents).

| Option | Budget | From TinyStories | From WT103 | TS epoch-equivalents | WT103 epoch-equivalents |
|---|---:|---:|---:|---:|---|
| A 50/50 | 1 B | 500 M | 500 M | 1.29× | NOT VERIFIED (needs measured WT103 count) |
| A 50/50 | 2.58 B | 1.29 B | 1.29 B | 3.33× | NOT VERIFIED |
| B 70/30 | 1 B | 700 M | 300 M | 1.81× | NOT VERIFIED |
| B 70/30 | 2.58 B | 1.806 B | 774 M | 4.66× | NOT VERIFIED |
| C 30/70 | 1 B | 300 M | 700 M | 0.77× | NOT VERIFIED |
| C 30/70 | 2.58 B | 774 M | 1.806 B | 2.00× | NOT VERIFIED |

(2.58 B = 128,994,048 × 20 = 2,579,880,960 tokens, rounded to 2.58 B. Option B at 2.58 B matches the strategy doc's table exactly: 1.806 B TS + 774 M WT103.)

**Shuffle & DDP rank separation (if mixing were implemented):** build a single mixed `.bin` (or a weighted-sampler over two `.bin`s); keep `DistributedSampler(num_replicas=2, rank, shuffle, seed=42)` so the two ranks receive disjoint shards of the same permutation (**FACT** — current mechanism, reusable).

## Recommendation

**For the official run: TinyStories only (no mixing)** — the only option executable under this round's constraints (no download, no new code). Option **B (70/30)** is the recommended target for a **future** round once WT103 is downloaded and tokenized: it matches the strategy doc's primary recommendation, keeps TS exposure at 4.66 epochs (2.58 B budget), and adds 774 M diverse tokens. Option A over-weights a NOT-VERIFIED dataset; Option C under-trains the story domain that the tokenizer was itself trained on (**FACT**: tokenizer trained on TinyStories train corpus — a 30/70 mix would train largely out-of-tokenizer-domain).
