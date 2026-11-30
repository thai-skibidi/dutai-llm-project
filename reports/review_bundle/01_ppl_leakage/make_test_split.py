"""Create an independent test split from the held-out TinyStories validation parquet.

The validation parquet was EXCLUDED from the corpus (manifest: excluded_from_training),
so its documents were never trained on nor used for validation/early-stopping.

Pipeline: IDENTICAL to ingest_local.py (normalize, filter <200 chars, sha1 dedup).
Verification (two checks):
  1. Reproduce the train/val pool from the 4 train parquets with the same pipeline.
     The pool size must match the manifest (1,799,205) to prove exact reproduction.
  2. Check test-set sha1 fingerprints ∩ pool sha1 fingerprints = ∅ (disjoint).

Output: data/corpus/test.txt (same format as train.txt/val.txt: doc + "\n\n")
       data/corpus/test_manifest.json
"""
from __future__ import annotations

import hashlib
import json
import os
import re

import pyarrow.parquet as pq

TEXT_FIELDS = ["text", "content", "page", "article", "story", "body", "value"]
MIN_DOC_CHARS = 200
RAW = "data/raw"
TRAIN_FILES = [
    "train-00000-of-00004-2d5a1467fff1081b.parquet",
    "train-00001-of-00004-5852b56a2bd28fd9.parquet",
    "train-00002-of-00004-a26307300439e943.parquet",
    "train-00003-of-00004-d243063613e5a057.parquet",
]
TEST_FILE = "validation-00000-of-00001-869c898b519ad725.parquet"
MANIFEST_EXPECTED_TOTAL = 1799205  # from data/corpus/manifest.json


def normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def iter_parquet(path: str):
    pf = pq.ParquetFile(path)
    cols = pf.schema.names
    field = next((c for c in TEXT_FIELDS if c in cols), None)
    if field is None:
        import pyarrow as pa
        for c in cols:
            if "string" in str(pf.schema.field(c).type).lower() or "large_string" in str(pf.schema.field(c).type).lower():
                field = c
                break
    if field is None:
        raise RuntimeError(f"no text column in {path}")
    for batch in pf.iter_batches(batch_size=10000, columns=[field]):
        values = batch.column(0).to_pylist()
        for i, v in enumerate(values):
            if isinstance(v, str) and v:
                yield f"{os.path.basename(path)}:{i}", v


def build_set(files: list[str]) -> tuple[set[str], int, int]:
    """Same pipeline as ingest_local.py. Returns (sha1 set, doc count, char count)."""
    seen: set[str] = set()
    n_docs = 0
    n_chars = 0
    for path in files:
        for _doc_id, text in iter_parquet(os.path.join(RAW, path)):
            text = normalize(text)
            if len(text) < MIN_DOC_CHARS:
                continue
            h = hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            n_docs += 1
            n_chars += len(text)
    return seen, n_docs, n_chars


def main() -> None:
    print("=== CHECK 1: reproduce train/val pool from 4 train parquets ===")
    pool, pool_docs, pool_chars = build_set(TRAIN_FILES)
    print(f"pool docs: {pool_docs} (manifest expected: {MANIFEST_EXPECTED_TOTAL})")
    print(f"pool chars: {pool_chars}")
    assert pool_docs == MANIFEST_EXPECTED_TOTAL, (
        f"pool size {pool_docs} != manifest {MANIFEST_EXPECTED_TOTAL} — pipeline NOT reproduced exactly; ABORT"
    )
    print("POOL REPRODUCED EXACTLY (size matches manifest)")

    print("\n=== CHECK 2: build test set from validation parquet + disjointness ===")
    test_set, test_docs_raw, test_chars_raw = build_set([TEST_FILE])
    print(f"test docs (raw, deduped): {test_docs_raw}, chars: {test_chars_raw}")
    overlap = test_set & pool
    print(f"overlap test ∩ pool: {len(overlap)} (exact sha1 duplicates in train/val pool)")
    # FILTER: keep only docs disjoint from the train/val pool (independent test set)
    n_independent = test_docs_raw - len(overlap)
    print(f"independent docs (after filtering exact duplicates): {n_independent}")

    # Write test.txt (same format as train.txt/val.txt: doc + "\n\n")
    # Re-derive the actual texts, skipping docs whose sha1 is in the pool:
    seen: set[str] = set()
    docs: list[str] = []
    n_skipped = 0
    for _doc_id, text in iter_parquet(os.path.join(RAW, TEST_FILE)):
        text = normalize(text)
        if len(text) < MIN_DOC_CHARS:
            continue
        h = hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        if h in pool:
            n_skipped += 1
            continue
        docs.append(text)
    assert n_skipped == len(overlap), f"skipped {n_skipped} != overlap {len(overlap)}"
    assert len(docs) == n_independent
    with open("data/corpus/test.txt", "w", encoding="utf-8") as f:
        for t in docs:
            f.write(t + "\n\n")
    manifest = {
        "source": TEST_FILE,
        "docs_raw": test_docs_raw,
        "docs": len(docs),
        "chars": sum(len(t) for t in docs),
        "min_doc_chars": MIN_DOC_CHARS,
        "dedup": "sha1 exact-match",
        "filtered_out_exact_duplicates": len(overlap),
        "disjoint_from": "train.txt + val.txt (verified: sha1 overlap = 0 after filtering)",
        "note": "validation parquet was excluded_from_training per corpus manifest; "
                "never used for training, validation, or early stopping. "
                f"{len(overlap)} exact-duplicate docs (sha1) with the train/val pool were filtered out. "
                "Near-duplicate (fuzzy) overlap is not ruled out (same caveat as the original split).",
    }
    with open("data/corpus/test_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nWROTE data/corpus/test.txt ({len(docs)} docs, {sum(len(t) for t in docs)/1e6:.2f}M chars)")
    print(f"  (filtered out {len(overlap)} exact duplicates with train/val pool)")
    print("WROTE data/corpus/test_manifest.json")


if __name__ == "__main__":
    main()
