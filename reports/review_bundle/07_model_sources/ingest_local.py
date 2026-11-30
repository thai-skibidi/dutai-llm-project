"""Ingest local raw data files from data/raw/ into a clean training corpus.

Supports the formats the user transfers from their laptop:
  - .parquet  (HuggingFace TinyStories / OpenWebText: text column)
  - .jsonl    (one JSON object per line, text field auto-detected)
  - .txt/.text (raw text, split on blank lines / paragraph markers)
  - .zip      (archive of the above)
  - .gz       (gzip of the above)

Output:
  data/corpus/train.txt   — 99% of documents (shuffled, seed=42)
  data/corpus/val.txt     — 1% of documents (held out for validation)
  data/corpus/manifest.json — per-source stats (docs, chars) for the report

Cleaning: drop docs < 200 chars, drop exact duplicate docs (sha1),
normalize whitespace. No other filtering (keeps the pipeline auditable).

Usage:
  python3 src/data/ingest_local.py --check          # report what is in data/raw/
  python3 src/data/ingest_local.py                 # build the corpus
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import re
import zipfile

import pyarrow.parquet as pq

TEXT_FIELDS = ["text", "content", "page", "article", "story", "body", "value"]
MIN_DOC_CHARS = 200


def normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def iter_parquet(path: str):
    """Yield (doc_id, text) from a parquet file with a text column."""
    pf = pq.ParquetFile(path)
    cols = pf.schema.names
    field = next((c for c in TEXT_FIELDS if c in cols), None)
    if field is None:
        # fall back to the first string column
        import pyarrow as pa
        for c in cols:
            if "string" in str(pf.schema.field(c).type).lower() or "large_string" in str(pf.schema.field(c).type).lower():
                field = c
                break
    if field is None:
        print(f"  SKIP {path}: no text column found (cols={cols})")
        return
    n = pf.metadata.num_rows
    for batch in pf.iter_batches(batch_size=10000, columns=[field]):
        values = batch.column(0).to_pylist()
        for i, v in enumerate(values):
            if isinstance(v, str) and v:
                yield f"{os.path.basename(path)}:{i}", v


def iter_jsonl(path: str):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, str):
                yield f"{os.path.basename(path)}:{i}", obj
                continue
            if isinstance(obj, dict):
                for fld in TEXT_FIELDS:
                    v = obj.get(fld)
                    if isinstance(v, str) and v:
                        yield f"{os.path.basename(path)}:{i}", v
                        break


def iter_txt(path: str):
    """Split raw text into documents on double-newline boundaries."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()
    parts = re.split(r"\n\s*\n", content)
    for i, p in enumerate(parts):
        p = p.strip()
        if p:
            yield f"{os.path.basename(path)}:{i}", p


def iter_file(path: str):
    """Dispatch by extension; handles .zip and .gz wrappers."""
    low = path.lower()
    if low.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if name.endswith((".txt", ".text", ".jsonl", ".json", ".parquet")):
                    with z.open(name) as f:
                        data = f.read()
                    tmp = f"/tmp/ingest_{os.path.basename(name)}"
                    with open(tmp, "wb") as out:
                        out.write(data)
                    yield from iter_file(tmp)
                    os.remove(tmp)
        return
    if low.endswith(".gz"):
        import gzip
        with gzip.open(path, "rb") as f:
            data = f.read()
        inner = os.path.basename(path)[:-3]
        tmp = f"/tmp/ingest_{inner}"
        with open(tmp, "wb") as out:
            out.write(data)
        yield from iter_file(tmp)
        os.remove(tmp)
        return
    if low.endswith(".parquet"):
        yield from iter_parquet(path)
    elif low.endswith(".jsonl") or low.endswith(".json"):
        yield from iter_jsonl(path)
    elif low.endswith((".txt", ".text")):
        yield from iter_txt(path)
    else:
        print(f"  SKIP {path}: unsupported extension")


def check(raw_dir: str) -> None:
    print(f"Scanning {raw_dir} ...")
    found = glob.glob(os.path.join(raw_dir, "*"))
    if not found:
        print("  (empty — waiting for data transfer)")
        return
    for p in sorted(found):
        if os.path.isfile(p):
            size = os.path.getsize(p)
            print(f"  {os.path.basename(p):50s} {size/1e6:10.2f} MB")
    print("Done. Run without --check to build the corpus.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out-dir", default="data/corpus")
    ap.add_argument("--val-frac", type=float, default=0.01)
    ap.add_argument("--exclude", nargs="*", default=[], help="file basenames to skip (e.g. held-out validation splits)")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    if args.check:
        check(args.raw_dir)
        return

    os.makedirs(args.out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.raw_dir, "*")))
    files = [f for f in files if os.path.isfile(f)]
    excluded = [os.path.basename(f) for f in files if os.path.basename(f) in args.exclude]
    files = [f for f in files if os.path.basename(f) not in args.exclude]
    if excluded:
        print(f"Excluded (not used for training): {excluded}")
    if not files:
        print(f"No data files in {args.raw_dir} — waiting for data transfer.")
        return

    print(f"Found {len(files)} file(s) in {args.raw_dir}")
    seen = set()
    docs: list[tuple[str, str]] = []
    manifest: dict[str, dict] = {}

    for path in files:
        name = os.path.basename(path)
        n_docs = 0
        n_chars = 0
        for doc_id, text in iter_file(path):
            text = normalize(text)
            if len(text) < MIN_DOC_CHARS:
                continue
            h = hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            docs.append((doc_id, text))
            n_docs += 1
            n_chars += len(text)
        manifest[name] = {"docs": n_docs, "chars": n_chars}
        print(f"  {name}: {n_docs} docs, {n_chars/1e6:.2f}M chars")

    random.seed(42)
    random.shuffle(docs)
    n_val = max(1, int(len(docs) * args.val_frac))
    val, train = docs[:n_val], docs[n_val:]

    with open(os.path.join(args.out_dir, "train.txt"), "w", encoding="utf-8") as f:
        for _, t in train:
            f.write(t + "\n\n")
    with open(os.path.join(args.out_dir, "val.txt"), "w", encoding="utf-8") as f:
        for _, t in val:
            f.write(t + "\n\n")

    manifest_out = {
        "sources": manifest,
        "excluded_from_training": excluded,
        "total_docs": len(docs),
        "train_docs": len(train),
        "val_docs": len(val),
        "total_chars": sum(len(t) for _, t in docs),
        "min_doc_chars": MIN_DOC_CHARS,
        "dedup": "sha1 exact-match",
        "split": f"val_frac={args.val_frac}, seed=42",
    }
    with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
        json.dump(manifest_out, f, indent=2)
    print(f"\nDONE: {len(docs)} docs ({manifest_out['total_chars']/1e6:.1f}M chars)")
    print(f"  train: {len(train)} docs -> {args.out_dir}/train.txt")
    print(f"  val:   {len(val)} docs -> {args.out_dir}/val.txt")


if __name__ == "__main__":
    main()
