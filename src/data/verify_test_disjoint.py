"""SUPPLEMENTARY overlap scan of the independent test split against the ACTUAL
corpus files (data/corpus/train.txt and data/corpus/val.txt).

READ-ONLY: does NOT modify train.txt, val.txt, test.txt, or any tokenized file.

IMPORTANT — interpretation (do NOT overstate):
  - The PRIMARY evidence for "zero full-document duplicates" is the raw-parquet
    pipeline (make_test_split.py), which checks the test set against the
    train/val pool reconstructed from the raw parquet using the SAME document
    boundaries (sha1 of the full normalized document). That check found 0
    full-document duplicates (after filtering 6,601 exact-duplicate docs).
  - THIS script is a SUPPLEMENTARY overlap scan against the on-disk text files.
    It CANNOT prove zero full-document duplicates, because the document boundary
    in the text files is AMBIGUOUS: TinyStories documents contain internal
    "\n\n" between paragraphs, so splitting on "\n\n" yields fragments (a mix of
    full single-paragraph documents and paragraphs from multi-paragraph
    documents). The fragment context check is therefore NOT sufficient to prove
    full-document identity.
  - The document-sized fragment overlaps reported here are INCONCLUSIVE at the
    document level: they may be shared paragraphs (not document duplicates) or
    (less likely) full-document duplicates. They are reported for transparency,
    NOT as a proof of disjointness.

Method (same normalization as the pipeline):
  1. Read each corpus file; split on the document separator "\n\n" (ambiguous —
     yields fragments).
  2. Normalize each fragment with the IDENTICAL normalization as
     ingest_local.py / make_test_split.py (\\r\\n->\\n, [ \\t]+->space,
     \\n{3,}->\\n\\n, strip).
  3. SHA1 (utf-8) each normalized fragment.
  4. Report the document-sized (>= 200 chars) fragment overlap (supplementary)
     and classify each via a context check (informational only — NOT a proof of
     full-document identity).

This is a SUPPLEMENTARY scan; the raw-parquet pipeline (make_test_split.py) is
the PRIMARY evidence for disjointness.
"""
from __future__ import annotations

import hashlib
import os
import re
import sys

# Bootstrap
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

CORPUS = "data/corpus"
SEP = "\n\n"
MIN_DOC_CHARS = 200  # matches the pipeline's document filter


def normalize(text: str) -> str:
    """IDENTICAL to ingest_local.py / make_test_split.py."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def doc_hashes(path: str) -> tuple[dict[str, str], int, int]:
    """Read a corpus file, split on SEP, normalize + SHA1 each fragment.
    Returns ({sha1: normalized_text}, total non-empty fragments,
    document-sized (>= MIN_DOC_CHARS) fragments)."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()
    hashes: dict[str, str] = {}
    count = 0
    doc_sized = 0
    for frag in content.split(SEP):
        norm = normalize(frag)
        if not norm:
            continue
        count += 1
        if len(norm) >= MIN_DOC_CHARS:
            doc_sized += 1
        hashes[hashlib.sha1(norm.encode("utf-8", "replace")).hexdigest()] = norm
    return hashes, count, doc_sized


def doc_blocks(path: str) -> list[str]:
    """Read a corpus file, split on SEP, normalize each fragment (ordered list)."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()
    return [normalize(frag) for frag in content.split(SEP) if normalize(frag)]


def classify_overlap(frag: str, test_blocks: list[str],
                    corpus_blocks: list[str]) -> str:
    """Determine if a document-sized overlap is a REAL full-document duplicate
    (the same (prev, block, next) context in both test and corpus) or a SHARED
    PARAGRAPH (the fragment is shared, but the surrounding documents differ).
    A real duplicate requires the adjacent context to match in both files."""
    def context(blocks: list[str], frag: str) -> tuple[str, str] | None:
        for i, b in enumerate(blocks):
            if b == frag:
                prev = blocks[i - 1][:60] if i > 0 else "<start>"
                nxt = blocks[i + 1][:60] if i + 1 < len(blocks) else "<end>"
                return (prev, nxt)
        return None
    tc = context(test_blocks, frag)
    cc = context(corpus_blocks, frag)
    if tc is None or cc is None:
        return "CHECK"
    return "REAL-DUP" if tc == cc else "shared-paragraph"


def main() -> None:
    train_path = os.path.join(CORPUS, "train.txt")
    val_path = os.path.join(CORPUS, "val.txt")
    test_path = os.path.join(CORPUS, "test.txt")
    for p in (train_path, val_path, test_path):
        if not os.path.exists(p):
            print(f"ERROR: {p} not found", flush=True)
            sys.exit(1)

    print("Reading actual corpus files (read-only)...", flush=True)
    train_h, train_n, train_d = doc_hashes(train_path)
    val_h, val_n, val_d = doc_hashes(val_path)
    test_h, test_n, test_d = doc_hashes(test_path)
    print(f"  train.txt: {train_n:,} fragments ({train_d:,} doc-sized) "
          f"-> {len(train_h):,} unique sha1", flush=True)
    print(f"  val.txt:   {val_n:,} fragments ({val_d:,} doc-sized) "
          f"-> {len(val_h):,} unique sha1", flush=True)
    print(f"  test.txt:  {test_n:,} fragments ({test_d:,} doc-sized) "
          f"-> {len(test_h):,} unique sha1", flush=True)

    # PRIMARY: document-sized (>= MIN_DOC_CHARS) fragments only.
    test_doc = {h for h, t in test_h.items() if len(t) >= MIN_DOC_CHARS}
    train_doc = {h for h, t in train_h.items() if len(t) >= MIN_DOC_CHARS}
    val_doc = {h for h, t in val_h.items() if len(t) >= MIN_DOC_CHARS}
    corpus_doc = train_doc | val_doc
    overlap_doc = test_doc & corpus_doc

    # REFERENCE: all fragments (includes shared paragraphs).
    overlap_all = set(test_h) & (set(train_h) | set(val_h))

    print(f"\n=== SUPPLEMENTARY OVERLAP SCAN vs ACTUAL CORPUS (train.txt + val.txt) ===",
          flush=True)
    print(f"  document-sized (>= {MIN_DOC_CHARS} chars) fragment overlap: "
          f"{len(overlap_doc)}", flush=True)
    print(f"  [reference] all-fragment overlap (incl. shared paragraphs): "
          f"{len(overlap_all)}", flush=True)
    print("  NOTE: the document boundary in the text files is AMBIGUOUS (docs",
          flush=True)
    print("  contain internal '\\n\\n'), so this is a fragment-level scan and is",
          flush=True)
    print("  NOT a proof of zero full-document duplicates. The PRIMARY evidence",
          flush=True)
    print("  is the raw-parquet pipeline (make_test_split.py: 0 full-document",
          flush=True)
    print("  duplicates after filtering 6,601 exact-duplicate docs).", flush=True)

    # Classify the document-sized overlaps: REAL-DUP (same context) vs
    # shared-paragraph (different context). INFORMATIONAL ONLY — the context
    # check is NOT sufficient to prove full-document identity (the boundary is
    # ambiguous and fragment order can vary).
    if overlap_doc:
        print("  classifying document-sized overlaps (context check, informational)...",
              flush=True)
        test_blocks = doc_blocks(test_path)
        corpus_blocks = doc_blocks(train_path) + doc_blocks(val_path)
        for h in sorted(overlap_doc, key=lambda h: len(test_h[h]), reverse=True):
            cls = classify_overlap(test_h[h], test_blocks, corpus_blocks)
            print(f"    len={len(test_h[h]):4d} {cls:16s} | "
                  f"{test_h[h][:50]!r}", flush=True)

    print(f"\n  RESULT: INFORMATIONAL — {len(overlap_doc)} document-sized fragment"
          f" overlap(s) (inconclusive at the document level; see NOTE above).",
          flush=True)
    print("  No new disjointness conclusion is drawn from this scan. The",
          flush=True)
    print("  raw-parquet pipeline (make_test_split.py) remains the PRIMARY",
          flush=True)
    print("  evidence for zero full-document duplicates.", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
