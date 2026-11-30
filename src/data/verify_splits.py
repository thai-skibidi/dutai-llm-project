"""Dataset integrity checks — CPU-only, read-only (no data modification).

Checks (per approved design, CHECKPOINT_AND_RECOVERY_PLAN.md / DATASET plan):
  1. verify_dataset: token count in .bin (bytes/4) matches *.bin.meta.json
     (the meta MUST contain an integer 'tokens' field); sampled token IDs
     within [0, vocab) at `sample_blocks` evenly spaced positions.
  2. verify_split_isolation: distinct .bin files have distinct SAMPLED
     fingerprints (size + sampled sha1). This is strong evidence that the
     files are separate, but it is NOT a proof of full non-overlap
     (unsampled regions are not checked) — see file_fingerprint caveat.
     Split isolation is structurally guaranteed by per-split .bin files;
     this check verifies the files are distinct in the sampled regions.

Usage:
  python3 src/data/verify_splits.py --train data/tokenized/train.bin \
      --val data/tokenized/val.bin --vocab 32768
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402


def verify_dataset(path: str, expected_tokens: int | None = None,
                  vocab: int | None = None, sample_blocks: int = 16) -> dict:
    """Verify a .bin against its .bin.meta.json. Raises ValueError on
    mismatch, on invalid parameters, on a meta without an integer 'tokens'
    field, and on an empty (0-token) dataset.
    Returns dict with tokens, meta_tokens, source, ok.
    """
    # parameter validation (type(...) is int rejects bool and non-int)
    if type(sample_blocks) is not int or sample_blocks < 1:
        raise ValueError(
            f"sample_blocks must be a positive integer, got {sample_blocks!r}")
    if vocab is not None and (type(vocab) is not int or vocab < 1):
        raise ValueError(f"vocab must be a positive integer, got {vocab!r}")
    if expected_tokens is not None and (
            type(expected_tokens) is not int or expected_tokens < 0):
        raise ValueError(
            f"expected_tokens must be a non-negative integer, "
            f"got {expected_tokens!r}")

    if not os.path.exists(path):
        raise FileNotFoundError(f"dataset not found: {path}")
    meta_path = path + ".meta.json"
    source = None
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        # valid JSON but wrong type (null, list, string, number) must
        # raise ValueError, never let a TypeError escape validation
        if not isinstance(meta, dict):
            raise ValueError(
                f"metadata file {meta_path} is not a JSON object "
                f"(got {type(meta).__name__}) — cannot verify the token count"
            )
        if "tokens" not in meta:
            raise ValueError(
                f"metadata file {meta_path} is missing the 'tokens' field — "
                f"cannot verify the token count"
            )
        meta_tokens = meta["tokens"]
        # type(...) is int — rejects bool (True/False are ints in Python)
        if type(meta_tokens) is not int:
            raise ValueError(
                f"metadata 'tokens' field of {meta_path} is not an integer: "
                f"{meta_tokens!r}"
            )
        source = meta.get("source")
    else:
        raise ValueError(f"missing metadata file: {meta_path}")

    size = os.path.getsize(path)
    if size % 4 != 0:
        raise ValueError(
            f"file size {size} bytes of {path} is not divisible by 4 — "
            f"not a valid uint32 token file"
        )
    actual_tokens = size // 4
    if actual_tokens == 0:
        raise ValueError(
            f"dataset {path} is empty (0 tokens) — not usable for training"
        )
    if actual_tokens != meta_tokens:
        raise ValueError(
            f"token count mismatch for {path}: meta says {meta_tokens}, "
            f"file has {actual_tokens} (size {size} bytes)"
        )
    if expected_tokens is not None and actual_tokens != expected_tokens:
        raise ValueError(
            f"token count mismatch for {path}: expected {expected_tokens}, "
            f"file has {actual_tokens}"
        )

    # Sampled token-ID range check: `sample_blocks` evenly spaced positions
    # (deterministic; includes first and last token)
    if vocab is not None:
        data = np.memmap(path, dtype=np.uint32, mode="r")
        n = len(data)
        k = min(max(1, sample_blocks), max(1, n))
        positions = sorted(set(int(i * (n - 1) / max(1, k - 1)) for i in range(k)))
        for p in positions:
            chunk = data[p:p + 1024]
            if chunk.size and (chunk.min() >= vocab or chunk.max() >= vocab):
                raise ValueError(
                    f"token IDs out of range [0, {vocab}) in {path} at offset {p}"
                )
        del data

    return {
        "path": path,
        "tokens": actual_tokens,
        "meta_tokens": meta_tokens,
        "source": source,
        "ok": True,
    }


def file_fingerprint(path: str, n_samples: int = 4, sample_bytes: int = 1 << 20) -> str:
    """Cheap content fingerprint: sha1 over file size + sampled 1MB blocks.

    Deterministic (fixed offsets), fast even for multi-GB files.

    CAVEAT: this is a SAMPLED fingerprint. Two files with different
    fingerprints are certainly distinct in the sampled regions, but a matching
    fingerprint only proves the sampled regions are identical — it CANNOT
    prove the files are fully distinct (unsampled regions may differ) and
    therefore cannot by itself prove that the data does not overlap. A
    full-content hash (or a token-level comparison) is required for that.
    """
    # parameter validation (type(...) is int rejects bool and non-int)
    if type(n_samples) is not int or n_samples < 1:
        raise ValueError(
            f"n_samples must be a positive integer, got {n_samples!r}")
    if type(sample_bytes) is not int or sample_bytes < 1:
        raise ValueError(
            f"sample_bytes must be a positive integer, got {sample_bytes!r}")
    size = os.path.getsize(path)
    h = hashlib.sha1()
    h.update(str(size).encode())
    if size == 0:
        return h.hexdigest()
    if size < sample_bytes:
        offsets = [0]
    else:
        offsets = [int(i * (size - sample_bytes) / max(1, n_samples - 1))
                  for i in range(min(n_samples, max(1, size // sample_bytes)))]
    with open(path, "rb") as f:
        for off in offsets:
            f.seek(off)
            h.update(f.read(sample_bytes))
    return h.hexdigest()


def verify_split_isolation(*paths: str) -> bool:
    """True if all given .bin files have distinct sampled fingerprints.

    NOTE: a distinct fingerprint proves the files differ in the sampled
    regions (strong evidence of isolation); an identical fingerprint means
    the sampled regions are identical. Neither direction is a proof about
    unsampled regions — see file_fingerprint's caveat.
    """
    fps = [file_fingerprint(p) for p in paths]
    return len(set(fps)) == len(fps)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", default=None)
    ap.add_argument("--vocab", type=int, default=32768)
    args = ap.parse_args()

    ok = True
    for name, p in (("train", args.train), ("val", args.val), ("test", args.test)):
        if p is None:
            continue
        try:
            info = verify_dataset(p, vocab=args.vocab)
            print(f"[OK]   {name}: {info['tokens']} tokens (meta: {info['meta_tokens']}, source: {info['source']})")
        except (ValueError, FileNotFoundError) as e:
            print(f"[FAIL] {name}: {e}")
            ok = False

    paths = [p for p in (args.train, args.val, args.test) if p]
    if len(paths) > 1:
        try:
            isolated = verify_split_isolation(*paths)
        except (FileNotFoundError, OSError) as e:
            print(f"[FAIL] split isolation: cannot fingerprint: {e}")
            ok = False
        else:
            if isolated:
                print(f"[OK]   split isolation: {len(paths)} files have distinct "
                      f"sampled fingerprints (sampled check — not a proof of "
                      f"full non-overlap; see file_fingerprint caveat)")
            else:
                print(f"[FAIL] split isolation: two or more files are IDENTICAL "
                      f"in their sampled regions — a sequence could cross split "
                      f"boundaries!")
                ok = False

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
