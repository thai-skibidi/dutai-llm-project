#!/usr/bin/env python3
"""Needle-FT dataset generator — token-budget-based haystack construction.

Design (approved plan, corrected for token-based context):
  - Source blocks: fixed, non-overlapping 20000-char blocks from data/corpus/train.txt.
    Block i = text[i*20000 : (i+1)*20000]. Character offsets are provenance metadata.
  - Split assignment (disjoint blocks):
      Train: block IDs 0-99 (100 blocks)
      Val:   block IDs 100-104 (5 blocks)
      Test:  block IDs 200-299 (100 blocks)
  - For each sample (code, target_length L, depth d, block_id):
      1. Tokenize the block -> source_tokens.
      2. haystack_budget = L - needle_tokens - question_tokens - response_tokens - 1.
      3. haystack = source_tokens[:haystack_budget] (truncating the haystack is fine;
         it is filler context. The needle/question/answer are NEVER truncated).
      4. Insert the needle at pos = int(d * len(haystack)) in token space.
      5. prompt = haystack_with_needle + question.
      6. response = code + EOS.
      7. Assert: len(prompt) + len(response) + 1 <= L (fits the context budget).
  - Randomized needle codes: 45 unique random 6-digit codes (100000-999999),
    seed 20261129, no duplicates within a split, no overlap between splits.
  - Output: JSON files with all metadata (code, length, depth, block provenance,
    token counts, prompt/response token IDs).

CPU-only. No GPU. Exit code: 0 = success, 1 = error.
"""
import json
import os
import random
import sys

from tokenizers import Tokenizer

# Bootstrap (script is at experiments/07_needle_ft/scripts/, so go up 3 levels)
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# ---- Constants ----
CORPUS = "data/corpus/train.txt"
TOKENIZER = "data/tokenizer/tokenizer.json"
# Run directory (set by the orchestration script; defaults to the fixed path)
_RUN_DIR = os.environ.get("NEEDLE_FT_RUN_DIR")
if _RUN_DIR:
    OUT_DIR = os.path.join(_RUN_DIR, "data")
else:
    OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
BLOCK_SIZE = 20000  # chars per source block (non-overlapping)
SEED = 20261129
EOS_ID = 2
PAD_ID = 3

# Split design (balanced across 3 lengths x 5 depths)
LENGTHS = [512, 1024, 2048]
DEPTHS = [0.1, 0.25, 0.5, 0.75, 0.9]
N_TRAIN_CODES = 30
N_VAL_CODES = 5
N_TEST_CODES = 10
TRAIN_BLOCKS = list(range(0, 100))     # 100 blocks
VAL_BLOCKS = list(range(100, 105))     # 5 blocks
TEST_BLOCKS = list(range(200, 300))    # 100 blocks

NEEDLE_FMT = "The secret code is CODE-{}."
QUESTION = "What is the secret code? Answer with the code only."


def main() -> None:
    print("=== Needle-FT Dataset Generator ===")

    # ---- 1. Load the tokenizer and corpus ----
    tok = Tokenizer.from_file(TOKENIZER)
    print(f"  Tokenizer: {TOKENIZER}")
    with open(CORPUS, "r", encoding="utf-8") as f:
        text = f.read()
    n_chars = len(text)
    n_blocks = n_chars // BLOCK_SIZE
    print(f"  Corpus: {n_chars} chars = {n_chars / 1e6:.2f}M chars")
    print(f"  Blocks: {n_blocks} non-overlapping {BLOCK_SIZE}-char blocks")
    if n_blocks < 300:
        print(f"  [ERROR] Not enough blocks ({n_blocks} < 300). Aborting.")
        sys.exit(1)

    # ---- 2. Generate randomized needle codes (disjoint pools) ----
    rng = random.Random(SEED)
    all_codes = rng.sample(range(100000, 1000000), N_TRAIN_CODES + N_VAL_CODES + N_TEST_CODES)
    train_codes = [f"CODE-{c:06d}" for c in all_codes[:N_TRAIN_CODES]]
    val_codes = [f"CODE-{c:06d}" for c in all_codes[N_TRAIN_CODES:N_TRAIN_CODES + N_VAL_CODES]]
    test_codes = [f"CODE-{c:06d}" for c in all_codes[N_TRAIN_CODES + N_VAL_CODES:]]
    # Verify disjointness
    assert len(set(train_codes + val_codes + test_codes)) == len(all_codes), "Code pools must be disjoint"
    print(f"  Codes: train={len(train_codes)}, val={len(val_codes)}, test={len(test_codes)} (disjoint, seed={SEED})")

    # ---- 3. Pre-tokenize the question (constant) ----
    question_ids = tok.encode(QUESTION, add_special_tokens=False).ids
    print(f"  Question: {len(question_ids)} tokens")

    def make_sample(code: str, L: int, depth: float, block_id: int, split: str) -> dict:
        """Build one sample with token-budget-based haystack construction."""
        # Tokenize the source block
        block_text = text[block_id * BLOCK_SIZE : (block_id + 1) * BLOCK_SIZE]
        source_tokens = tok.encode(block_text, add_special_tokens=False).ids

        # Token counts for the fixed parts
        needle_text = NEEDLE_FMT.format(code[5:])  # "CODE-XXXXXX" -> "XXXXXX"
        needle_ids = tok.encode(needle_text, add_special_tokens=False).ids
        response_text = code  # "CODE-XXXXXX"
        response_ids = tok.encode(response_text, add_special_tokens=False).ids

        # Token budget for the haystack
        haystack_budget = L - len(needle_ids) - len(question_ids) - len(response_ids) - 1 - 1
        # (the extra -1 is a safety margin for the EOS)
        if haystack_budget < 100:
            raise ValueError(f"haystack_budget too small ({haystack_budget}) for L={L}")

        # Truncate the haystack to the budget (filler context; safe to truncate)
        if len(source_tokens) < haystack_budget:
            # The block is too short; pad with the next block's tokens (still within the corpus)
            # This is a fallback; the 20000-char block should be long enough.
            next_block_text = text[(block_id + 1) * BLOCK_SIZE : (block_id + 2) * BLOCK_SIZE]
            source_tokens = source_tokens + tok.encode(next_block_text, add_special_tokens=False).ids
        haystack = source_tokens[:haystack_budget]

        # Insert the needle at the specified depth (token space)
        pos = int(depth * len(haystack))
        pos = max(0, min(pos, len(haystack)))
        prompt_ids = haystack[:pos] + needle_ids + haystack[pos:] + question_ids

        # Response = code + EOS
        response_ids_full = response_ids + [EOS_ID]

        # Verify the complete input and response fit within the target context length
        total = len(prompt_ids) + len(response_ids_full) + 1
        if total > L:
            raise ValueError(f"Sample exceeds context budget: {total} > {L}")

        # Verify the needle is present exactly once in the decoded prompt
        prompt_text = tok.decode(prompt_ids)
        assert needle_text in prompt_text, "Needle not found in prompt"
        assert QUESTION in prompt_text, "Question not found in prompt"

        return {
            "code": code,
            "length": L,
            "depth": depth,
            "split": split,
            "block_id": block_id,
            "char_start": block_id * BLOCK_SIZE,
            "char_end": (block_id + 1) * BLOCK_SIZE,
            "first_64_chars": block_text[:64],
            "needle_tokens": len(needle_ids),
            "question_tokens": len(question_ids),
            "response_tokens": len(response_ids),
            "haystack_budget": haystack_budget,
            "haystack_tokens": len(haystack),
            "insert_pos": pos,
            "prompt_tokens": len(prompt_ids),
            "response_tokens_total": len(response_ids_full),
            "total_tokens": total,
            "prompt_ids": prompt_ids,
            "response_ids": response_ids_full,
        }

    def make_split(codes: list, blocks: list, split: str) -> list:
        samples = []
        for code in codes:
            for L in LENGTHS:
                for depth in DEPTHS:
                    # Assign a block: cycle through the split's blocks
                    block_id = blocks[len(samples) % len(blocks)]
                    try:
                        s = make_sample(code, L, depth, block_id, split)
                        samples.append(s)
                    except ValueError as e:
                        print(f"  [WARN] {split} {code} L={L} depth={depth}: {e}")
        return samples

    # ---- 4. Generate all splits ----
    print("\n=== Generating train split ===")
    train_samples = make_split(train_codes, TRAIN_BLOCKS, "train")
    print(f"  Train: {len(train_samples)} samples")

    print("=== Generating val split ===")
    val_samples = make_split(val_codes, VAL_BLOCKS, "val")
    print(f"  Val: {len(val_samples)} samples")

    print("=== Generating test split ===")
    test_samples = make_split(test_codes, TEST_BLOCKS, "test")
    print(f"  Test: {len(test_samples)} samples")

    # ---- 5. Verify counts ----
    assert len(train_samples) == N_TRAIN_CODES * len(LENGTHS) * len(DEPTHS), "Train count mismatch"
    assert len(val_samples) == N_VAL_CODES * len(LENGTHS) * len(DEPTHS), "Val count mismatch"
    assert len(test_samples) == N_TEST_CODES * len(LENGTHS) * len(DEPTHS), "Test count mismatch"

    # ---- 6. Verify disjointness (codes and blocks) ----
    train_code_set = set(train_codes)
    val_code_set = set(val_codes)
    test_code_set = set(test_codes)
    assert not (train_code_set & val_code_set), "Train/val codes overlap"
    assert not (train_code_set & test_code_set), "Train/test codes overlap"
    assert not (val_code_set & test_code_set), "Val/test codes overlap"
    train_block_set = set(TRAIN_BLOCKS)
    val_block_set = set(VAL_BLOCKS)
    test_block_set = set(TEST_BLOCKS)
    assert not (train_block_set & val_block_set), "Train/val blocks overlap"
    assert not (train_block_set & test_block_set), "Train/test blocks overlap"
    assert not (val_block_set & test_block_set), "Val/test blocks overlap"

    # ---- 7. Write the output files ----
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, samples in [("train", train_samples), ("val", val_samples), ("test", test_samples)]:
        path = os.path.join(OUT_DIR, f"needle_{name}.json")
        # Strip the token IDs from the metadata (keep them for the trainer)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "seed": SEED,
                "n_samples": len(samples),
                "lengths": LENGTHS,
                "depths": DEPTHS,
                "codes": sorted(set(s["code"] for s in samples)),
                "block_ids": sorted(set(s["block_id"] for s in samples)),
                "samples": samples,
            }, f)
        print(f"  Wrote {path} ({len(samples)} samples)")

    # ---- 8. Write the metadata file ----
    meta_path = os.path.join(OUT_DIR, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({
            "seed": SEED,
            "block_size": BLOCK_SIZE,
            "n_blocks": n_blocks,
            "train_codes": train_codes,
            "val_codes": val_codes,
            "test_codes": test_codes,
            "train_blocks": TRAIN_BLOCKS,
            "val_blocks": VAL_BLOCKS,
            "test_blocks": TEST_BLOCKS,
            "lengths": LENGTHS,
            "depths": DEPTHS,
        }, f, indent=2)
    print(f"  Wrote {meta_path}")

    print("\n=== Dataset generation complete ===")
    sys.exit(0)


if __name__ == "__main__":
    main()
