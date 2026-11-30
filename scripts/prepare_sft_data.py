#!/usr/bin/env python3
"""SFT dataset preparation for the LC4096 SFT experiment.

Creates a list of (prompt, response) pairs, tokenizes them, and writes:
  - data/sft/sft_train.bin (uint32, each sample = seq_len + 1 tokens)
  - data/sft/sft_train_meta.json (prompt_length, valid_length per sample)

Rules:
  - Each sample: prompt_ids + response_ids + [EOS].
  - If len(prompt_ids) + len(response_ids) + 1 > seq_len + 1, DROP the sample
    (do NOT silently truncate and lose the EOS).
  - prompt_length = len(prompt_ids).
  - valid_length = len(prompt_ids) + len(response_ids) + 1 (including EOS).
  - Pad with the pad token (ID 3) up to seq_len + 1 tokens.
  - No stream concatenation (each sample is a separate block).

Exit code: 0 = success, 1 = error.
"""
import json
import os
import sys

import numpy as np
from tokenizers import Tokenizer

# Bootstrap
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# ---- 0. Constants ----
SEQ_LEN = 512
BLOCK_LEN = SEQ_LEN + 1
PAD_ID = 3  # <pad>
EOS_ID = 2  # <eos>
OUT_DIR = "data/sft"
OUT_BIN = os.path.join(OUT_DIR, "sft_train.bin")
OUT_META = os.path.join(OUT_DIR, "sft_train_meta.json")


def generate_sft_samples() -> list[tuple[str, str]]:
    """Generate 150 (prompt, response) pairs: simple Q&A + exact string copy/retrieval."""
    samples: list[tuple[str, str]] = []

    # ---- 1. Simple Q&A (50 samples) ----
    qa_pairs = [
        ("What is 2 + 2?", "4"),
        ("What is 10 - 3?", "7"),
        ("What is 5 * 4?", "20"),
        ("What color is the sky?", "Blue"),
        ("What color is grass?", "Green"),
        ("How many days are in a week?", "7"),
        ("How many months are in a year?", "12"),
        ("What is the capital of France?", "Paris"),
        ("What is the capital of Japan?", "Tokyo"),
        ("What is the capital of Italy?", "Rome"),
        ("What animal says 'moo'?", "A cow"),
        ("What animal says 'meow'?", "A cat"),
        ("What animal says 'woof'?", "A dog"),
        ("How many legs does a spider have?", "8"),
        ("How many sides does a triangle have?", "3"),
        ("How many sides does a square have?", "4"),
        ("What is the opposite of hot?", "Cold"),
        ("What is the opposite of up?", "Down"),
        ("What is the opposite of day?", "Night"),
        ("What do bees make?", "Honey"),
        ("What do cows give us?", "Milk"),
        ("What do birds use to fly?", "Wings"),
        ("What do fish use to breathe?", "Gills"),
        ("How many colors are in a rainbow?", "7"),
        ("What is the largest planet?", "Jupiter"),
        ("What is the smallest planet?", "Mercury"),
        ("What is the sun made of?", "Plasma"),
        ("What is water made of?", "Hydrogen and oxygen"),
        ("How many bones are in the adult human body?", "206"),
        ("What is the chemical symbol for gold?", "Au"),
        ("What is the chemical symbol for silver?", "Ag"),
        ("What is the chemical symbol for iron?", "Fe"),
        ("What is the boiling point of water in Celsius?", "100"),
        ("What is the freezing point of water in Celsius?", "0"),
        ("How many strings does a standard guitar have?", "6"),
        ("How many keys are on a standard piano?", "88"),
        ("What is the tallest mountain?", "Mount Everest"),
        ("What is the largest ocean?", "The Pacific Ocean"),
        ("What is the longest river?", "The Nile"),
        ("What is the largest desert?", "The Antarctic Desert"),
        ("How many continents are there?", "7"),
        ("What is the currency of Japan?", "The yen"),
        ("What is the currency of the UK?", "The pound"),
        ("What is the currency of the EU?", "The euro"),
        ("What is the currency of India?", "The rupee"),
        ("What is the currency of Brazil?", "The real"),
        ("What is the currency of Canada?", "The dollar"),
        ("What is the currency of Australia?", "The dollar"),
        ("What is the currency of Switzerland?", "The franc"),
        ("What is the currency of China?", "The yuan"),
    ]
    for q, a in qa_pairs:
        samples.append((q, a))

    # ---- 2. Exact string copy/retrieval (100 samples) ----
    # Generate 100 unique secret codes (different from the evaluation code CODE-731942)
    import random
    rng = random.Random(12345)
    for i in range(100):
        code = f"CODE-{rng.randint(100000, 999999)}"
        # Ensure no collision with the evaluation code
        if code == "CODE-731942":
            code = f"CODE-{rng.randint(100000, 999999)}"
        # Vary the prompt format
        formats = [
            (f"The secret code is {code}. What is the secret code?", code),
            (f"Remember this code: {code}. What is the code?", code),
            (f"The password is {code}. What is the password?", code),
            (f"Your access key is {code}. What is the access key?", code),
            (f"The verification number is {code}. What is the verification number?", code),
        ]
        prompt, response = formats[i % len(formats)]
        samples.append((prompt, response))

    return samples


def main() -> None:
    print("=== SFT Dataset Preparation ===")

    # ---- 1. Load the tokenizer ----
    tok = Tokenizer.from_file("data/tokenizer/tokenizer.json")
    print(f"  Tokenizer: data/tokenizer/tokenizer.json (vocab={len(tok.get_vocab())})")

    # ---- 2. Generate the samples ----
    samples = generate_sft_samples()
    print(f"  Generated: {len(samples)} (prompt, response) pairs")

    # ---- 3. Tokenize and write to .bin + metadata ----
    os.makedirs(OUT_DIR, exist_ok=True)
    all_ids: list[list[int]] = []
    meta: list[dict] = []
    n_dropped = 0

    for i, (prompt, response) in enumerate(samples):
        prompt_ids = tok.encode(prompt, add_special_tokens=False).ids
        response_ids = tok.encode(response, add_special_tokens=False).ids
        # Append EOS to the response
        full_ids = prompt_ids + response_ids + [EOS_ID]
        total_len = len(full_ids)

        if total_len > BLOCK_LEN:
            # DROP the sample (do NOT silently truncate and lose the EOS)
            n_dropped += 1
            continue

        prompt_length = len(prompt_ids)
        valid_length = total_len  # including EOS

        # Pad with the pad token up to BLOCK_LEN
        padded = full_ids + [PAD_ID] * (BLOCK_LEN - total_len)
        assert len(padded) == BLOCK_LEN
        all_ids.append(padded)
        meta.append({
            "index": i,
            "prompt": prompt,
            "response": response,
            "prompt_length": prompt_length,
            "valid_length": valid_length,
            "dropped": False,
        })

    # ---- 4. Write the .bin file (uint32) ----
    arr = np.array(all_ids, dtype=np.uint32)
    assert arr.shape == (len(all_ids), BLOCK_LEN)
    arr.tofile(OUT_BIN)
    print(f"  Wrote: {OUT_BIN} ({arr.shape[0]} samples x {BLOCK_LEN} tokens, {arr.nbytes / 1e6:.2f} MB)")

    # ---- 4b. Write the .bin.meta.json file (for the dataset integrity checker) ----
    # The integrity checker (verify_splits.py) expects a .bin.meta.json file
    # with a 'tokens' field (total token count = n_samples * block_len).
    OUT_BIN_META = OUT_BIN + ".meta.json"
    total_tokens = len(all_ids) * BLOCK_LEN
    with open(OUT_BIN_META, "w") as f:
        json.dump({
            "tokens": total_tokens,
            "n_samples": len(all_ids),
            "block_len": BLOCK_LEN,
            "seq_len": SEQ_LEN,
            "source": "sft_train",
        }, f, indent=2)
    print(f"  Wrote: {OUT_BIN_META} (tokens={total_tokens})")

    # ---- 5. Write the metadata file (JSON) ----
    with open(OUT_META, "w") as f:
        json.dump({
            "seq_len": SEQ_LEN,
            "block_len": BLOCK_LEN,
            "pad_id": PAD_ID,
            "eos_id": EOS_ID,
            "n_samples": len(all_ids),
            "n_dropped": n_dropped,
            "samples": meta,
        }, f, indent=2)
    print(f"  Wrote: {OUT_META} ({len(all_ids)} samples, {n_dropped} dropped)")

    # ---- 6. Verify the output ----
    assert os.path.exists(OUT_BIN)
    assert os.path.exists(OUT_META)
    assert arr.shape[0] > 0
    print(f"  Verification: PASS")
    print(f"  Summary: {len(all_ids)} samples, {n_dropped} dropped, seq_len={SEQ_LEN}, block_len={BLOCK_LEN}")
    sys.exit(0)


if __name__ == "__main__":
    main()
