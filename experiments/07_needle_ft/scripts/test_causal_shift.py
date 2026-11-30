#!/usr/bin/env python3
"""Unit test for the causal shift fix in Needle-FT v2.

This test verifies that the labels are correctly aligned with the logits
using a concrete tensor example:

    prompt_ids   = [10, 11, 12, 13]
    response_ids = [20, 21, 22, 2]

Expected:
    - logits[3] predicts token 20 (first response token, given prompt only)
    - logits[4] predicts token 21 (second response token, given prompt + r0)
    - logits[5] predicts token 22 (third response token, given prompt + r0 + r1)
    - logits[6] predicts token 2 (EOS, given prompt + r0 + r1 + r2)
    - logits[7] is masked (no target)
    - No target leaks into the context at the prediction position

This test verifies the label alignment without a full forward pass (CPU-only).
"""
import sys
import os

# Bootstrap
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch
import torch.nn.functional as F

# Import the make_labels function from the v2 trainer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_needle_ft_v2 import make_labels

# Test constants
PROMPT_IDS = [10, 11, 12, 13]
RESPONSE_IDS = [20, 21, 22, 2]
EOS_ID = 2


def test_make_labels() -> None:
    """Test that make_labels produces the correct label alignment."""
    print("=== Test 1: make_labels alignment ===")
    labels = make_labels(PROMPT_IDS, RESPONSE_IDS)
    P = len(PROMPT_IDS)
    R = len(RESPONSE_IDS)
    
    # Expected: [-100] * (P-1) + response_ids + [-100]
    expected = [-100] * (P - 1) + RESPONSE_IDS + [-100]
    
    assert len(labels) == len(PROMPT_IDS) + len(RESPONSE_IDS), (
        f"Label length mismatch: {len(labels)} != {len(PROMPT_IDS) + len(RESPONSE_IDS)}"
    )
    assert labels == expected, f"Labels mismatch: {labels} != {expected}"
    
    # Verify specific positions
    assert labels[0] == -100, f"labels[0] should be -100, got {labels[0]}"
    assert labels[1] == -100, f"labels[1] should be -100, got {labels[1]}"
    assert labels[2] == -100, f"labels[2] should be -100, got {labels[2]}"
    assert labels[3] == 20, f"labels[3] should be 20 (first response token), got {labels[3]}"
    assert labels[4] == 21, f"labels[4] should be 21 (second response token), got {labels[4]}"
    assert labels[5] == 22, f"labels[5] should be 22 (third response token), got {labels[5]}"
    assert labels[6] == 2, f"labels[6] should be 2 (EOS), got {labels[6]}"
    assert labels[7] == -100, f"labels[7] should be -100 (masked), got {labels[7]}"
    
    print(f"  labels = {labels}")
    print(f"  [PASS] make_labels alignment correct")


def test_no_target_leak() -> None:
    """Test that no target leaks into the context at the prediction position."""
    print("\n=== Test 2: No target leak ===")
    P = len(PROMPT_IDS)
    R = len(RESPONSE_IDS)
    input_ids = PROMPT_IDS + RESPONSE_IDS
    labels = make_labels(PROMPT_IDS, RESPONSE_IDS)
    
    # For each position i where labels[i] != -100, verify that
    # labels[i] is NOT in input_ids[0:i] (the context)
    for i in range(len(input_ids)):
        if labels[i] != -100:
            context = input_ids[0:i]
            # The target should NOT be in the context (except for the trivial case
            # where the target is a repeated token, but for our test data, it's not)
            if i == P - 1:
                # Position P-1: the first response token (20) should NOT be in the prompt
                assert 20 not in input_ids[0:i], (
                    f"Target 20 leaked into context at position {i}: {input_ids[0:i]}"
                )
                print(f"  Position {i}: target=20, context={input_ids[0:i]} -> NO LEAK")
    
    print(f"  [PASS] No target leak at position P-1")


def test_labels_shifted_by_one() -> None:
    """Test that labels are shifted by 1 relative to input_ids.
    
    This is the KEY test: for all positions i where labels[i] != -100,
    we verify that labels[i] == input_ids[i+1].
    """
    print("\n=== Test 3: Labels shifted by 1 ===")
    P = len(PROMPT_IDS)
    R = len(RESPONSE_IDS)
    input_ids = PROMPT_IDS + RESPONSE_IDS
    labels = make_labels(PROMPT_IDS, RESPONSE_IDS)
    
    # For all positions i where labels[i] != -100, verify labels[i] == input_ids[i+1]
    for i in range(len(input_ids) - 1):  # i+1 must be valid
        if labels[i] != -100:
            assert labels[i] == input_ids[i+1], (
                f"labels[{i}] = {labels[i]} != input_ids[{i+1}] = {input_ids[i+1]}"
            )
            print(f"  Position {i}: labels[{i}]={labels[i]} == input_ids[{i+1}]={input_ids[i+1]} ✓")
    
    # Verify that the last position is masked
    assert labels[-1] == -100, f"labels[-1] should be -100, got {labels[-1]}"
    print(f"  Position {len(input_ids)-1}: labels[-1]=-100 (masked) ✓")
    
    print(f"  [PASS] Labels correctly shifted by 1")


def test_v1_vs_v2_comparison() -> None:
    """Compare v1 (WRONG) and v2 (FIXED) label alignment."""
    print("\n=== Test 4: v1 vs v2 comparison ===")
    P = len(PROMPT_IDS)
    R = len(RESPONSE_IDS)
    input_ids = PROMPT_IDS + RESPONSE_IDS
    
    # v1 (WRONG): labels = [-100] * P + response_ids
    v1_labels = [-100] * P + RESPONSE_IDS
    
    # v2 (FIXED): labels = [-100] * (P-1) + response_ids + [-100]
    v2_labels = make_labels(PROMPT_IDS, RESPONSE_IDS)
    
    print(f"  input_ids = {input_ids}")
    print(f"  v1_labels = {v1_labels} (WRONG: logits[P-1] masked, logits[P] trained on r0)")
    print(f"  v2_labels = {v2_labels} (FIXED: logits[P-1] trained on r0, logits[P] trained on r1)")
    
    # Verify v1 is WRONG: labels[P-1] = -100 (masked), labels[P] = r0 (trivial)
    assert v1_labels[P-1] == -100, f"v1_labels[P-1] should be -100, got {v1_labels[P-1]}"
    assert v1_labels[P] == RESPONSE_IDS[0], f"v1_labels[P] should be r0={RESPONSE_IDS[0]}, got {v1_labels[P]}"
    
    # Verify v2 is CORRECT: labels[P-1] = r0 (actual task), labels[P] = r1 (correct)
    assert v2_labels[P-1] == RESPONSE_IDS[0], f"v2_labels[P-1] should be r0={RESPONSE_IDS[0]}, got {v2_labels[P-1]}"
    assert v2_labels[P] == RESPONSE_IDS[1], f"v2_labels[P] should be r1={RESPONSE_IDS[1]}, got {v2_labels[P]}"
    
    print(f"  [PASS] v1 vs v2 comparison: v2 correctly shifts labels by 1")


def main() -> None:
    print("=== Causal Shift Unit Test (Needle-FT v2) ===")
    print()
    
    # Run all tests
    test_make_labels()
    test_no_target_leak()
    test_labels_shifted_by_one()
    test_v1_vs_v2_comparison()
    
    print()
    print("=== ALL TESTS PASSED ===")
    sys.exit(0)


if __name__ == "__main__":
    main()
