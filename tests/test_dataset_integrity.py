"""Dataset integrity tests — CPU-only, synthetic data.

Covers: verify_dataset (token count vs metadata, token-ID range),
verify_split_isolation (distinct vs identical files), CLI exit codes.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.verify_splits import (
    verify_dataset,
    verify_split_isolation,
    file_fingerprint,
)
from src.config import ModelConfig, TrainConfig


def make_data(tmp: str, name: str, n_tokens: int, seed: int) -> str:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 100, size=n_tokens, dtype=np.uint32)
    path = os.path.join(tmp, name)
    arr.tofile(path)
    with open(path + ".meta.json", "w") as f:
        json.dump({"tokens": int(n_tokens), "source": f"test:{name}"}, f)
    return path


def test_verify_dataset_ok():
    tmp = tempfile.mkdtemp()
    p = make_data(tmp, "a.bin", 1000, seed=1)
    info = verify_dataset(p, vocab=128)
    assert info["ok"]
    assert info["tokens"] == 1000
    assert info["meta_tokens"] == 1000


def test_verify_dataset_meta_mismatch():
    tmp = tempfile.mkdtemp()
    p = make_data(tmp, "a.bin", 1000, seed=1)
    # corrupt the metadata
    with open(p + ".meta.json", "w") as f:
        json.dump({"tokens": 999, "source": "test"}, f)
    try:
        verify_dataset(p)
        assert False, "should have raised ValueError"
    except ValueError as e:
        assert "mismatch" in str(e)


def test_verify_dataset_missing_meta():
    tmp = tempfile.mkdtemp()
    rng = np.random.default_rng(1)
    p = os.path.join(tmp, "a.bin")
    rng.integers(0, 100, size=100, dtype=np.uint32).tofile(p)
    try:
        verify_dataset(p)
        assert False, "should have raised ValueError (missing meta)"
    except ValueError:
        pass


def test_verify_dataset_meta_missing_tokens_field():
    """A meta file without the 'tokens' field must raise, not silently
    return ok=True."""
    tmp = tempfile.mkdtemp()
    rng = np.random.default_rng(1)
    p = os.path.join(tmp, "a.bin")
    rng.integers(0, 100, size=100, dtype=np.uint32).tofile(p)
    with open(p + ".meta.json", "w") as f:
        json.dump({"source": "test"}, f)  # no 'tokens' field
    try:
        verify_dataset(p)
        assert False, "should have raised ValueError (missing tokens field)"
    except ValueError as e:
        assert "tokens" in str(e)


def test_meta_tokens_bool_true_rejected():
    """tokens: true (bool) must be rejected — bool is an int subclass in
    Python, so the check must use type(...) is int."""
    tmp = tempfile.mkdtemp()
    rng = np.random.default_rng(1)
    p = os.path.join(tmp, "a.bin")
    rng.integers(0, 100, size=100, dtype=np.uint32).tofile(p)
    with open(p + ".meta.json", "w") as f:
        json.dump({"tokens": True, "source": "test"}, f)
    try:
        verify_dataset(p)
        assert False, "should have raised ValueError (bool tokens)"
    except ValueError as e:
        assert "not an integer" in str(e)


def test_meta_tokens_bool_false_rejected():
    tmp = tempfile.mkdtemp()
    rng = np.random.default_rng(1)
    p = os.path.join(tmp, "a.bin")
    rng.integers(0, 100, size=100, dtype=np.uint32).tofile(p)
    with open(p + ".meta.json", "w") as f:
        json.dump({"tokens": False, "source": "test"}, f)
    try:
        verify_dataset(p)
        assert False, "should have raised ValueError (bool tokens)"
    except ValueError as e:
        assert "not an integer" in str(e)


def test_metadata_not_a_dict_rejected():
    """Valid JSON but wrong type (null, list, string, number) must raise
    ValueError — never let a TypeError escape validation."""
    for bad in (None, [1, 2, 3], "tokens", 123):
        tmp = tempfile.mkdtemp()
        rng = np.random.default_rng(1)
        p = os.path.join(tmp, "a.bin")
        rng.integers(0, 100, size=100, dtype=np.uint32).tofile(p)
        with open(p + ".meta.json", "w") as f:
            json.dump(bad, f)
        try:
            verify_dataset(p)
            assert False, f"should have raised ValueError (meta={bad!r})"
        except ValueError as e:
            assert "not a JSON object" in str(e), \
                f"wrong message for meta={bad!r}: {e}"
        except TypeError as e:
            assert False, f"TypeError escaped validation for meta={bad!r}: {e}"


def test_fingerprint_params_rejected():
    """n_samples and sample_bytes: 0, negative, and bool must be rejected."""
    tmp = tempfile.mkdtemp()
    p = make_data(tmp, "a.bin", 5000, seed=1)
    for bad in (0, -1, True, False):
        try:
            file_fingerprint(p, n_samples=bad)
            assert False, f"should have raised ValueError (n_samples={bad!r})"
        except ValueError as e:
            assert "n_samples" in str(e)
        try:
            file_fingerprint(p, sample_bytes=bad)
            assert False, f"should have raised ValueError (sample_bytes={bad!r})"
        except ValueError as e:
            assert "sample_bytes" in str(e)


def test_sample_blocks_rejected():
    """sample_blocks=0 and negative values must be rejected."""
    tmp = tempfile.mkdtemp()
    p = make_data(tmp, "a.bin", 1000, seed=1)
    for bad in (0, -1):
        try:
            verify_dataset(p, sample_blocks=bad)
            assert False, f"should have raised ValueError (sample_blocks={bad})"
        except ValueError as e:
            assert "sample_blocks" in str(e)


def test_vocab_rejected():
    """vocab=0 and negative values must be rejected when provided."""
    tmp = tempfile.mkdtemp()
    p = make_data(tmp, "a.bin", 1000, seed=1)
    for bad in (0, -5):
        try:
            verify_dataset(p, vocab=bad)
            assert False, f"should have raised ValueError (vocab={bad})"
        except ValueError as e:
            assert "vocab" in str(e)


def test_empty_dataset_rejected():
    """A 0-byte .bin (0 tokens) must be rejected, not reported valid."""
    tmp = tempfile.mkdtemp()
    p = os.path.join(tmp, "a.bin")
    open(p, "wb").close()  # 0-byte file
    with open(p + ".meta.json", "w") as f:
        json.dump({"tokens": 0, "source": "test"}, f)
    try:
        verify_dataset(p)
        assert False, "should have raised ValueError (empty dataset)"
    except ValueError as e:
        assert "empty" in str(e)


def test_cli_missing_file_no_traceback():
    """CLI with a non-existent file: [FAIL] message, exit 1, NO traceback."""
    tmp = tempfile.mkdtemp()
    b = make_data(tmp, "b.bin", 1000, seed=2)
    repo = os.path.join(os.path.dirname(__file__), "..")
    r = subprocess.run(
        [sys.executable, "src/data/verify_splits.py",
         "--train", os.path.join(tmp, "does_not_exist.bin"),
         "--val", b, "--vocab", "128"],
        cwd=repo, capture_output=True, text=True,
    )
    assert r.returncode == 1, f"expected exit 1, got {r.returncode}"
    assert "[FAIL]" in r.stdout, f"no [FAIL] message: {r.stdout[-500:]}"
    assert "Traceback" not in r.stderr, f"traceback leaked: {r.stderr[-500:]}"
    assert "Traceback" not in r.stdout, f"traceback leaked to stdout: {r.stdout[-500:]}"


def test_single_gpu_missing_dataset_aborts():
    """Single-GPU: a missing dataset must abort (exit 1) BEFORE training
    starts — no 'dataset not found yet' continue."""
    tmp = tempfile.mkdtemp()
    from src.config import save_config
    mc = ModelConfig(
        d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16,
        intermediate_size=128, vocab_size=128, max_context=64,
        n_experts=0, expert_intermediate_size=64, top_k=2, aux_loss_coef=0.01,
    )
    tc = TrainConfig(
        train_bin=os.path.join(tmp, "missing_train.bin"),  # does not exist
        val_bin=os.path.join(tmp, "missing_val.bin"),
        seq_len=16, batch_size=4, grad_accum_steps=1,
        lr=1e-3, min_lr=1e-4, warmup_steps=5, total_steps=10,
        weight_decay=0.1, beta1=0.9, beta2=0.95, grad_clip=1.0,
        precision="fp32", grad_checkpointing=False,
        log_interval=1, val_interval=100, ckpt_interval=100,
        ckpt_dir=os.path.join(tmp, "ck"), log_dir=os.path.join(tmp, "lg"),
        resume=None, early_stopping=False,
    )
    cfg_path = os.path.join(tmp, "cfg.yaml")
    save_config(mc, tc, cfg_path)

    import src.train as train_mod
    from contextlib import redirect_stdout
    import io
    old_argv = sys.argv
    buf = io.StringIO()
    try:
        sys.argv = ["train.py", "--config", cfg_path, "--device", "cpu"]
        with redirect_stdout(buf):
            train_mod.main()
        assert False, "main() should have exited (SystemExit)"
    except SystemExit as e:
        assert e.code == 1, f"expected exit code 1, got {e.code}"
    finally:
        sys.argv = old_argv
    out = buf.getvalue()
    assert "dataset integrity check FAILED" in out, \
        f"no failure message: {out[-500:]}"
    assert "train tokens=" not in out, "training started despite missing dataset"
    assert "dataset not found yet" not in out, \
        "must not print 'dataset not found yet' and continue"


def test_verify_dataset_token_range():
    tmp = tempfile.mkdtemp()
    rng = np.random.default_rng(1)
    p = os.path.join(tmp, "a.bin")
    arr = rng.integers(0, 100, size=1000, dtype=np.uint32)
    arr[0] = 9999  # out of range for vocab=128
    arr.tofile(p)
    with open(p + ".meta.json", "w") as f:
        json.dump({"tokens": 1000, "source": "test"}, f)
    try:
        verify_dataset(p, vocab=128)
        assert False, "should have raised ValueError (token out of range)"
    except ValueError as e:
        assert "out of range" in str(e)


def test_split_isolation_distinct():
    tmp = tempfile.mkdtemp()
    a = make_data(tmp, "a.bin", 1000, seed=1)
    b = make_data(tmp, "b.bin", 1000, seed=2)
    assert verify_split_isolation(a, b) is True


def test_split_isolation_identical():
    tmp = tempfile.mkdtemp()
    a = make_data(tmp, "a.bin", 1000, seed=1)
    # b is a copy of a
    b = os.path.join(tmp, "b.bin")
    with open(a, "rb") as f:
        data = f.read()
    with open(b, "wb") as f:
        f.write(data)
    with open(b + ".meta.json", "w") as f:
        json.dump({"tokens": 1000, "source": "test"}, f)
    assert verify_split_isolation(a, b) is False


def test_fingerprint_deterministic():
    tmp = tempfile.mkdtemp()
    a = make_data(tmp, "a.bin", 5000, seed=1)
    assert file_fingerprint(a) == file_fingerprint(a)


def test_cli_exit_codes():
    tmp = tempfile.mkdtemp()
    a = make_data(tmp, "a.bin", 1000, seed=1)
    b = make_data(tmp, "b.bin", 1000, seed=2)
    repo = os.path.join(os.path.dirname(__file__), "..")
    # good case -> exit 0
    r = subprocess.run(
        [sys.executable, "src/data/verify_splits.py",
         "--train", a, "--val", b, "--vocab", "128"],
        cwd=repo, capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stderr
    # identical files -> exit 1
    b2 = os.path.join(tmp, "b2.bin")
    with open(a, "rb") as f:
        data = f.read()
    with open(b2, "wb") as f:
        f.write(data)
    with open(b2 + ".meta.json", "w") as f:
        json.dump({"tokens": 1000, "source": "test"}, f)
    r2 = subprocess.run(
        [sys.executable, "src/data/verify_splits.py",
         "--train", a, "--val", b2, "--vocab", "128"],
        cwd=repo, capture_output=True, text=True,
    )
    assert r2.returncode == 1, f"expected exit 1 for identical files, got {r2.returncode}"
    assert "IDENTICAL" in r2.stdout


if __name__ == "__main__":
    test_verify_dataset_ok()
    test_verify_dataset_meta_mismatch()
    test_verify_dataset_missing_meta()
    test_verify_dataset_meta_missing_tokens_field()
    test_meta_tokens_bool_true_rejected()
    test_meta_tokens_bool_false_rejected()
    test_metadata_not_a_dict_rejected()
    test_fingerprint_params_rejected()
    test_sample_blocks_rejected()
    test_vocab_rejected()
    test_empty_dataset_rejected()
    test_verify_dataset_token_range()
    test_split_isolation_distinct()
    test_split_isolation_identical()
    test_fingerprint_deterministic()
    test_cli_exit_codes()
    test_cli_missing_file_no_traceback()
    test_single_gpu_missing_dataset_aborts()
    print("dataset integrity: all tests passed")
