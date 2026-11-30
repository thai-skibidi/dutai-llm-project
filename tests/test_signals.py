"""Signal handling / graceful shutdown tests — CPU-only.

Covers: stop-flag mechanism, graceful stop saves a final checkpoint,
full subprocess SIGTERM integration (via --device cpu, no GPU).
"""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import src.train as train_mod
from src.config import ModelConfig, TrainConfig
from src.train import run_training, validate_checkpoint


def make_data(tmp: str, name: str, n_tokens: int, seed: int) -> str:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 100, size=n_tokens, dtype=np.uint32)
    path = os.path.join(tmp, name)
    arr.tofile(path)
    with open(path + ".meta.json", "w") as f:
        json.dump({"tokens": int(n_tokens), "source": f"test:{name}"}, f)
    return path


def make_cfg(tmp: str, name: str, **train_overrides):
    mc = ModelConfig(
        d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16,
        intermediate_size=128, vocab_size=128, max_context=64,
        n_experts=0, expert_intermediate_size=64, top_k=2, aux_loss_coef=0.01,
    )
    base = dict(
        seq_len=16, batch_size=4, grad_accum_steps=1,
        lr=1e-3, min_lr=1e-4, warmup_steps=5, total_steps=100,
        weight_decay=0.1, beta1=0.9, beta2=0.95, grad_clip=1.0,
        precision="fp32", grad_checkpointing=False,
        log_interval=1, val_interval=100, ckpt_interval=100,
        ckpt_dir=os.path.join(tmp, "ckpts"), log_dir=os.path.join(tmp, "logs"),
        resume=None, early_stopping=False,
    )
    base.update(train_overrides)
    tc = TrainConfig(**base)
    tc._config_name = name
    return mc, tc


def test_stop_flag_mechanism():
    """stop_check returning True stops the loop and saves a final checkpoint."""
    tmp = tempfile.mkdtemp()
    train_bin = make_data(tmp, "train.bin", 4096, seed=1)
    val_bin = make_data(tmp, "val.bin", 256, seed=2)
    mc, tc = make_cfg(tmp, "sig", train_bin=train_bin, val_bin=val_bin, total_steps=100)
    calls = {"n": 0}

    def stop_after_5():
        calls["n"] += 1
        return calls["n"] > 5  # stop after 5 steps

    res = run_training(mc, tc, torch.device("cpu"), stop_check=stop_after_5)
    assert res["stop_reason"] == "signal"
    assert res["step"] == 5
    fin = os.path.join(tc.ckpt_dir, "sig_final.pt")
    assert os.path.exists(fin)
    validate_checkpoint(fin)
    ck = torch.load(fin, map_location="cpu", weights_only=False)
    assert ck["step"] == 5


def test_signal_handler_sets_flag():
    """The ACTUAL handler (module-level signal_handler in src.train) must set
    the flag and print the graceful-stop message."""
    from contextlib import redirect_stdout
    import io
    old = train_mod.STOP_REQUESTED
    train_mod.STOP_REQUESTED = False
    buf = io.StringIO()
    with redirect_stdout(buf):
        train_mod.signal_handler(15, None)  # real handler call (SIGTERM)
    assert train_mod.STOP_REQUESTED is True, "handler did not set the flag"
    assert "signal 15 received" in buf.getvalue(), \
        f"handler did not print the message: {buf.getvalue()!r}"
    train_mod.STOP_REQUESTED = old


def test_sigterm_subprocess():
    """Full integration: launch `python3 src/train.py --device cpu`, send
    SIGTERM, expect exit 0 + graceful message + valid final checkpoint."""
    tmp = tempfile.mkdtemp()
    train_bin = make_data(tmp, "train.bin", 8192, seed=1)
    val_bin = make_data(tmp, "val.bin", 256, seed=2)
    mc, tc = make_cfg(tmp, "sigsub", train_bin=train_bin, val_bin=val_bin,
                     total_steps=100000)
    cfg_path = os.path.join(tmp, "cfg.yaml")
    import yaml
    from src.config import save_config
    save_config(mc, tc, cfg_path)

    repo = os.path.join(os.path.dirname(__file__), "..")
    proc = subprocess.Popen(
        [sys.executable, "src/train.py", "--config", cfg_path, "--device", "cpu"],
        cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    # wait until the first training step is logged (or timeout).
    # select() makes the wait non-blocking so the deadline is actually
    # effective (a bare readline() would block indefinitely if no output
    # ever arrives).
    import select
    deadline = time.time() + 120
    started = False
    out_lines = []
    while time.time() < deadline:
        ready, _, _ = select.select([proc.stdout], [], [], 1.0)
        if ready:
            line = proc.stdout.readline()
            if not line:
                if proc.poll() is not None:
                    break
                continue
            out_lines.append(line)
            if '"step": 1' in line or '"step": 2' in line:
                started = True
                break
        elif proc.poll() is not None:
            # process exited without printing a step line
            out_lines.append(proc.stdout.read())
            break
    assert started, f"training did not start (timeout or early exit); output: {''.join(out_lines)[-2000:]}"

    time.sleep(2)  # let a few steps run
    proc.send_signal(signal.SIGTERM)
    try:
        out, _ = proc.communicate(timeout=120)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
        assert False, f"process did not exit after SIGTERM; output tail: {out[-2000:]}"
    full = "".join(out_lines) + out
    assert "signal 15 received" in full or "graceful stop" in full, \
        f"no graceful-stop message; tail: {full[-2000:]}"
    assert proc.returncode == 0, f"exit code {proc.returncode}; tail: {full[-2000:]}"
    # main() derives the ckpt prefix from the CONFIG FILE name (cfg.yaml)
    fin = os.path.join(tc.ckpt_dir, "cfg_final.pt")
    assert os.path.exists(fin), \
        f"final checkpoint missing after SIGTERM; dir has: {os.listdir(tc.ckpt_dir)}"
    validate_checkpoint(fin)


if __name__ == "__main__":
    test_stop_flag_mechanism()
    test_signal_handler_sets_flag()
    test_sigterm_subprocess()
    print("signals: all tests passed")
