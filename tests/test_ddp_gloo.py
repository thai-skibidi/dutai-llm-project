"""DDP 2-rank tests on CPU (gloo backend) — no GPU required.

Covers (per review round 2):
  1. DDP forward/backward through the wrapper actually synchronizes
     gradients between two ranks (different init + different data).
  2. MoE running-stat buffers are NOT overwritten by DDP buffer broadcast
     (broadcast_buffers=False): rank 1 keeps its own accumulation.
  3. Checkpoint failure on rank 0: no deadlock, error reported on all
     ranks, previous checkpoint intact.
  4. NaN on rank 0: the stop decision is synchronized (all_reduce MAX),
     both ranks stop, checkpoint valid with both ranks' RNG states.

Each test launches 2 subprocesses (gloo, 127.0.0.1). A hang = deadlock =
test failure (timeout).
"""
import json
import os
import subprocess
import sys
import tempfile
import textwrap

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def run_2rank(script_body: str, port: int, timeout: int = 180) -> tuple[int, int, str, str]:
    """Run a scenario script on 2 processes. Returns (rc0, rc1, out0, out1)."""
    tmp = tempfile.mkdtemp()
    script = os.path.join(tmp, "scenario.py")
    with open(script, "w") as f:
        f.write(textwrap.dedent(script_body))
    procs = []
    for rank in (0, 1):
        env = dict(os.environ)
        env.update({"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port),
                    "RANK": str(rank), "WORLD_SIZE": "2"})
        procs.append(subprocess.Popen(
            [sys.executable, script], env=env, cwd=REPO,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
    results = []
    for p in procs:
        try:
            out, _ = p.communicate(timeout=timeout)
            results.append((p.returncode, out))
        except subprocess.TimeoutExpired:
            p.kill()
            out, _ = p.communicate()
            results.append((124, out + "\n[TIMEOUT — possible DEADLOCK]"))
    return results[0][0], results[1][0], results[0][1], results[1][1]


SMALL_MC = """
from src.config import ModelConfig
mc = ModelConfig(d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16,
                intermediate_size=128, vocab_size=128, max_context=64,
                n_experts={ne}, expert_intermediate_size=64, top_k=2, aux_loss_coef=0.01)
"""


def test_ddp_gradient_sync():
    """Different init + different data per rank; after 1 forward+backward
    through the DDP wrapper, the gradient sums must be EQUAL on both ranks
    (DDP all-reduces gradients in backward)."""
    body = f"""
import os, sys
import torch
import torch.distributed as dist
sys.path.insert(0, {REPO!r})
from src.config import ModelConfig
from src.model.model import MiniLLM

rank = int(os.environ["RANK"])
dist.init_process_group("gloo")
torch.manual_seed(100 + rank)  # DIFFERENT init per rank
mc = ModelConfig(d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16,
                intermediate_size=128, vocab_size=128, max_context=64)
m = MiniLLM(mc)
model = torch.nn.parallel.DistributedDataParallel(m, broadcast_buffers=False)
x = torch.randint(0, 100, (4, 16))  # different data per rank (different seed)
logits, aux = model(x)
loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 128), x.reshape(-1))
loss.backward()
g = torch.stack([p.grad.abs().sum() for p in m.parameters()]).sum()
all_g = [torch.zeros(()) for _ in range(2)]  # gloo all_gather needs 0-dim
dist.all_gather(all_g, g)
p = m.embed.weight.sum()
all_p = [torch.zeros(()) for _ in range(2)]
dist.all_gather(all_p, p)  # BOTH ranks must join both collectives
if rank == 0:
    ok = torch.allclose(all_g[0], all_g[1], atol=1e-4)
    print(f"GRAD_SYNC {{'OK' if ok else 'FAIL'}}: {{all_g[0].item():.6f}} vs {{all_g[1].item():.6f}}")
    print(f"PARAM_SYNC {{'OK' if torch.allclose(all_p[0], all_p[1]) else 'FAIL'}}")
dist.destroy_process_group()
"""
    rc0, rc1, out0, out1 = run_2rank(body, 29601)
    assert rc0 == 0 and rc1 == 0, f"rc0={rc0} rc1={rc1}\n--- rank0:\n{out0[-1500:]}\n--- rank1:\n{out1[-1500:]}"
    assert "GRAD_SYNC OK" in out0, f"gradient not synced; rank0: {out0[-1500:]}"
    assert "PARAM_SYNC OK" in out0, f"params not synced; rank0: {out0[-1500:]}"


def test_ddp_moe_buffers_not_overwritten():
    """broadcast_buffers=False: rank 1 does 3 tracked forwards, rank 0 does
    2. Rank 1's buffer must equal 3x its own tokens (NOT overwritten by a
    broadcast of rank 0's buffer, which would give 2x)."""
    body = f"""
import os, sys
import torch
import torch.distributed as dist
sys.path.insert(0, {REPO!r})
from src.config import ModelConfig
from src.model.model import MiniLLM

rank = int(os.environ["RANK"])
dist.init_process_group("gloo")
torch.manual_seed(0)  # same init; DDP init_sync makes them identical
mc = ModelConfig(d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16,
                intermediate_size=128, vocab_size=128, max_context=64,
                n_experts=4, expert_intermediate_size=64, top_k=2, aux_loss_coef=0.01)
m = MiniLLM(mc)
model = torch.nn.parallel.DistributedDataParallel(m, broadcast_buffers=False)
n_fwd = 2 if rank == 0 else 3
for _ in range(n_fwd):
    x = torch.randint(0, 100, (4, 16))
    model(x, track_stats=True)
ffn = m.blocks[0].ffn
s = ffn.expert_token_counts.sum().item()
# the buffer counts (token, slot) pairs: top_k=2 slots per token
expected = n_fwd * 4 * 16 * 2
print(f"BUFFER rank{{rank}}: sum={{s}} expected={{expected}} {{'OK' if s == expected else 'FAIL'}}")
dist.destroy_process_group()
"""
    rc0, rc1, out0, out1 = run_2rank(body, 29602)
    assert rc0 == 0 and rc1 == 0, f"rc0={rc0} rc1={rc1}\n--- rank0:\n{out0[-1500:]}\n--- rank1:\n{out1[-1500:]}"
    assert "BUFFER rank0: sum=256.0 expected=256 OK" in out0, f"rank0: {out0[-1500:]}"
    assert "BUFFER rank1: sum=384.0 expected=384 OK" in out1, \
        f"rank1 buffer was overwritten by broadcast; rank1: {out1[-1500:]}"


def test_ddp_ckpt_failure_no_deadlock():
    """Rank 0's save_checkpoint is patched to raise. Expected: NO deadlock,
    error reported on BOTH ranks, the pre-existing checkpoint stays intact,
    no new checkpoint file is created."""
    tmp = tempfile.mkdtemp()
    # pre-create a "previous" checkpoint
    prev = os.path.join(tmp, "ck", "p_step0.pt")
    os.makedirs(os.path.dirname(prev), exist_ok=True)
    torch.save({"marker": torch.tensor([1.0, 2.0])}, prev)
    prev_bytes = open(prev, "rb").read()

    body = f"""
import os, sys
import torch
import torch.distributed as dist
sys.path.insert(0, {REPO!r})
import src.train as tm

rank = int(os.environ["RANK"])
dist.init_process_group("gloo")
if rank == 0:
    def failing(*a, **k):
        raise OSError("simulated write failure")
    tm.save_checkpoint = failing
torch.manual_seed(42)
from src.config import ModelConfig, TrainConfig
mc = ModelConfig(d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16,
                intermediate_size=128, vocab_size=128, max_context=64)
tc = TrainConfig(train_bin={tmp + '/train.bin'!r}, val_bin={tmp + '/val.bin'!r},
                seq_len=16, batch_size=4, grad_accum_steps=1,
                lr=1e-3, min_lr=1e-4, warmup_steps=2, total_steps=2,
                weight_decay=0.1, beta1=0.9, beta2=0.95, grad_clip=1.0,
                precision="fp32", grad_checkpointing=False,
                log_interval=1, val_interval=1000, ckpt_interval=1,
                ckpt_dir={tmp + '/ck'!r}, log_dir={tmp + '/lg'!r},
                resume=None, early_stopping=False)
tc._config_name = "p"
res = tm.run_training(mc, tc, torch.device("cpu"), ddp=True, rank=rank, world=2)
print(f"RESULT rank{{rank}}: {{res['stop_reason']}}")
"""
    # small synthetic data
    for name, n, seed in (("train.bin", 2048, 1), ("val.bin", 256, 2)):
        rng = np.random.default_rng(seed)
        rng.integers(0, 100, size=n, dtype=np.uint32).tofile(os.path.join(tmp, name))
        with open(os.path.join(tmp, name + ".meta.json"), "w") as f:
            json.dump({"tokens": n, "source": "test"}, f)

    rc0, rc1, out0, out1 = run_2rank(body, 29603)
    assert rc0 == 0 and rc1 == 0, \
        f"DEADLOCK or crash: rc0={rc0} rc1={rc1}\n--- rank0:\n{out0[-2000:]}\n--- rank1:\n{out1[-2000:]}"
    assert "save failed" in out0, f"rank0 did not report the failure; {out0[-1500:]}"
    assert "save failed" in out1, f"rank1 did not receive the failure notice; {out1[-1500:]}"
    assert "RESULT rank0: checkpoint_error" in out0, f"rank0: {out0[-1500:]}"
    assert "RESULT rank1: checkpoint_error" in out1, f"rank1: {out1[-1500:]}"
    # previous checkpoint intact (byte-identical)
    assert open(prev, "rb").read() == prev_bytes, "previous checkpoint was clobbered"
    # no new checkpoint file created
    new_files = [f for f in os.listdir(os.path.dirname(prev))
                if f.endswith(".pt") and f != "p_step0.pt"]
    assert not new_files, f"broken checkpoint files left: {new_files}"
    assert not [f for f in os.listdir(os.path.dirname(prev)) if f.endswith(".tmp")], \
        "tmp file left behind"


def test_ddp_nan_sync():
    """Rank 0 gets a NaN loss on step 2 (patched CE). The stop decision must
    be synchronized: BOTH ranks stop with nan_inf (no deadlock), and the
    checkpoint contains both ranks' RNG states."""
    tmp = tempfile.mkdtemp()
    for name, n, seed in (("train.bin", 4096, 1), ("val.bin", 256, 2)):
        rng = np.random.default_rng(seed)
        rng.integers(0, 100, size=n, dtype=np.uint32).tofile(os.path.join(tmp, name))
        with open(os.path.join(tmp, name + ".meta.json"), "w") as f:
            json.dump({"tokens": n, "source": "test"}, f)

    body = f"""
import os, sys
import torch
import torch.distributed as dist
sys.path.insert(0, {REPO!r})
import src.train as tm

rank = int(os.environ["RANK"])
dist.init_process_group("gloo")
if rank == 0:
    import torch.nn.functional as F
    orig = F.cross_entropy
    state = {{}}
    def fake(*a, **k):
        state["n"] = state.get("n", 0) + 1
        r = orig(*a, **k)
        if state["n"] >= 2:
            return r * float("nan")
        return r
    tm.F.cross_entropy = fake
torch.manual_seed(42)
from src.config import ModelConfig, TrainConfig
mc = ModelConfig(d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16,
                intermediate_size=128, vocab_size=128, max_context=64)
tc = TrainConfig(train_bin={tmp + '/train.bin'!r}, val_bin={tmp + '/val.bin'!r},
                seq_len=16, batch_size=4, grad_accum_steps=1,
                lr=1e-3, min_lr=1e-4, warmup_steps=2, total_steps=100,
                weight_decay=0.1, beta1=0.9, beta2=0.95, grad_clip=1.0,
                precision="fp32", grad_checkpointing=False,
                log_interval=1, val_interval=1000, ckpt_interval=1000,
                ckpt_dir={tmp + '/ck'!r}, log_dir={tmp + '/lg'!r},
                resume=None, early_stopping=False)
tc._config_name = "n"
res = tm.run_training(mc, tc, torch.device("cpu"), ddp=True, rank=rank, world=2)
print(f"RESULT rank{{rank}}: {{res['stop_reason']}}")
"""
    rc0, rc1, out0, out1 = run_2rank(body, 29604)
    assert rc0 == 0 and rc1 == 0, \
        f"DEADLOCK or crash: rc0={rc0} rc1={rc1}\n--- rank0:\n{out0[-2000:]}\n--- rank1:\n{out1[-2000:]}"
    assert "RESULT rank0: nan_inf" in out0, f"rank0: {out0[-1500:]}"
    assert "RESULT rank1: nan_inf" in out1, f"rank1 did not stop (no sync); {out1[-1500:]}"
    assert "NaN/Inf detected" in out0
    # checkpoint saved with both ranks' RNG states
    ck_path = os.path.join(tmp, "ck", "n_step1.pt")
    assert os.path.exists(ck_path), f"no checkpoint; dir: {os.listdir(os.path.join(tmp, 'ck'))}"
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    assert set(ck["rng"].keys()) == {0, 1}, f"rng keys: {set(ck['rng'].keys())}"
    for r in (0, 1):
        for k in ("python", "numpy", "torch_cpu"):
            assert k in ck["rng"][r], f"rank {r} rng missing {k}"


def test_ddp_ckpt_write_failure_no_deadlock():
    """Rank 0's torch.save fails MID-WRITE (partial file + OSError, e.g.
    disk full) — a real write failure, not a save_checkpoint-level patch.
    Expected: NO deadlock, error reported on BOTH ranks, previous checkpoint
    intact, and NO partial .tmp file left behind (atomic_save cleanup)."""
    tmp = tempfile.mkdtemp()
    # pre-create a "previous" checkpoint
    prev = os.path.join(tmp, "ck", "p_step0.pt")
    os.makedirs(os.path.dirname(prev), exist_ok=True)
    torch.save({"marker": torch.tensor([1.0, 2.0])}, prev)
    prev_bytes = open(prev, "rb").read()

    body = f"""
import os, sys
import torch
import torch.distributed as dist
sys.path.insert(0, {REPO!r})
import src.train as tm

rank = int(os.environ["RANK"])
dist.init_process_group("gloo")
if rank == 0:
    orig_save = torch.save
    def failing_save(payload, path, **kw):
        if isinstance(path, str):
            # real file write: partial write, then failure (e.g. disk full).
            # (file objects like BytesIO are internal pickle usage — pass through)
            with open(path, "wb") as f:
                f.write(b"partial garbage")
            raise OSError("simulated mid-write failure (disk full)")
        return orig_save(payload, path, **kw)
    torch.save = failing_save
torch.manual_seed(42)
from src.config import ModelConfig, TrainConfig
mc = ModelConfig(d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16,
                intermediate_size=128, vocab_size=128, max_context=64)
tc = TrainConfig(train_bin={tmp + '/train.bin'!r}, val_bin={tmp + '/val.bin'!r},
                seq_len=16, batch_size=4, grad_accum_steps=1,
                lr=1e-3, min_lr=1e-4, warmup_steps=2, total_steps=2,
                weight_decay=0.1, beta1=0.9, beta2=0.95, grad_clip=1.0,
                precision="fp32", grad_checkpointing=False,
                log_interval=1, val_interval=1000, ckpt_interval=1,
                ckpt_dir={tmp + '/ck'!r}, log_dir={tmp + '/lg'!r},
                resume=None, early_stopping=False)
tc._config_name = "p"
res = tm.run_training(mc, tc, torch.device("cpu"), ddp=True, rank=rank, world=2)
print(f"RESULT rank{{rank}}: {{res['stop_reason']}}")
"""
    for name, n, seed in (("train.bin", 2048, 1), ("val.bin", 256, 2)):
        rng = np.random.default_rng(seed)
        rng.integers(0, 100, size=n, dtype=np.uint32).tofile(os.path.join(tmp, name))
        with open(os.path.join(tmp, name + ".meta.json"), "w") as f:
            json.dump({"tokens": n, "source": "test"}, f)

    rc0, rc1, out0, out1 = run_2rank(body, 29605)
    assert rc0 == 0 and rc1 == 0, \
        f"DEADLOCK or crash: rc0={rc0} rc1={rc1}\n--- rank0:\n{out0[-2000:]}\n--- rank1:\n{out1[-2000:]}"
    assert "save failed" in out0, f"rank0 did not report the failure; {out0[-1500:]}"
    assert "save failed" in out1, f"rank1 did not receive the failure notice; {out1[-1500:]}"
    assert "RESULT rank0: checkpoint_error" in out0, f"rank0: {out0[-1500:]}"
    assert "RESULT rank1: checkpoint_error" in out1, f"rank1: {out1[-1500:]}"
    # previous checkpoint intact (byte-identical)
    assert open(prev, "rb").read() == prev_bytes, "previous checkpoint was clobbered"
    # no partial .tmp file left behind (atomic_save cleanup on write failure)
    assert not [f for f in os.listdir(os.path.dirname(prev)) if f.endswith(".tmp")], \
        "partial .tmp file left behind after a mid-write failure"
    # no broken checkpoint files created
    new_files = [f for f in os.listdir(os.path.dirname(prev))
                if f.endswith(".pt") and f != "p_step0.pt"]
    assert not new_files, f"broken checkpoint files left: {new_files}"


def test_ddp_dataset_failure_no_deadlock():
    """One rank's dataset validation fails (patched verify_dataset on rank
    0). The outcome must be synchronized (all_reduce MAX): BOTH ranks
    abort with exit 1 before run_training — no deadlock, no rank proceeds
    alone into a collective."""
    tmp = tempfile.mkdtemp()
    for name, n, seed in (("train.bin", 2048, 1), ("val.bin", 256, 2)):
        rng = np.random.default_rng(seed)
        rng.integers(0, 100, size=n, dtype=np.uint32).tofile(os.path.join(tmp, name))
        with open(os.path.join(tmp, name + ".meta.json"), "w") as f:
            json.dump({"tokens": n, "source": "test"}, f)

    body = f"""
import os, sys
import torch
import torch.distributed as dist
sys.path.insert(0, {REPO!r})
import src.train as tm
import src.data.verify_splits as vs

rank = int(os.environ["RANK"])
dist.init_process_group("gloo")
if rank == 0:
    def failing(*a, **k):
        raise ValueError("simulated dataset validation failure")
    vs.verify_dataset = failing
from src.config import ModelConfig, TrainConfig
mc = ModelConfig(d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16,
                intermediate_size=128, vocab_size=128, max_context=64)
tc = TrainConfig(train_bin={tmp + '/train.bin'!r}, val_bin={tmp + '/val.bin'!r},
                seq_len=16, batch_size=4, grad_accum_steps=1,
                lr=1e-3, min_lr=1e-4, warmup_steps=2, total_steps=2,
                weight_decay=0.1, beta1=0.9, beta2=0.95, grad_clip=1.0,
                precision="fp32", grad_checkpointing=False,
                log_interval=1, val_interval=1000, ckpt_interval=1000,
                ckpt_dir={tmp + '/ck'!r}, log_dir={tmp + '/lg'!r},
                resume=None, early_stopping=False)
# SystemExit(1) from check_dataset propagates -> process exit code 1
tm.check_dataset(mc, tc, ddp=True, rank=rank, world=2,
                device=torch.device("cpu"))
print(f"CHECK rank{{rank}}: NO EXIT (unexpected)")
"""
    rc0, rc1, out0, out1 = run_2rank(body, 29606)
    # both ranks must exit with code 1 (abort), no deadlock
    assert rc0 == 1, f"rank0 should exit 1, got {rc0}; {out0[-1500:]}"
    assert rc1 == 1, f"rank1 should exit 1 (synchronized abort), got {rc1}; {out1[-1500:]}"
    assert "NO EXIT" not in out0, f"rank0 did not abort: {out0[-1500:]}"
    assert "NO EXIT" not in out1, f"rank1 did not abort (no sync): {out1[-1500:]}"
    # only rank 0 prints the error (no duplicate logs)
    assert "dataset integrity check FAILED" in out0
    assert "simulated dataset validation failure" in out0
    # no training started on either rank
    assert "train tokens=" not in out0, "rank0 started training despite failure"
    assert "train tokens=" not in out1, "rank1 started training despite failure"


def test_ddp_malformed_metadata_no_deadlock():
    """A REAL malformed metadata file (valid JSON, wrong type: a list) on
    the shared dataset. Both ranks' check_dataset must catch it as a
    ValueError (dataset_ok=False BEFORE the all_reduce — no rank may exit
    or crash before the collective), then abort together. Verifies: both
    ranks exit 1, no TypeError traceback escapes, no deadlock (explicit
    120s timeout), no training started."""
    tmp = tempfile.mkdtemp()
    for name, n, seed in (("train.bin", 2048, 1), ("val.bin", 256, 2)):
        rng = np.random.default_rng(seed)
        rng.integers(0, 100, size=n, dtype=np.uint32).tofile(os.path.join(tmp, name))
    # malformed metadata: valid JSON, wrong type (a list, not an object)
    with open(os.path.join(tmp, "train.bin.meta.json"), "w") as f:
        json.dump([1, 2, 3], f)
    with open(os.path.join(tmp, "val.bin.meta.json"), "w") as f:
        json.dump({"tokens": 256, "source": "test"}, f)

    body = f"""
import os, sys
import torch
import torch.distributed as dist
sys.path.insert(0, {REPO!r})
import src.train as tm

rank = int(os.environ["RANK"])
dist.init_process_group("gloo")
from src.config import ModelConfig, TrainConfig
mc = ModelConfig(d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16,
                intermediate_size=128, vocab_size=128, max_context=64)
tc = TrainConfig(train_bin={tmp + '/train.bin'!r}, val_bin={tmp + '/val.bin'!r},
                seq_len=16, batch_size=4, grad_accum_steps=1,
                lr=1e-3, min_lr=1e-4, warmup_steps=2, total_steps=2,
                weight_decay=0.1, beta1=0.9, beta2=0.95, grad_clip=1.0,
                precision="fp32", grad_checkpointing=False,
                log_interval=1, val_interval=1000, ckpt_interval=1000,
                ckpt_dir={tmp + '/ck'!r}, log_dir={tmp + '/lg'!r},
                resume=None, early_stopping=False)
# SystemExit(1) from check_dataset propagates -> process exit code 1
tm.check_dataset(mc, tc, ddp=True, rank=rank, world=2,
                device=torch.device("cpu"))
print(f"CHECK rank{{rank}}: NO EXIT (unexpected)")
"""
    rc0, rc1, out0, out1 = run_2rank(body, 29607, timeout=120)
    # both ranks must exit with code 1 (synchronized abort), no deadlock
    assert rc0 == 1, f"rank0 should exit 1, got {rc0}; {out0[-1500:]}"
    assert rc1 == 1, f"rank1 should exit 1, got {rc1}; {out1[-1500:]}"
    assert "NO EXIT" not in out0, f"rank0 did not abort: {out0[-1500:]}"
    assert "NO EXIT" not in out1, f"rank1 did not abort: {out1[-1500:]}"
    # the malformed metadata is reported as a validation failure
    assert "dataset integrity check FAILED" in out0, f"rank0: {out0[-1500:]}"
    assert "not a JSON object" in out0, f"no clear metadata error: {out0[-1500:]}"
    # no TypeError escaped validation (would crash a rank before the
    # all_reduce and deadlock the other rank)
    assert "Traceback" not in out0, f"traceback escaped on rank0: {out0[-1500:]}"
    assert "Traceback" not in out1, f"traceback escaped on rank1: {out1[-1500:]}"
    # no training started on either rank
    assert "train tokens=" not in out0, "rank0 started training despite failure"
    assert "train tokens=" not in out1, "rank1 started training despite failure"


def _make_data(tmp):
    for name, n, seed in (("train.bin", 2048, 1), ("val.bin", 256, 2)):
        rng = np.random.default_rng(seed)
        rng.integers(0, 100, size=n, dtype=np.uint32).tofile(os.path.join(tmp, name))
        with open(os.path.join(tmp, name + ".meta.json"), "w") as f:
            json.dump({"tokens": n, "source": "test"}, f)


def _val_scenario(tmp, patch_rank0):
    patch = (
        "import src.model.model as mm\n"
        "if rank == 0:\n"
        "    def failing(self, *a, **k):\n"
        "        raise RuntimeError('simulated validation failure')\n"
        "    mm.MiniLLM.compute_val_loss = failing\n"
    ) if patch_rank0 else ""
    return f"""
import os, sys
import torch
import torch.distributed as dist
sys.path.insert(0, {REPO!r})
import src.train as tm
rank = int(os.environ["RANK"])
dist.init_process_group("gloo")
{patch}
torch.manual_seed(42)
from src.config import ModelConfig, TrainConfig
mc = ModelConfig(d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16,
                intermediate_size=128, vocab_size=128, max_context=64)
tc = TrainConfig(train_bin={tmp + '/train.bin'!r}, val_bin={tmp + '/val.bin'!r},
                seq_len=16, batch_size=4, grad_accum_steps=1,
                lr=1e-3, min_lr=1e-4, warmup_steps=2, total_steps=3,
                weight_decay=0.1, beta1=0.9, beta2=0.95, grad_clip=1.0,
                precision="fp32", grad_checkpointing=False,
                log_interval=1, val_interval=1, ckpt_interval=1000,
                ckpt_dir={tmp + '/ck'!r}, log_dir={tmp + '/lg'!r},
                resume=None, early_stopping=False)
tc._config_name = "valtest"
res = tm.run_training(mc, tc, torch.device("cpu"), ddp=True, rank=rank, world=2)
print(f"RESULT rank{{rank}}: {{res['stop_reason']}} step={{res['step']}}")
"""


def test_ddp_validation_error_no_deadlock():
    """Rank 0 raises in compute_val_loss (patched); rank 1 is normal. The
    error flag must be broadcast so BOTH ranks take the SAME collective path
    and abort cleanly — no rank is left waiting at the broadcast while rank 0
    moves on to a barrier (which would deadlock). Verifies: both ranks report
    stop_reason=validation_error, the original exception is logged on rank 0,
    no deadlock (explicit 120s timeout)."""
    tmp = tempfile.mkdtemp()
    _make_data(tmp)
    rc0, rc1, out0, out1 = run_2rank(_val_scenario(tmp, patch_rank0=True), 29608, timeout=120)
    # both ranks must complete (no deadlock) and report the validation error
    assert "RESULT rank0: validation_error" in out0, f"rank0: {out0[-1500:]}"
    assert "RESULT rank1: validation_error" in out1, f"rank1: {out1[-1500:]}"
    # the original exception is logged on the main rank (not hidden)
    assert "simulated validation failure" in out0, "original exception not logged on rank 0"
    # both ranks reached the final checkpoint (collective) and finished
    assert "FINAL checkpoint" in out0, f"rank0 did not reach final checkpoint: {out0[-1500:]}"


def test_ddp_normal_validation_still_works():
    """A normal (non-error) DDP validation must still work: the run completes
    (stop_reason=completed) and a val_loss is logged on the main rank."""
    tmp = tempfile.mkdtemp()
    _make_data(tmp)
    rc0, rc1, out0, out1 = run_2rank(_val_scenario(tmp, patch_rank0=False), 29609, timeout=120)
    assert "RESULT rank0: completed" in out0, f"rank0: {out0[-1500:]}"
    assert "RESULT rank1: completed" in out1, f"rank1: {out1[-1500:]}"
    # a validation loss was computed and logged on the main rank
    assert '"val_loss"' in out0, f"no val_loss logged: {out0[-1500:]}"


if __name__ == "__main__":
    test_ddp_gradient_sync()
    test_ddp_moe_buffers_not_overwritten()
    test_ddp_ckpt_failure_no_deadlock()
    test_ddp_ckpt_write_failure_no_deadlock()
    test_ddp_nan_sync()
    test_ddp_dataset_failure_no_deadlock()
    test_ddp_malformed_metadata_no_deadlock()
    test_ddp_validation_error_no_deadlock()
    test_ddp_normal_validation_still_works()
    print("ddp gloo: all tests passed")
