"""Training loop for MiniLLM — single GPU or DDP (torchrun).

Features:
  - precision: fp32 | bf16 | fp16 (mixed precision with fp32 master weights)
  - gradient accumulation
  - linear warmup + cosine LR decay
  - gradient clipping
  - gradient checkpointing (optional)
  - checkpoint save/resume: atomic write + validation + retention, full state
    (model, optimizer, scaler, step, tokens, per-rank RNG states, sampler
    epoch + position, data-generator state, early-stopping state)
  - graceful shutdown on SIGTERM/SIGINT (saves a final checkpoint, exit 0)
  - NaN/Inf detection (saves checkpoint, stops with a clear message, exit 1)
  - early stopping (default per approved design: min_delta 0.01, patience 5,
    no stopping before 1B tokens)
  - validation loss (and PPL) at fixed intervals
  - JSONL + TensorBoard logging (loss, aux, lr, tok_s, step_time, vram,
    data_wait, MoE per-layer utilization/entropy/imbalance)
  - dataset integrity check at startup (token counts vs metadata, split isolation)

Launch (single GPU):
  python3 src/train.py --config config/dense.yaml
Launch (DDP, 2 GPUs):
  torchrun --nproc_per_node=2 src/train.py --config config/dense.yaml

Resume semantics (documented — NOT bit-exact):
  Restored: model, optimizer, scaler, step, tokens_processed, LR (derived from
  step), per-rank RNG states (python, numpy, torch CPU, torch CUDA/HIP),
  sampler epoch + data position (DDP), data-generator state (single GPU),
  early-stopping state.
  Not bit-exact: DDP allreduce ordering and exact data order within an epoch
  can differ across runs; resume is deterministic given the same data order.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import re
import signal
import sys
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

# Bootstrap: works both as `python3 src/train.py` and `python3 -m src.train`
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.config import TrainConfig, lr_at, load_config
from src.data.dataset import MMapTextDataset, make_dataloader
from src.model.model import MiniLLM

DTYPE_MAP = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}

# Graceful-stop flag (set by SIGTERM/SIGINT handler)
STOP_REQUESTED = False


def signal_handler(signum: int, frame) -> None:
    """SIGTERM/SIGINT handler: sets STOP_REQUESTED for a graceful stop.
    The training loop checks the flag at the top of each step, saves a
    final checkpoint, and exits cleanly."""
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print(f"signal {signum} received — will stop gracefully after current step",
          flush=True)


def check_dataset(model_cfg, tcfg, *, ddp: bool, rank: int, world: int,
                 device: torch.device) -> None:
    """Startup dataset validation (called by main() before run_training).

    ALL ranks run the same read-only validation (deterministic: same files
    -> same local result). In DDP the outcome is then synchronized with an
    all_reduce (MAX of the failure flag) so every rank receives the SAME
    success/failure result — a failure on ANY rank aborts ALL ranks. On
    failure every rank exits with code 1 BEFORE run_training() (no rank
    can proceed alone into a collective and hang). Only rank 0 prints the
    error message (avoids duplicate logs). A missing dataset/metadata
    aborts immediately — it never prints 'dataset not found yet' and
    continues training.
    """
    is_main = rank == 0
    dataset_ok = True
    dataset_err = None
    info_t = info_v = None
    try:
        from src.data.verify_splits import verify_dataset, verify_split_isolation
        info_t = verify_dataset(tcfg.train_bin, vocab=model_cfg.vocab_size)
        info_v = verify_dataset(tcfg.val_bin, vocab=model_cfg.vocab_size)
        # Skip the split isolation check when train_bin and val_bin are the
        # same file (the SFT case, where the validation data is the same as
        # the training data). The split isolation check is not applicable
        # when the two files are identical by design.
        if tcfg.train_bin != tcfg.val_bin:
            if not verify_split_isolation(tcfg.train_bin, tcfg.val_bin):
                dataset_ok = False
                dataset_err = ("train and val .bin files are IDENTICAL in their "
                              "sampled regions — split isolation FAILED")
    except (ValueError, FileNotFoundError, OSError) as e:
        dataset_ok = False
        dataset_err = f"{type(e).__name__}: {e}"
    if ddp:
        # synchronize the outcome: a failure on ANY rank fails ALL ranks
        flag = torch.tensor([0 if dataset_ok else 1], device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        if flag.item() == 1 and dataset_ok:
            dataset_ok = False
            dataset_err = "another rank failed dataset validation " \
                         "(see rank 0 log)"
    if not dataset_ok:
        if is_main:
            print(f"dataset integrity check FAILED: {dataset_err} — aborting "
                  f"(all ranks exit before training)", flush=True)
        if ddp:
            try:
                dist.barrier()
                dist.destroy_process_group()
            except Exception:
                pass
        sys.exit(1)
    if is_main:
        print(f"dataset check: train={info_t['tokens']} tokens, "
              f"val={info_v['tokens']} tokens (metadata OK)", flush=True)


def setup_ddp() -> tuple[bool, int, int, torch.device]:
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        return True, rank, world, torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(0)
    return False, 0, 1, torch.device("cuda:0")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_ram_gb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    return int(line.split()[1]) / 1e6
    except Exception:
        pass
    return -1.0


# ---------------------------------------------------------------------------
# RNG state (per rank)
# ---------------------------------------------------------------------------

def collect_rng_states(device: torch.device) -> dict:
    s = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if device.type == "cuda":
        s["torch_cuda"] = torch.cuda.get_rng_state(device)
    return s


def restore_rng_states(states: dict, device: torch.device) -> None:
    if "python" in states:
        random.setstate(states["python"])
    if "numpy" in states:
        np.random.set_state(states["numpy"])
    if "torch_cpu" in states:
        torch.set_rng_state(states["torch_cpu"])
    if "torch_cuda" in states:
        if device.type == "cuda":
            torch.cuda.set_rng_state(states["torch_cuda"], device)
        # else: saved on GPU, running on CPU — skip (documented)


def gather_rng_states(local: dict, ddp: bool, world: int) -> dict:
    """Return {rank: states}. In DDP, collect all ranks via all_gather_object."""
    if not ddp:
        return {0: local}
    all_states = [None] * world
    dist.all_gather_object(all_states, local)
    return {r: s for r, s in enumerate(all_states)}


# ---------------------------------------------------------------------------
# Checkpoint: atomic save + validation + retention
# ---------------------------------------------------------------------------

def atomic_save(payload: dict, path: str) -> None:
    """Write to path + '.tmp', VALIDATE the tmp file, then os.replace into
    the destination (atomic on POSIX). On ANY failure — a mid-write error
    in torch.save itself or a validation failure — the tmp file is removed
    and the previous checkpoint at `path` is left untouched."""
    tmp = path + ".tmp"
    try:
        torch.save(payload, tmp)
        validate_checkpoint(tmp)  # validate BEFORE replacing the destination
        os.replace(tmp, path)
    except Exception:
        try:
            os.remove(tmp)  # never leave a partial tmp behind
        except OSError:
            pass
        raise


def validate_checkpoint(path: str) -> None:
    """Reload a checkpoint into a FRESH model + optimizer (CPU).

    Raises on missing keys or shape mismatch.
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("model", "optimizer", "step", "tokens_processed",
                "model_cfg", "train_cfg", "rng"):
        if key not in ck:
            raise ValueError(f"checkpoint {path} missing key: {key}")
    m = MiniLLM(ck["model_cfg"])
    m.load_state_dict(ck["model"])  # raises on shape mismatch
    tcfg = ck["train_cfg"]
    opt = torch.optim.AdamW(
        m.parameters(), lr=tcfg.lr,
        betas=(tcfg.beta1, tcfg.beta2), weight_decay=tcfg.weight_decay,
    )
    opt.load_state_dict(ck["optimizer"])  # raises on mismatch


def apply_retention(ckpt_dir: str, prefix: str, keep: int) -> list[str]:
    """Keep the `keep` latest step checkpoints; never touch final/best.

    Returns the list of removed paths.
    """
    files = glob.glob(os.path.join(ckpt_dir, f"{prefix}_step*.pt"))
    steps = []
    for f in files:
        m = re.search(r"_step(\d+)\.pt$", f)
        if m:
            steps.append((int(m.group(1)), f))
    steps.sort()
    removed = []
    for _, f in (steps[:-keep] if keep > 0 else []):
        try:
            os.remove(f)
            removed.append(f)
        except OSError:
            pass
    return removed


def save_checkpoint(path: str, *, raw_model, opt, scaler, use_amp_fp16: bool,
                   step: int, finetune_step: int, tokens_processed: int, lr: float,
                   model_cfg, tcfg, rng_states: dict, sampler_state: dict | None,
                   data_gen_state, val_state: dict) -> None:
    """Atomic save: writes tmp, validates tmp, then replaces the destination.
    Raises on validation failure — the previous checkpoint is never clobbered
    by a broken one, and no .tmp file is left behind."""
    payload = {
        "model": raw_model.state_dict(),
        "optimizer": opt.state_dict(),
        "scaler": scaler.state_dict() if (use_amp_fp16 and scaler is not None) else None,
        "step": step,
        "finetune_step": finetune_step,
        "tokens_processed": tokens_processed,
        "lr": lr,
        "model_cfg": model_cfg,
        "train_cfg": tcfg,
        "rng": rng_states,
        "sampler": sampler_state,
        "data_gen_state": data_gen_state,
        "val_state": val_state,
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    atomic_save(payload, path)  # includes validation of the tmp file


# ---------------------------------------------------------------------------
# Training core (testable)
# ---------------------------------------------------------------------------

def run_training(model_cfg, tcfg, device, *, ddp: bool = False, rank: int = 0,
                 world: int = 1, stop_check=None) -> dict:
    """Run the training loop. Returns a result dict:
    {stop_reason, step, tokens_seen, best_val_loss, checkpoints_saved}"""
    is_main = rank == 0
    stop_check = stop_check or (lambda: STOP_REQUESTED)

    # ---- Resume (load first; data is created with restored state) ----
    ck = None
    if tcfg.resume:
        if not os.path.exists(tcfg.resume):
            raise FileNotFoundError(f"resume checkpoint not found: {tcfg.resume}")
        # Load to CPU: map_location=device would move the RNG-state tensors to
        # the GPU and break restore_rng_states (torch.set_rng_state requires a
        # CPU tensor). load_state_dict (model + optimizer) maps to the right
        # device itself; torch.cuda.set_rng_state accepts a CPU tensor.
        ck = torch.load(tcfg.resume, map_location="cpu", weights_only=False)
        if is_main:
            print(f"Resuming from {tcfg.resume} at step {ck['step']} "
                  f"(tokens {ck.get('tokens_processed', '?')})")

    # ---- Data ----
    if tcfg.sft:
        # SFT: use the SFTDataset (which loads prompt_length and valid_length
        # from the metadata file)
        from src.data.sft_dataset import SFTDataset, make_sft_dataloader
        train_ds = SFTDataset(tcfg.train_bin, tcfg.sft_meta, tcfg.seq_len)
        val_ds = SFTDataset(tcfg.val_bin, tcfg.sft_meta, tcfg.seq_len)
        train_sampler = None
        gen = None
        gen = torch.Generator().manual_seed(42)
        train_dl = make_sft_dataloader(train_ds, tcfg.batch_size, shuffle=True,
                                      seed=42, generator=gen)
        gen_state_at_epoch_start = gen.get_state() if gen is not None else None
        val_dl = make_sft_dataloader(val_ds, tcfg.batch_size, shuffle=False, seed=0)
    else:
        train_ds = MMapTextDataset(tcfg.train_bin, tcfg.seq_len)
        val_ds = MMapTextDataset(tcfg.val_bin, tcfg.seq_len)
        train_sampler = None
        gen = None
        if ddp:
            train_sampler = torch.utils.data.DistributedSampler(
                train_ds, num_replicas=world, rank=rank, shuffle=True, seed=42, drop_last=True
            )
            train_dl = torch.utils.data.DataLoader(
                train_ds, batch_size=tcfg.batch_size, sampler=train_sampler,
                num_workers=2, pin_memory=True, drop_last=True,
            )
        else:
            gen = torch.Generator().manual_seed(42)
            train_dl = make_dataloader(train_ds, tcfg.batch_size, shuffle=True,
                                      seed=42, generator=gen)
        # The shuffle permutation is generated at iter() time from the generator's
        # CURRENT state, so the state that determines an epoch's order is the state
        # BEFORE the epoch's iter() call. We track and checkpoint that state.
        gen_state_at_epoch_start = gen.get_state() if gen is not None else None
        val_dl = make_dataloader(val_ds, tcfg.batch_size, shuffle=False, seed=0)
    if is_main:
        print(f"train tokens={len(train_ds.data)} blocks={len(train_ds)}")
        print(f"val tokens={len(val_ds.data)} blocks={len(val_ds)}")
        print(f"global batch={tcfg.global_batch_size * world} seq_len={tcfg.seq_len} "
              f"precision={tcfg.precision}")

    # ---- Model ----
    model = MiniLLM(model_cfg)
    total_p, active_p = model_cfg.count_params()
    if is_main:
        print(f"params: total={total_p/1e6:.1f}M active={active_p/1e6:.1f}M")
    model.to(device)
    model.grad_checkpointing = tcfg.grad_checkpointing
    if ddp:
        # broadcast_buffers=False: DDP broadcasts ALL registered buffers
        # (persistent or not) when broadcast_buffers=True — 'persistent'
        # only controls state_dict inclusion, NOT broadcasting. Disabling
        # the broadcast is what protects the MoE running-stat buffers
        # (rank 1's own accumulation would otherwise be overwritten by
        # rank 0 before the all_reduce in logging) and the RoPE inv_freq
        # buffer (persistent=False, still a registered buffer).
        if device.type == "cuda":
            local_idx = int(str(device).split(":")[-1])
            model = torch.nn.parallel.DistributedDataParallel(
                model, device_ids=[local_idx], broadcast_buffers=False,
                find_unused_parameters=True)
        else:
            model = torch.nn.parallel.DistributedDataParallel(
                model, broadcast_buffers=False, find_unused_parameters=True)
    raw_model = model.module if ddp else model

    # ---- Optimizer ----
    opt = torch.optim.AdamW(
        raw_model.parameters(),
        lr=tcfg.lr,
        betas=(tcfg.beta1, tcfg.beta2),
        weight_decay=tcfg.weight_decay,
    )

    # ---- Apply resume state ----
    start_step = 0
    tokens_seen = 0
    sampler_epoch = 0
    epoch_start_step = 0
    batches_in_epoch = 0
    best_val = None
    es_patience = 0
    if ck is not None:
        raw_model.load_state_dict(ck["model"])
        # SFT: use a FRESH optimizer (do NOT restore the optimizer state from
        # the checkpoint)
        if not tcfg.sft:
            opt.load_state_dict(ck["optimizer"])
        start_step = ck["step"]
        tokens_seen = ck.get("tokens_processed", 0)
        # SFT: start a NEW fine-tuning phase from the pretrained model weights.
        # Reset SFT-specific step counting and sampler state. Preserve
        # global_step (start_step) for checkpoint naming and logging, but set
        # step_offset to the global step of the checkpoint being resumed so
        # that finetune_step = step - step_offset starts at 0.
        if tcfg.sft:
            tcfg.step_offset = start_step
            tokens_seen = 0
            sampler_epoch = 0
            epoch_start_step = 0
            batches_in_epoch = 0
            best_val = None
            es_patience = 0
            # Do NOT restore the sampler or data generator state (the SFT
            # dataset is different from the pretraining dataset).
        else:
            # per-rank RNG
            rng = ck.get("rng", {})
            if rank in rng:
                restore_rng_states(rng[rank], device)
            # sampler position (DDP + single-GPU): the number of batches already
            # consumed in the current epoch is stored DIRECTLY in the checkpoint
            # (not derived from step x grad_accum, which breaks when a step
            # straddles an epoch boundary)
            if ck.get("sampler") is not None:
                sampler_epoch = ck["sampler"]["epoch"]
                epoch_start_step = ck["sampler"]["epoch_start_step"]
                batches_in_epoch = ck["sampler"].get("batches_in_epoch", 0)
                if train_sampler is not None:
                    train_sampler.set_epoch(sampler_epoch)
            # data generator state (single GPU): the state BEFORE the current
            # epoch's iter() call — restoring it makes the next iter() regenerate
            # the SAME permutation as the interrupted run.
            if ck.get("data_gen_state") is not None and gen is not None:
                gen.set_state(ck["data_gen_state"])
                gen_state_at_epoch_start = ck["data_gen_state"]
            # early-stopping state
            vs = ck.get("val_state") or {}
            best_val = vs.get("best_val_loss")
            es_patience = vs.get("es_patience", 0)
        if is_main:
            print(f"restored: global_step={start_step} "
                  f"finetune_step={start_step - tcfg.step_offset} "
                  f"tokens={tokens_seen} "
                  f"sampler_epoch={sampler_epoch} best_val={best_val}")

    # ---- Loggers ----
    tb_writer = None
    jf = None
    cfg_name = getattr(tcfg, "_config_name", "run")
    if is_main:
        os.makedirs(tcfg.log_dir, exist_ok=True)
        os.makedirs(tcfg.ckpt_dir, exist_ok=True)
        try:
            from torch.utils.tensorboard import SummaryWriter
            tb_writer = SummaryWriter(os.path.join(
                tcfg.log_dir, os.path.basename(cfg_name).replace(".yaml", "")))
        except Exception as e:
            print(f"TensorBoard unavailable: {e}")
        jf = open(os.path.join(tcfg.log_dir,
                               os.path.basename(cfg_name).replace(".yaml", "") + ".jsonl"), "a")

    # ---- Training loop ----
    model.train()
    dtype = DTYPE_MAP[tcfg.precision]
    use_amp = tcfg.precision in ("bf16", "fp16")
    scaler = torch.amp.GradScaler("cuda", enabled=(tcfg.precision == "fp16"))
    if ck is not None and ck.get("scaler") is not None and tcfg.precision == "fp16":
        scaler.load_state_dict(ck["scaler"])

    step = start_step
    t0 = time.time()
    step_time = 0.0
    running_loss = 0.0
    running_aux = 0.0
    data_wait = 0.0
    checkpoints_saved = 0
    stop_reason = "completed"
    prefix = os.path.basename(cfg_name).replace(".yaml", "")

    # fast-forward data to the saved position (both DDP and single-GPU):
    # the permutation is deterministic (DDP: seed+epoch; single-GPU: restored
    # generator state). The number of batches to skip is the DIRECT count of
    # batches consumed in the current epoch at checkpoint time (handles steps
    # that straddle an epoch boundary).
    iter_dl = iter(train_dl)
    if ck is not None and ck.get("sampler") is not None:
        for _ in range(batches_in_epoch):
            next(iter_dl)

    # ---- checkpoint helper (ALL ranks participate in the collectives;
    # only rank 0 writes + validates the file — no deadlock in DDP).
    # If rank 0's write/validation fails, the failure is broadcast so no
    # rank is left waiting at the second barrier; the previous checkpoint
    # stays intact (atomic save). Returns True on success. ----
    def _save_ckpt(path: str, label: str) -> bool:
        nonlocal checkpoints_saved
        if ddp:
            dist.barrier()
        # collective: every rank contributes its RNG state
        rng_states = gather_rng_states(collect_rng_states(device), ddp, world)
        ok = True
        if is_main:
            try:
                save_checkpoint(
                    path,
                    raw_model=raw_model, opt=opt, scaler=scaler,
                    use_amp_fp16=(tcfg.precision == "fp16"),
                    step=step, finetune_step=step - tcfg.step_offset,
                    tokens_processed=tokens_seen,
                    lr=opt.param_groups[0]["lr"],
                    model_cfg=model_cfg, tcfg=tcfg,
                    rng_states=rng_states,
                    sampler_state={"epoch": sampler_epoch, "epoch_start_step": epoch_start_step,
                                  "batches_per_epoch": len(train_dl),
                                  "batches_in_epoch": batches_in_epoch},
                    data_gen_state=gen_state_at_epoch_start,
                    val_state={"best_val_loss": best_val, "es_patience": es_patience},
                )
                print(f"{label} saved: {path}", flush=True)
                if re.search(r"_step\d+\.pt$", path):
                    for r in apply_retention(tcfg.ckpt_dir, prefix, tcfg.ckpt_keep):
                        print(f"checkpoint removed (retention): {r}", flush=True)
                checkpoints_saved += 1
            except Exception as e:
                ok = False
                print(f"ERROR: {label} save failed: {type(e).__name__}: {e} "
                      f"(previous checkpoint intact)", flush=True)
        if ddp:
            flag = torch.tensor([0 if ok else 1], device=device)
            dist.broadcast(flag, src=0)
            if flag.item() == 1:
                ok = False
                print(f"ERROR: {label} save failed on rank 0 — checkpoint skipped "
                      f"(previous checkpoint intact)", flush=True)
        if ddp:
            dist.barrier()
        return ok

    while (step - tcfg.step_offset) < tcfg.total_steps:
        # finetune_step: relative step within the (fine-)training budget.
        # Drives the LR scheduler and the total_steps limit. global_step (step)
        # is the absolute step (tracking, checkpoint naming, tokens_seen).
        finetune_step = step - tcfg.step_offset
        # graceful stop
        if stop_check():
            stop_reason = "signal"
            if is_main:
                print(f"graceful stop requested at global_step {step} "
                      f"(finetune_step {finetune_step}) — saving final checkpoint",
                      flush=True)
            break

        t_step = time.time()

        # LR schedule BEFORE the optimizer step: warmup applies from finetune
        # step 0 (a fresh warmup + cosine over the fine-tune budget when
        # step_offset > 0; identical to the original when step_offset == 0).
        for g in opt.param_groups:
            g["lr"] = lr_at(finetune_step, tcfg)

        # fetch a FRESH batch for every micro-step (gradient accumulation over
        # distinct batches; an epoch boundary may occur mid-step)
        def _fetch_batch():
            nonlocal sampler_epoch, epoch_start_step, iter_dl
            nonlocal batches_in_epoch, gen_state_at_epoch_start
            try:
                batch = next(iter_dl)
            except StopIteration:
                sampler_epoch += 1
                if train_sampler is not None:
                    train_sampler.set_epoch(sampler_epoch)
                epoch_start_step = step  # the in-progress step
                batches_in_epoch = 0  # new epoch: reset the direct counter
                if gen is not None:
                    # capture the state BEFORE the new epoch's iter() call
                    gen_state_at_epoch_start = gen.get_state()
                iter_dl = iter(train_dl)
                batch = next(iter_dl)
            batches_in_epoch += 1  # count every batch actually consumed
            return batch

        opt.zero_grad(set_to_none=True)
        loss = None
        loss_sum = 0.0
        aux_sum = 0.0
        non_finite = False

        def _backward_or_flag():
            """Check the loss BEFORE backward. On a non-finite loss:
            - DDP: still run backward — backward is a COLLECTIVE op, so all
              ranks must execute the same number of backwards to keep the
              collective sequence aligned. The non-finite gradient is
              discarded (opt.step is skipped by the post-loop check).
            - non-DDP: skip the wasted backward.
            """
            nonlocal non_finite
            if not (torch.isfinite(ce) and torch.isfinite(aux)):
                non_finite = True
                if ddp:
                    if use_amp:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                return
            if use_amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()

        for micro in range(tcfg.grad_accum_steps):
            tf = time.time()
            batch = _fetch_batch()
            data_wait += time.time() - tf
            if tcfg.sft:
                input_ids, targets, prompt_length, valid_length = batch
                input_ids = input_ids.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                # Create the labels tensor (prompt and padding tokens masked by -100)
                labels = train_ds.make_labels(targets, prompt_length, valid_length).to(device, non_blocking=True)
            else:
                input_ids, targets = batch
                input_ids = input_ids.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                labels = None
            # Causal next-token alignment: dataset targets are already shifted
            # by 1 (targets[t] = token t+1) -> logits[t] predicts targets[t].
            # Use the FULL logits (no [:, :-1]).
            if use_amp:
                with torch.autocast("cuda", dtype=dtype):
                    # DDP: forward MUST go through the DDP wrapper so the
                    # backward hooks synchronize gradients across ranks.
                    # raw_model is kept for state_dict/checkpoint/attributes.
                    logits, aux = model(input_ids, track_stats=(finetune_step % 100 == 0))
                    assert logits.shape[:2] == targets.shape, (
                        f"shape mismatch: logits {tuple(logits.shape)} vs targets {tuple(targets.shape)}"
                    )
                    if tcfg.sft:
                        # Compute the CE in FP32 from logits.float() for numerical
                        # stability (BF16 CE can produce NaN for high-loss SFT
                        # prompts; the forward pass remains in BF16).
                        ce = F.cross_entropy(logits.float().reshape(-1, model_cfg.vocab_size), labels.reshape(-1), ignore_index=-100)
                    else:
                        ce = F.cross_entropy(logits.float().reshape(-1, model_cfg.vocab_size), targets.reshape(-1))
                # MoE auxiliary load-balancing loss is part of the training loss
                loss = (ce + aux) / tcfg.grad_accum_steps
                _backward_or_flag()
            else:
                # DDP: forward through the wrapper (see above)
                logits, aux = model(input_ids, track_stats=(finetune_step % 100 == 0))
                assert logits.shape[:2] == targets.shape, (
                    f"shape mismatch: logits {tuple(logits.shape)} vs targets {tuple(targets.shape)}"
                )
                if tcfg.sft:
                    # Compute the CE in FP32 from logits.float() for numerical
                    # stability (the forward pass is already in FP32 in this branch).
                    ce = F.cross_entropy(logits.float().reshape(-1, model_cfg.vocab_size), labels.reshape(-1), ignore_index=-100)
                else:
                    ce = F.cross_entropy(logits.float().reshape(-1, model_cfg.vocab_size), targets.reshape(-1))
                loss = (ce + aux) / tcfg.grad_accum_steps
                _backward_or_flag()
            aux_sum += aux.item() / tcfg.grad_accum_steps
            loss_sum += loss.item()

        if use_amp:
            scaler.unscale_(opt)
        grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), tcfg.grad_clip)

        # NaN/Inf detection BEFORE the optimizer step: if the loss or the
        # gradient is non-finite, the parameters are NOT updated, and the
        # checkpoint saved below contains the last VALID model state.
        bad = non_finite or (not torch.isfinite(loss)) or (not torch.isfinite(grad_norm))
        if ddp:
            # synchronize the stop decision: a NaN on ANY rank stops ALL ranks
            # (rank data differs, so a local check alone would desync the run)
            t = torch.tensor([1 if bad else 0], device=device)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            bad = t.item() == 1
        if bad:
            stop_reason = "nan_inf"
            msg = (f"NaN/Inf detected at step {step + 1}: "
                   f"loss={loss.item() if torch.isfinite(loss) else 'nan'}, "
                   f"grad_norm={grad_norm.item() if torch.isfinite(grad_norm) else 'inf'} — "
                   f"skipping optimizer step; saving checkpoint with last valid state")
            print(msg, flush=True)
            if is_main and jf:
                jf.write(json.dumps({"step": step, "error": msg}) + "\n")
                jf.flush()
            _save_ckpt(os.path.join(tcfg.ckpt_dir, f"{prefix}_step{step}.pt"),
                      "checkpoint (last valid state)")
            break

        if use_amp:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()

        step += 1
        tokens_seen += tcfg.global_batch_size * world * tcfg.seq_len
        running_loss += loss_sum  # mean of (ce+aux)/accum over micro-steps
        running_aux += aux_sum  # mean of aux/accum over micro-steps
        step_time += time.time() - t_step

        # MoE per-layer metrics — ALL ranks participate (DDP all_reduce),
        # only the main rank prints
        moe_info = None
        if model_cfg.is_moe and (step - tcfg.step_offset) % tcfg.log_interval == 0:
            moe_info = []
            for i, block in enumerate(raw_model.blocks):
                ffn = block.ffn
                if hasattr(ffn, "utilization"):
                    if ddp:
                        # non-destructive: sum copies, keep local buffers intact
                        counts = ffn.expert_token_counts.detach().clone()
                        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
                        es = ffn.entropy_sum.detach().clone()
                        dist.all_reduce(es, op=dist.ReduceOp.SUM)
                        ec = ffn.entropy_count.detach().clone()
                        dist.all_reduce(ec, op=dist.ReduceOp.SUM)
                        u = counts / counts.sum().clamp(min=1.0)
                        ent = es / ec.clamp(min=1.0)
                    else:
                        u = ffn.utilization()
                        ent = ffn.routing_entropy()
                    u_list = u.cpu().numpy().tolist()
                    moe_info.append({
                        "layer": i,
                        "util": u_list,
                        "entropy": ent.item(),
                        "imbalance": (u.max() - u.min()).item(),
                        "min_util": min(u_list),
                    })
            if is_main:
                for m in moe_info:
                    if m["min_util"] < 0.01:
                        print(f"WARNING: routing collapse signal at layer {m['layer']} "
                              f"(min expert utilization {m['min_util']:.4f})", flush=True)

        # Logging
        if is_main and (step - tcfg.step_offset) % tcfg.log_interval == 0:
            dt = time.time() - t0
            tok_s = tokens_seen / dt
            vram = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
            entry = {
                "step": step,
                "finetune_step": step - tcfg.step_offset,
                "loss": running_loss / tcfg.log_interval,
                "aux": running_aux / tcfg.log_interval,
                "lr": opt.param_groups[0]["lr"],
                "tok_s": tok_s,
                "step_time_s": step_time / tcfg.log_interval,
                "tokens_seen": tokens_seen,
                "vram_gb": vram,
                "ram_gb": get_ram_gb(),
                "data_wait_s": data_wait / tcfg.log_interval,
            }
            if moe_info is not None:
                entry["moe"] = moe_info
            print(json.dumps(entry), flush=True)
            jf.write(json.dumps(entry) + "\n")
            jf.flush()
            if tb_writer:
                tb_writer.add_scalar("train/loss", entry["loss"], step)
                tb_writer.add_scalar("train/tok_s", tok_s, step)
                tb_writer.add_scalar("train/lr", entry["lr"], step)
                tb_writer.add_scalar("train/step_time_s", entry["step_time_s"], step)
                tb_writer.add_scalar("train/vram_gb", vram, step)
            running_loss = 0.0
            running_aux = 0.0
            data_wait = 0.0
            step_time = 0.0

        # Validation (main rank computes) + early stopping; the decision is
        # broadcast so ALL ranks stop / save the best checkpoint together.
        # The main rank's validation is wrapped in try/except: on failure the
        # error flag is broadcast so every rank takes the SAME collective path
        # and aborts cleanly — no rank is left waiting at the broadcast while
        # rank 0 moves on to a barrier (which would deadlock).
        es_stop = False
        new_best = False
        val_error = False
        if is_main and (step - tcfg.step_offset) % tcfg.val_interval == 0:
            try:
                val_loss = raw_model.compute_val_loss(val_dl, device, precision=tcfg.precision,
                                                     sft=tcfg.sft)
                ppl = math.exp(min(val_loss, 20))
                val_entry = {"step": step, "finetune_step": step - tcfg.step_offset,
                            "val_loss": val_loss, "val_ppl": ppl}
                print(json.dumps(val_entry), flush=True)
                jf.write(json.dumps(val_entry) + "\n")
                jf.flush()
                if tb_writer:
                    tb_writer.add_scalar("val/loss", val_loss, step)
                    tb_writer.add_scalar("val/ppl", ppl, step)
                if tcfg.early_stopping:
                    improved = (best_val is None) or (val_loss < best_val - tcfg.es_min_delta)
                    if improved:
                        best_val = val_loss
                        es_patience = 0
                        new_best = True
                    elif tokens_seen >= tcfg.es_min_tokens:
                        es_patience += 1
                        if es_patience >= tcfg.es_patience:
                            es_stop = True
                            stop_reason = "early_stopping"
                            print(f"early stopping at step {step}: no improvement >= "
                                  f"{tcfg.es_min_delta} for {es_patience} validations "
                                  f"(best {best_val:.4f})", flush=True)
            except Exception as e:
                # Do not hide the original exception: log type + message +
                # traceback on the main rank, then propagate the error flag to
                # all ranks so they abort together.
                val_error = True
                print(f"ERROR: validation failed at step {step}: "
                      f"{type(e).__name__}: {e} — aborting (all ranks stop)", flush=True)
                traceback.print_exc()
        if ddp:
            # 3 flags: es_stop, new_best, val_error — ALL ranks pass through this
            # broadcast whether validation succeeded or failed (no deadlock)
            flags = torch.tensor([1 if es_stop else 0, 1 if new_best else 0,
                                 1 if val_error else 0], device=device)
            dist.broadcast(flags, src=0)
            if flags[0].item():
                es_stop = True
                stop_reason = "early_stopping"
            if flags[1].item():
                new_best = True
            if flags[2].item():
                val_error = True
        if val_error:
            stop_reason = "validation_error"
            if is_main:
                print(f"validation error at step {step} — aborting (all ranks stop)", flush=True)
            break
        if new_best:
            _save_ckpt(os.path.join(tcfg.ckpt_dir, f"{prefix}_best.pt"), "best checkpoint")
        if es_stop:
            break

        # Checkpoint (periodic) — ALL ranks participate
        if (step - tcfg.step_offset) % tcfg.ckpt_interval == 0:
            _save_ckpt(os.path.join(tcfg.ckpt_dir, f"{prefix}_step{step}.pt"), "checkpoint")

    # ---- Final checkpoint — ALL ranks participate ----
    if not _save_ckpt(os.path.join(tcfg.ckpt_dir, f"{prefix}_final.pt"), "FINAL checkpoint"):
        stop_reason = "checkpoint_error"
    if is_main:
        if jf:
            jf.close()
    if ddp:
        dist.barrier()
        dist.destroy_process_group()

    return {
        "stop_reason": stop_reason,
        "step": step,
        "tokens_seen": tokens_seen,
        "best_val_loss": best_val,
        "checkpoints_saved": checkpoints_saved,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=None, help="override total_steps (for pilot runs)")
    ap.add_argument("--no-ckpt", action="store_true", help="disable gradient checkpointing")
    ap.add_argument("--device", default=None,
                    help="force device (e.g. cpu); skips DDP/GPU setup (for CPU testing)")
    args = ap.parse_args()

    model_cfg, tcfg = load_config(args.config)
    tcfg._config_name = os.path.basename(args.config)  # for log/ckpt naming
    if args.steps is not None:
        tcfg.total_steps = args.steps
    if args.no_ckpt:
        tcfg.grad_checkpointing = False

    if args.device:
        ddp, rank, world = False, 0, 1
        device = torch.device(args.device)
    else:
        ddp, rank, world, device = setup_ddp()
    is_main = rank == 0
    set_seed(42)  # same seed on all ranks (DDP init_sync broadcasts rank-0
                 # params at wrap — verified by runtime test; uniform seed
                 # keeps RNG states consistent across ranks)

    # Dataset integrity check — ALL ranks (in DDP the outcome is
    # synchronized so every rank gets the same result and a failure on any
    # rank aborts all ranks before run_training; only rank 0 prints)
    check_dataset(model_cfg, tcfg, ddp=ddp, rank=rank, world=world, device=device)

    # Graceful shutdown handlers (module-level signal_handler, testable)
    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)

    try:
        result = run_training(model_cfg, tcfg, device, ddp=ddp, rank=rank, world=world)
    except Exception as e:
        if is_main:
            print(f"TRAINING ERROR: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
        if ddp:
            try:
                dist.barrier()
                dist.destroy_process_group()
            except Exception:
                pass
        sys.exit(1)

    if is_main:
        print(f"training finished: reason={result['stop_reason']} step={result['step']} "
              f"tokens={result['tokens_seen']} best_val={result['best_val_loss']}", flush=True)
    sys.exit(0 if result["stop_reason"] in ("completed", "signal", "early_stopping") else 1)


if __name__ == "__main__":
    main()
