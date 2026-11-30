"""Configuration dataclasses + YAML loading for model / data / training."""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Optional

import yaml


@dataclass
class ModelConfig:
    # Backbone (decoder-only Transformer)
    d_model: int = 768
    n_layers: int = 8
    n_heads: int = 12
    n_kv_heads: int = 4          # GQA: 12 query heads, 4 KV heads
    head_dim: int = 64
    intermediate_size: int = 2048  # Dense SwiGLU FFN width
    vocab_size: int = 32768
    max_context: int = 2048
    rope_theta: float = 10000.0
    # RoPE context extension (2-4x)
    rope_ext_factor: float = 1.0      # >1: extend context by this factor
    rope_interpolation: bool = False  # True: position interpolation (PI)
                                      # False: base-frequency scaling (theta * ext)
    tie_weights: bool = True          # tie embedding and LM head

    # Mixture of Experts (n_experts=0 -> dense)
    n_experts: int = 0
    expert_intermediate_size: int = 1024  # 2 experts * 1024 == 2048 == dense FFN width
    top_k: int = 2
    aux_loss_coef: float = 0.01      # Switch-style auxiliary load balancing loss

    @property
    def is_moe(self) -> bool:
        return self.n_experts > 0

    def count_params(self) -> tuple[int, int]:
        """Return (total_params, active_params_per_token)."""
        emb = self.vocab_size * self.d_model
        attn = (
            self.d_model * self.n_heads * self.head_dim          # Q
            + 2 * self.d_model * self.n_kv_heads * self.head_dim  # K, V
            + self.n_heads * self.head_dim * self.d_model        # O
        )
        if self.is_moe:
            ffn_total = self.n_experts * 3 * self.d_model * self.expert_intermediate_size
            ffn_active = self.top_k * 3 * self.d_model * self.expert_intermediate_size
        else:
            ffn_total = ffn_active = 3 * self.d_model * self.intermediate_size
        # RMSNorm: 2 per layer + 1 final; MoE router (active for all tokens)
        norms = (2 * self.n_layers + 1) * self.d_model
        router = self.n_layers * self.d_model * self.n_experts if self.is_moe else 0
        total = emb + norms + router + self.n_layers * (attn + ffn_total)
        active = emb + norms + router + self.n_layers * (attn + ffn_active)
        if not self.tie_weights:
            total += self.vocab_size * self.d_model
            active += self.vocab_size * self.d_model
        return total, active


@dataclass
class TrainConfig:
    # Data
    train_bin: str = "data/tokenized/train.bin"
    val_bin: str = "data/tokenized/val.bin"
    seq_len: int = 1024
    batch_size: int = 8          # per device
    grad_accum_steps: int = 1

    # Optimization
    lr: float = 1e-4
    min_lr: float = 1e-5
    warmup_steps: int = 500
    total_steps: int = 10000
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    # Precision: fp32 | bf16 | fp16
    precision: str = "bf16"
    # Memory
    grad_checkpointing: bool = True

    # Logging / checkpointing
    log_interval: int = 10
    val_interval: int = 500
    ckpt_interval: int = 1000
    ckpt_dir: str = "checkpoints"
    log_dir: str = "logs"
    resume: Optional[str] = None
    # Fine-tune support: step_offset is the GLOBAL step of the checkpoint being
    # resumed. The LR scheduler and the total_steps limit operate on
    # finetune_step = global_step - step_offset (a fresh warmup + cosine over
    # the fine-tune budget). Default 0 -> finetune_step == global_step
    # (original behavior, fully backward compatible).
    step_offset: int = 0
    ckpt_keep: int = 3          # retention: keep N latest step checkpoints (+ final + best)

    # SFT (Supervised Fine-Tuning) support:
    # When sft=true, the training pipeline uses the SFTDataset (which loads
    # prompt_length and valid_length from the metadata file) and applies loss
    # masking (prompt tokens and padding tokens are masked with -100, so only
    # the response tokens contribute to the loss). A FRESH optimizer is used
    # (the optimizer state is NOT restored from the checkpoint).
    sft: bool = False
    sft_meta: str = "data/sft/sft_train_meta.json"

    # Early stopping (per approved design: min_delta 0.01, patience 5, min 1B tokens).
    # es_min_tokens is the MINIMUM TRAINING BUDGET (PRETRAINING_STRATEGY.md:
    # "KHÔNG stop trước 1B tokens"). Early stopping only becomes ACTIVE once
    # tokens_seen reaches es_min_tokens; for a run whose total token budget is
    # below es_min_tokens, early stopping is effectively disabled (the run
    # completes all steps). validate_train_config() warns when this is the case.
    early_stopping: bool = True
    es_min_delta: float = 0.01
    es_patience: int = 5
    es_min_tokens: int = 1_000_000_000

    @property
    def global_batch_size(self) -> int:
        return self.batch_size * self.grad_accum_steps


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Linear warmup then cosine decay to min_lr."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / max(1, cfg.warmup_steps)
    progress = (step - cfg.warmup_steps) / max(1, cfg.total_steps - cfg.warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1.0 + math.cos(math.pi * progress))


def validate_train_config(tcfg: TrainConfig) -> None:
    """Validate a TrainConfig; warn (do not block) when early stopping can
    never trigger for the configured run.

    Per PRETRAINING_STRATEGY.md, es_min_tokens=1B is the intended minimum
    training budget. For a run whose maximum token count is below
    es_min_tokens, early stopping is effectively disabled (the run completes
    all steps). This is legitimate for a pilot run, but it is warned so the
    behavior is explicit rather than a silent no-op.
    """
    if not tcfg.early_stopping:
        return
    # Maximum tokens_seen for a single-GPU run (world=1). A DDP run with
    # world>1 multiplies this by world, so world_needed is the minimum world
    # size for which early stopping can trigger.
    max_tokens_single = tcfg.total_steps * tcfg.global_batch_size * tcfg.seq_len
    if tcfg.es_min_tokens > max_tokens_single:
        world_needed = (tcfg.es_min_tokens + max_tokens_single - 1) // max_tokens_single
        print(
            f"WARNING: early stopping cannot trigger in a single-GPU run — "
            f"es_min_tokens={tcfg.es_min_tokens:,} > max tokens "
            f"({tcfg.total_steps:,} steps x {tcfg.global_batch_size} global batch x "
            f"{tcfg.seq_len} seq_len = {max_tokens_single:,}). It can only trigger "
            f"with world >= {world_needed}. Per PRETRAINING_STRATEGY.md, 1B is the "
            f"intended minimum training budget; for a smaller pilot run, early "
            f"stopping is effectively disabled (the run completes all steps).",
            flush=True,
        )


def load_config(path: str) -> tuple[ModelConfig, TrainConfig]:
    """Load a YAML file with optional 'model' and 'train' sections."""
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    model = ModelConfig(**raw.get("model", {}))
    train = TrainConfig(**raw.get("train", {}))
    validate_train_config(train)
    return model, train


def save_config(model: ModelConfig, train: TrainConfig, path: str) -> None:
    with open(path, "w") as f:
        yaml.safe_dump({"model": asdict(model), "train": asdict(train)}, f)
