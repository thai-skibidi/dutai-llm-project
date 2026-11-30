"""SFT (Supervised Fine-Tuning) dataset: fixed-length blocks with metadata.

Each sample is a contiguous block of (seq_len + 1) tokens from a .bin file,
with metadata (prompt_length, valid_length) from a JSON file. The sample
boundaries are preserved (no stream concatenation).

The metadata file must have the same number of entries as the .bin file has
blocks. Each entry has:
  - prompt_length: the number of prompt tokens (before the response).
  - valid_length: the number of valid tokens (prompt + response + EOS).

The mask is:
  - labels[t] = -100 for t < prompt_length - 1 (prompt tokens).
  - labels[t] = -100 for t >= valid_length - 1 (padding tokens).
  - labels[t] = targets[t] for prompt_length - 1 <= t < valid_length - 1
    (response tokens, including the first response token and the EOS).
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset


class SFTDataset(Dataset):
    def __init__(self, path: str, meta_path: str, seq_len: int):
        self.data = np.memmap(path, dtype=np.uint32, mode="r")
        self.seq_len = seq_len
        self.block_len = seq_len + 1
        # For the SFT dataset, each sample is a COMPLETE block of exactly
        # block_len tokens (no stream concatenation). So the number of blocks
        # is len(self.data) // self.block_len (not (len(self.data) - 1) //
        # self.block_len, which is for a stream of tokens).
        self.n_blocks = len(self.data) // self.block_len

        # Load the metadata
        with open(meta_path, "r") as f:
            meta = json.load(f)
        self.prompt_lengths = [s["prompt_length"] for s in meta["samples"]]
        self.valid_lengths = [s["valid_length"] for s in meta["samples"]]

        # Verify the metadata alignment
        assert len(self.prompt_lengths) == self.n_blocks, (
            f"metadata has {len(self.prompt_lengths)} entries, "
            f"but the .bin file has {self.n_blocks} blocks"
        )
        assert len(self.valid_lengths) == self.n_blocks

    def __len__(self) -> int:
        return self.n_blocks

    def __getitem__(self, idx: int):
        start = idx * self.block_len
        # uint32 on disk -> int64 (nn.Embedding requires Long/Int indices)
        x = torch.from_numpy(self.data[start : start + self.block_len].copy()).to(torch.int64)
        input_ids = x[:-1].contiguous()
        targets = x[1:].contiguous()
        prompt_length = self.prompt_lengths[idx]
        valid_length = self.valid_lengths[idx]
        return input_ids, targets, prompt_length, valid_length

    def make_labels(self, targets: torch.Tensor, prompt_length: int, valid_length: int) -> torch.Tensor:
        """Create the labels tensor with the prompt and padding tokens masked by -100.

        The mask is:
          - labels[t] = -100 for t < prompt_length - 1 (prompt tokens).
          - labels[t] = -100 for t >= valid_length - 1 (padding tokens).
          - labels[t] = targets[t] for prompt_length - 1 <= t < valid_length - 1
            (response tokens, including the first response token and the EOS).

        The first response token (at position prompt_length in the input) is
        predicted by logits[prompt_length - 1], so targets[prompt_length - 1]
        is included in the loss.
        """
        labels = targets.clone()
        # Mask the prompt tokens (except the last one, which predicts the first
        # response token)
        if prompt_length - 1 > 0:
            labels[: prompt_length - 1] = -100
        # Mask the padding tokens
        if valid_length - 1 < len(labels):
            labels[valid_length - 1 :] = -100
        return labels


def make_sft_dataloader(dataset: SFTDataset, batch_size: int, shuffle: bool,
                       seed: int = 0, generator: torch.Generator | None = None):
    """Create a DataLoader for the SFTDataset."""
    gen = generator if generator is not None else torch.Generator().manual_seed(seed)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=2,
        pin_memory=True,
        generator=gen if shuffle else None,
        drop_last=True,
    )
