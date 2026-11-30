"""Memory-mapped token dataset: fixed-length blocks from a .bin of uint32 ids.

The .bin file is produced by src/data/tokenize_corpus.py. Each sample is a
contiguous block of (seq_len + 1) tokens; input = first seq_len, target = last
seq_len (shifted by one). No data is ever loaded fully into RAM.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class MMapTextDataset(Dataset):
    def __init__(self, path: str, seq_len: int, block_len: int | None = None):
        self.data = np.memmap(path, dtype=np.uint32, mode="r")
        self.seq_len = seq_len
        self.block_len = block_len or (seq_len + 1)
        self.n_blocks = max(0, (len(self.data) - 1) // self.block_len)

    def __len__(self) -> int:
        return self.n_blocks

    def __getitem__(self, idx: int):
        start = idx * self.block_len
        # uint32 on disk -> int64 (nn.Embedding requires Long/Int indices)
        x = torch.from_numpy(self.data[start : start + self.seq_len + 1].copy()).to(torch.int64)
        return x[:-1].contiguous(), x[1:].contiguous()


def make_dataloader(dataset: MMapTextDataset, batch_size: int, shuffle: bool,
                   seed: int = 0, generator: torch.Generator | None = None):
    """Create a DataLoader. `generator` may be passed in (e.g. a resumed
    generator whose state was restored from a checkpoint); otherwise a fresh
    generator seeded with `seed` is created."""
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
