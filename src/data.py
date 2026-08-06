"""Dataset and corpus helpers for causal language-model experiments."""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Protocol, Sequence

import torch
from torch.utils.data import DataLoader, Dataset


class Tokenizer(Protocol):
    def encode(self, text: str, **kwargs: object) -> list[int]: ...

    def decode(self, tokens: list[int]) -> str: ...


class GPTDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        token_ids: Sequence[int],
        max_length: int,
        stride: int,
    ) -> None:
        if len(token_ids) <= max_length:
            raise ValueError(
                f"Need more than {max_length} tokens; received {len(token_ids)}"
            )
        self.inputs: list[torch.Tensor] = []
        self.targets: list[torch.Tensor] = []
        for start in range(0, len(token_ids) - max_length, stride):
            source = token_ids[start : start + max_length]
            target = token_ids[start + 1 : start + max_length + 1]
            self.inputs.append(torch.tensor(source, dtype=torch.long))
            self.targets.append(torch.tensor(target, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.inputs[index], self.targets[index]


def make_dataloader(
    token_ids: Sequence[int],
    *,
    batch_size: int,
    max_length: int,
    stride: int,
    shuffle: bool,
    seed: int,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    dataset = GPTDataset(token_ids, max_length=max_length, stride=stride)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=shuffle,
        generator=generator,
        num_workers=0,
    )


def split_tokens(
    token_ids: Sequence[int], validation_fraction: float
) -> tuple[list[int], list[int]]:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    split_index = int(len(token_ids) * (1 - validation_fraction))
    return list(token_ids[:split_index]), list(token_ids[split_index:])


def load_sms_text(path: Path, seed: int = 123) -> str:
    """Load SMS messages, shuffle deterministically, and join them as documents."""

    messages: list[str] = []
    with path.open(encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for row in reader:
            if len(row) >= 2:
                messages.append(row[1].strip())
    random.Random(seed).shuffle(messages)
    return "\n<|endoftext|>\n".join(messages)


def strip_gutenberg_boilerplate(text: str) -> str:
    lines = text.replace("\r\n", "\n").splitlines()
    start = next(
        (i + 1 for i, line in enumerate(lines) if "*** START OF" in line),
        0,
    )
    end = next(
        (i for i, line in enumerate(lines[start:], start) if "*** END OF" in line),
        len(lines),
    )
    return "\n".join(lines[start:end]).strip()
