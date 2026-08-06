"""Supervised instruction-finetuning data utilities.

The prompt format and padding strategy follow Chapter 7 of Sebastian Raschka's
``LLMs-from-scratch`` project. Padding targets use ``-100`` so PyTorch's
cross-entropy ignores them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, TypedDict

import torch
from torch.utils.data import Dataset


class InstructionEntry(TypedDict):
    instruction: str
    input: str
    output: str


class Encoder(Protocol):
    def encode(self, text: str, **kwargs: object) -> list[int]: ...


def format_instruction(entry: InstructionEntry, include_response_header: bool = False) -> str:
    text = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    if entry["input"]:
        text += f"\n\n### Input:\n{entry['input']}"
    if include_response_header:
        text += "\n\n### Response:\n"
    return text


def format_training_example(entry: InstructionEntry) -> str:
    return format_instruction(entry, include_response_header=True) + entry["output"]


class InstructionDataset(Dataset[list[int]]):
    def __init__(self, entries: Sequence[InstructionEntry], tokenizer: Encoder) -> None:
        self.entries = list(entries)
        self.encoded = [tokenizer.encode(format_training_example(entry)) for entry in entries]

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, index: int) -> list[int]:
        return self.encoded[index]


def collate_instruction_batch(
    batch: Sequence[list[int]],
    *,
    pad_token_id: int = 50_256,
    ignore_index: int = -100,
    max_length: int = 1_024,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_length = min(max(len(item) + 1 for item in batch), max_length + 1)
    input_rows: list[torch.Tensor] = []
    target_rows: list[torch.Tensor] = []
    for item in batch:
        terminated = (list(item) + [pad_token_id])[:batch_length]
        padded = terminated + [pad_token_id] * (batch_length - len(terminated))
        inputs = torch.tensor(padded[:-1], dtype=torch.long)[:max_length]
        targets = torch.tensor(padded[1:], dtype=torch.long)[:max_length]
        padding_positions = torch.nonzero(targets == pad_token_id).flatten()
        if padding_positions.numel() > 1:
            targets[padding_positions[1:]] = ignore_index
        input_rows.append(inputs)
        target_rows.append(targets)
    return torch.stack(input_rows), torch.stack(target_rows)


def split_instruction_data(
    entries: Sequence[InstructionEntry],
) -> tuple[list[InstructionEntry], list[InstructionEntry], list[InstructionEntry]]:
    training_end = int(len(entries) * 0.85)
    test_end = training_end + int(len(entries) * 0.10)
    return (
        list(entries[:training_end]),
        list(entries[test_end:]),
        list(entries[training_end:test_end]),
    )


def extract_response(generated_text: str, prompt: str) -> str:
    continuation = generated_text[len(prompt) :] if generated_text.startswith(prompt) else generated_text
    response = continuation.replace("### Response:", "", 1)
    return response.split("<|endoftext|>", 1)[0].strip()
