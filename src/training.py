"""Training and evaluation functions shared by experiment scripts."""

from __future__ import annotations

import random
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class TrainingRecord:
    step: int
    tokens_seen: int
    train_loss: float
    validation_loss: float


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def batch_loss(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    inputs = inputs.to(device)
    targets = targets.to(device)
    logits = model(inputs)
    return nn.functional.cross_entropy(
        logits.flatten(0, 1), targets.flatten()
    )


@torch.no_grad()
def loader_loss(
    model: nn.Module,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    max_batches: int | None = None,
) -> float:
    model.eval()
    total = 0.0
    batches = 0
    for inputs, targets in loader:
        total += batch_loss(model, inputs, targets, device).item()
        batches += 1
        if max_batches is not None and batches >= max_batches:
            break
    if batches == 0:
        raise ValueError("Cannot calculate loss for an empty data loader")
    return total / batches


def train_steps(
    model: nn.Module,
    train_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    validation_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    max_steps: int,
    evaluation_frequency: int,
    evaluation_batches: int,
) -> list[TrainingRecord]:
    records: list[TrainingRecord] = [
        TrainingRecord(
            step=0,
            tokens_seen=0,
            train_loss=loader_loss(model, train_loader, device, evaluation_batches),
            validation_loss=loader_loss(
                model, validation_loader, device, evaluation_batches
            ),
        )
    ]
    tokens_seen = 0
    step = 0
    while step < max_steps:
        for inputs, targets in train_loader:
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(model, inputs, targets, device)
            loss.backward()
            optimizer.step()
            step += 1
            tokens_seen += inputs.numel()

            if step % evaluation_frequency == 0 or step == max_steps:
                records.append(
                    TrainingRecord(
                        step=step,
                        tokens_seen=tokens_seen,
                        train_loss=loader_loss(
                            model, train_loader, device, evaluation_batches
                        ),
                        validation_loss=loader_loss(
                            model, validation_loader, device, evaluation_batches
                        ),
                    )
                )
            if step >= max_steps:
                break
    return records
