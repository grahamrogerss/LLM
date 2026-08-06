"""Autoregressive generation and diversity measurements."""

from __future__ import annotations

from collections import Counter

import torch
from torch import nn


@torch.no_grad()
def generate(
    model: nn.Module,
    token_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    context_length: int,
    temperature: float,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
    generators: list[torch.Generator] | None = None,
    eos_token_id: int | None = None,
) -> torch.Tensor:
    if temperature < 0:
        raise ValueError("temperature cannot be negative")
    if generator is not None and generators is not None:
        raise ValueError("Pass either generator or generators, not both")
    if generators is not None and len(generators) != token_ids.shape[0]:
        raise ValueError("Need exactly one generator for each batch row")
    model.eval()
    finished = torch.zeros(token_ids.shape[0], dtype=torch.bool, device=token_ids.device)
    for _ in range(max_new_tokens):
        logits = model(token_ids[:, -context_length:])[:, -1, :]
        if top_k is not None:
            threshold = torch.topk(logits, top_k).values[:, -1, None]
            logits = logits.masked_fill(logits < threshold, -torch.inf)
        if temperature == 0:
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            probabilities = torch.softmax(logits / temperature, dim=-1)
            if generators is None:
                next_token = torch.multinomial(
                    probabilities, num_samples=1, generator=generator
                )
            else:
                sampled_rows = [
                    torch.multinomial(
                        row.detach().cpu(), num_samples=1, generator=row_generator
                    )
                    for row, row_generator in zip(probabilities, generators)
                ]
                next_token = torch.stack(sampled_rows).to(token_ids.device)
        if eos_token_id is not None:
            next_token = torch.where(
                finished[:, None],
                torch.full_like(next_token, eos_token_id),
                next_token,
            )
            finished |= next_token.squeeze(1).eq(eos_token_id)
        token_ids = torch.cat((token_ids, next_token), dim=1)
        if finished.all():
            break
    return token_ids


def diversity_metrics(token_ids: list[int]) -> dict[str, float]:
    if not token_ids:
        return {
            "distinct_1": 0.0,
            "distinct_2": 0.0,
            "token_repetition_rate": 0.0,
            "repeated_bigram_rate": 0.0,
        }
    counts = Counter(token_ids)
    unique_ratio = len(counts) / len(token_ids)
    bigrams = list(zip(token_ids, token_ids[1:]))
    distinct_2 = len(set(bigrams)) / len(bigrams) if bigrams else 0.0
    return {
        "distinct_1": unique_ratio,
        "distinct_2": distinct_2,
        "token_repetition_rate": 1.0 - unique_ratio,
        "repeated_bigram_rate": 1.0 - distinct_2 if bigrams else 0.0,
    }
