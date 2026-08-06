#!/usr/bin/env python3
"""Evaluate every checkpoint on every held-out domain split."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import tiktoken

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.checkpoints import load_model_checkpoint
from src.data import make_dataloader, split_tokens
from src.training import loader_loss, select_device


CHECKPOINTS = {
    "base": PROJECT_ROOT / "checkpoints" / "gpt2_124m_base.pth",
    "alice": PROJECT_ROOT / "results" / "checkpoints" / "gpt2_alice.pth",
    "art_of_war": PROJECT_ROOT / "results" / "checkpoints" / "gpt2_art_of_war.pth",
    "sms": PROJECT_ROOT / "results" / "checkpoints" / "gpt2_sms.pth",
}
CORPORA = ("alice", "art_of_war", "sms")


def main() -> None:
    tokenizer = tiktoken.get_encoding("gpt2")
    validation_loaders = {}
    for corpus in CORPORA:
        text = (PROJECT_ROOT / "data" / "prepared" / f"{corpus}.txt").read_text(
            encoding="utf-8"
        )
        tokens = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
        _, validation_tokens = split_tokens(tokens, 0.1)
        validation_loaders[corpus] = make_dataloader(
            validation_tokens,
            batch_size=2,
            max_length=256,
            stride=256,
            shuffle=False,
            seed=123,
        )

    device = select_device()
    rows: list[dict[str, object]] = []
    for model_name, checkpoint in CHECKPOINTS.items():
        model = load_model_checkpoint(checkpoint, device)
        for corpus, loader in validation_loaders.items():
            loss = loader_loss(model, loader, device)
            rows.append({"model": model_name, "validation_corpus": corpus, "loss": loss})
            print(f"{model_name:10s} on {corpus:10s}: {loss:.3f}")

    output = PROJECT_ROOT / "results" / "cross_domain_validation.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("model", "validation_corpus", "loss"))
        writer.writeheader()
        writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
