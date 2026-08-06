#!/usr/bin/env python3
"""Continue GPT-2 next-token training independently on each text domain."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

import tiktoken
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.checkpoints import load_model_checkpoint, save_model_checkpoint
from src.data import make_dataloader, split_tokens
from src.training import select_device, set_seed, train_steps


CORPORA = ("alice", "art_of_war", "sms")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpora", nargs="+", choices=CORPORA, default=list(CORPORA))
    parser.add_argument(
        "--base-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "gpt2_124m_base.pth",
    )
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--evaluation-frequency", type=int, default=10)
    parser.add_argument("--evaluation-batches", type=int, default=5)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    args = parser.parse_args()

    set_seed(args.seed)
    device = select_device()
    tokenizer = tiktoken.get_encoding("gpt2")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")

    for corpus in args.corpora:
        text_path = PROJECT_ROOT / "data" / "prepared" / f"{corpus}.txt"
        text = text_path.read_text(encoding="utf-8")
        tokens = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
        train_tokens, validation_tokens = split_tokens(tokens, args.validation_fraction)
        train_loader = make_dataloader(
            train_tokens,
            batch_size=args.batch_size,
            max_length=args.context_length,
            stride=args.context_length,
            shuffle=True,
            seed=args.seed,
        )
        validation_loader = make_dataloader(
            validation_tokens,
            batch_size=args.batch_size,
            max_length=args.context_length,
            stride=args.context_length,
            shuffle=False,
            seed=args.seed,
        )
        one_pass_steps = len(train_loader)
        max_steps = args.max_steps or one_pass_steps
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")

        set_seed(args.seed)
        model = load_model_checkpoint(args.base_checkpoint, device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
        )
        print(
            f"{corpus}: train_tokens={len(train_tokens)}, "
            f"validation_tokens={len(validation_tokens)}, steps={max_steps}"
        )
        records = train_steps(
            model,
            train_loader,
            validation_loader,
            optimizer,
            device,
            max_steps=max_steps,
            evaluation_frequency=args.evaluation_frequency,
            evaluation_batches=args.evaluation_batches,
        )
        for record in records:
            print(
                f"{corpus} step {record.step}: train={record.train_loss:.3f}, "
                f"validation={record.validation_loss:.3f}"
            )

        run_metadata = {
            "corpus": corpus,
            "base_checkpoint": str(args.base_checkpoint.relative_to(PROJECT_ROOT)),
            "seed": args.seed,
            "training_tokens_available": len(train_tokens),
            "validation_tokens": len(validation_tokens),
            "context_length": args.context_length,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "max_steps": max_steps,
            "tokens_processed": max_steps * args.batch_size * args.context_length,
            "effective_training_passes": (
                max_steps * args.batch_size * args.context_length / len(train_tokens)
            ),
        }
        checkpoint_path = args.output_dir / "checkpoints" / f"gpt2_{corpus}.pth"
        save_model_checkpoint(model, checkpoint_path, run_metadata)

        metrics_path = args.output_dir / f"training_{corpus}.csv"
        with metrics_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(asdict(records[0]).keys()))
            writer.writeheader()
            writer.writerows(asdict(record) for record in records)
        (args.output_dir / f"training_{corpus}.json").write_text(
            json.dumps(run_metadata, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
