#!/usr/bin/env python3
"""Instruction-tune shared baseline and Art-of-War-adapted checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from functools import partial
from pathlib import Path

import tiktoken
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.checkpoints import load_model_checkpoint, save_model_checkpoint
from src.instruction import InstructionDataset, collate_instruction_batch, split_instruction_data
from src.training import select_device, set_seed, train_steps


SOURCE_CHECKPOINTS = {
    "base": PROJECT_ROOT / "checkpoints" / "gpt2_124m_base.pth",
    "art_of_war": PROJECT_ROOT / "results" / "checkpoints" / "gpt2_art_of_war.pth",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=SOURCE_CHECKPOINTS, default=list(SOURCE_CHECKPOINTS))
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data" / "raw" / "instruction-data.json")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--evaluation-frequency", type=int, default=20)
    parser.add_argument("--evaluation-batches", type=int, default=5)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "instruction")
    args = parser.parse_args()

    entries = json.loads(args.data.read_text(encoding="utf-8"))
    training_entries, validation_entries, test_entries = split_instruction_data(entries)
    tokenizer = tiktoken.get_encoding("gpt2")
    training_dataset = InstructionDataset(training_entries, tokenizer)
    validation_dataset = InstructionDataset(validation_entries, tokenizer)
    collate = partial(collate_instruction_batch, max_length=1_024)
    device = select_device()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Device: {device}; train={len(training_entries)}, "
        f"validation={len(validation_entries)}, test={len(test_entries)}"
    )

    for model_name in args.models:
        set_seed(args.seed)
        training_loader = DataLoader(
            training_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=True,
            collate_fn=collate,
            generator=torch.Generator().manual_seed(args.seed),
            num_workers=0,
        )
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=False,
            collate_fn=collate,
            num_workers=0,
        )
        model = load_model_checkpoint(SOURCE_CHECKPOINTS[model_name], device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
        )
        planned_steps = args.epochs * len(training_loader)
        max_steps = args.max_steps or planned_steps
        print(f"{model_name}: instruction-tuning for {max_steps} steps")
        records = train_steps(
            model,
            training_loader,
            validation_loader,
            optimizer,
            device,
            max_steps=max_steps,
            evaluation_frequency=args.evaluation_frequency,
            evaluation_batches=args.evaluation_batches,
        )
        for record in records:
            print(
                f"{model_name} step {record.step}: train={record.train_loss:.3f}, "
                f"validation={record.validation_loss:.3f}"
            )
        metadata = {
            "training_type": "supervised_instruction_finetuning",
            "source_model": model_name,
            "source_checkpoint": str(SOURCE_CHECKPOINTS[model_name].relative_to(PROJECT_ROOT)),
            "dataset_source": "rasbt/LLMs-from-scratch ch07 instruction-data.json",
            "training_examples": len(training_entries),
            "validation_examples": len(validation_entries),
            "held_out_test_examples": len(test_entries),
            "batch_size": args.batch_size,
            "epochs_requested": args.epochs,
            "steps": max_steps,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
        }
        checkpoint = args.output_dir / "checkpoints" / f"gpt2_{model_name}_instruct.pth"
        save_model_checkpoint(model, checkpoint, metadata)
        with (args.output_dir / f"training_{model_name}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=asdict(records[0]).keys())
            writer.writeheader()
            writer.writerows(asdict(record) for record in records)
        (args.output_dir / f"training_{model_name}.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
