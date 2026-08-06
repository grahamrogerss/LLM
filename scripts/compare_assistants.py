#!/usr/bin/env python3
"""Generate paired baseline/strategist answers for everyday questions."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import tiktoken

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.chat_strategist import answer
from src.checkpoints import load_model_checkpoint
from src.training import select_device


QUESTIONS = (
    "How should I prepare for a difficult job interview?",
    "What should I do when a coworker disagrees with my plan?",
    "How can I make progress on a goal that feels overwhelming?",
    "Should I respond immediately when someone criticizes me?",
    "How should I approach a negotiation when I have little leverage?",
    "What can I do before an important presentation?",
    "How should a team respond when a project begins to fail?",
    "What is a good way to handle an unexpected setback?",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "results" / "instruction" / "assistant_comparison.csv"
    )
    args = parser.parse_args()
    paths = {
        "base_instruct": PROJECT_ROOT / "results" / "instruction" / "checkpoints" / "gpt2_base_instruct.pth",
        "strategist": PROJECT_ROOT / "results" / "instruction" / "checkpoints" / "gpt2_art_of_war_instruct.pth",
    }
    tokenizer = tiktoken.get_encoding("gpt2")
    device = select_device()
    rows = []
    for model_name, path in paths.items():
        model = load_model_checkpoint(path, device)
        for question_index, question in enumerate(QUESTIONS):
            rows.append(
                {
                    "model": model_name,
                    "question": question,
                    "temperature": args.temperature,
                    "seed": args.seed + question_index,
                    "response": answer(
                        question, model, tokenizer, device, args.temperature, args.seed + question_index
                    ),
                }
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(args.output)


if __name__ == "__main__":
    main()
