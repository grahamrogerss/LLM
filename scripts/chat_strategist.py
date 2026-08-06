#!/usr/bin/env python3
"""Single-turn interactive interface for an instruction-tuned checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import tiktoken
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.checkpoints import load_model_checkpoint
from src.generation import generate
from src.instruction import extract_response, format_instruction
from src.training import select_device, set_seed


def answer(question: str, model, tokenizer, device, temperature: float, seed: int) -> str:
    entry = {"instruction": question, "input": "", "output": ""}
    prompt = format_instruction(entry, include_response_header=True)
    prompt_ids = tokenizer.encode(prompt)
    encoded = torch.tensor(prompt_ids, device=device).unsqueeze(0)
    set_seed(seed)
    output = generate(
        model,
        encoded,
        max_new_tokens=160,
        context_length=model.config.context_length,
        temperature=temperature,
        top_k=50,
        eos_token_id=50_256,
    )
    text = tokenizer.decode(output[0].tolist())
    return extract_response(text, prompt)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "results" / "instruction" / "checkpoints" / "gpt2_art_of_war_instruct.pth",
    )
    parser.add_argument("--question")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    device = select_device()
    tokenizer = tiktoken.get_encoding("gpt2")
    model = load_model_checkpoint(args.checkpoint, device)

    if args.question:
        print(answer(args.question, model, tokenizer, device, args.temperature, args.seed))
        return
    print("Single-turn strategist assistant. Type 'quit' to exit.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"quit", "exit"}:
            break
        if question:
            print("Strategist:", answer(question, model, tokenizer, device, args.temperature, args.seed))


if __name__ == "__main__":
    main()
