#!/usr/bin/env python3
"""Convert the existing local OpenAI GPT-2 checkpoint into a PyTorch baseline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.checkpoints import convert_local_openai_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=PROJECT_ROOT / "gpt2" / "124M")
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "checkpoints" / "gpt2_124m_base.pth"
    )
    args = parser.parse_args()
    config = convert_local_openai_checkpoint(args.source, args.output)
    print(f"Converted checkpoint: {args.output}")
    print(f"Configuration: {config}")


if __name__ == "__main__":
    main()
