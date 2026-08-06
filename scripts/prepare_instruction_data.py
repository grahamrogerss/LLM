#!/usr/bin/env python3
"""Download the official Chapter 7 instruction dataset reproducibly."""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_URL = (
    "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/"
    "main/ch07/01_main-chapter-code/instruction-data.json"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "instruction-data.json",
    )
    args = parser.parse_args()
    request = urllib.request.Request(
        SOURCE_URL, headers={"User-Agent": "llm-domain-study/1.0"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        entries = json.loads(response.read().decode("utf-8"))
    if len(entries) != 1_100:
        raise ValueError(f"Expected 1,100 instruction entries; received {len(entries)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(entries, indent=4) + "\n", encoding="utf-8")
    print(f"Wrote {len(entries)} entries to {args.output}")


if __name__ == "__main__":
    main()
