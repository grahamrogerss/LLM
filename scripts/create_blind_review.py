#!/usr/bin/env python3
"""Create a balanced, label-hidden subset for human coherence scoring."""

from __future__ import annotations

import csv
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SWEEP_DIR = ROOT / "results" / "temperature_sweep"


def main() -> None:
    with (SWEEP_DIR / "samples.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    rng = random.Random(2026)
    selected: list[dict[str, str]] = []
    groups = sorted({(row["model"], row["temperature"]) for row in rows})
    prompts = sorted({row["prompt"] for row in rows})
    for group_index, (model, temperature) in enumerate(groups):
        desired_prompt = prompts[group_index % len(prompts)]
        candidates = [
            row
            for row in rows
            if row["model"] == model
            and row["temperature"] == temperature
            and row["prompt"] == desired_prompt
        ]
        selected.append(rng.choice(candidates))

    rng.shuffle(selected)
    review_rows = []
    key_rows = []
    for index, row in enumerate(selected, 1):
        sample_id = f"S{index:02d}"
        review_rows.append(
            {
                "sample_id": sample_id,
                "prompt": row["prompt"],
                "output": row["output"],
                "coherence_score_1_to_5": "",
                "reviewer_notes": "",
            }
        )
        key_rows.append(
            {
                "sample_id": sample_id,
                "model": row["model"],
                "temperature": row["temperature"],
                "seed": row["seed"],
            }
        )

    review_path = SWEEP_DIR / "blind_coherence_review.csv"
    with review_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=review_rows[0].keys())
        writer.writeheader()
        writer.writerows(review_rows)

    key_path = SWEEP_DIR / "blind_coherence_key.csv"
    with key_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=key_rows[0].keys())
        writer.writeheader()
        writer.writerows(key_rows)

    print(f"Score these without opening the key: {review_path}")
    print(f"Reveal labels only after scoring: {key_path}")


if __name__ == "__main__":
    main()
