#!/usr/bin/env python3
"""Plot training and validation losses from completed adaptation runs."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main() -> None:
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for axis, corpus in zip(axes, ("alice", "art_of_war", "sms")):
        with (RESULTS / f"training_{corpus}.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        steps = [int(row["step"]) for row in rows]
        axis.plot(steps, [float(row["train_loss"]) for row in rows], marker="o", label="train")
        axis.plot(
            steps,
            [float(row["validation_loss"]) for row in rows],
            marker="o",
            label="validation",
        )
        axis.set(title=corpus.replace("_", " ").title(), xlabel="Optimizer step")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Cross-entropy loss")
    axes[-1].legend()
    figure.tight_layout()
    output = RESULTS / "training_losses.png"
    figure.savefig(output, dpi=160)
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()
