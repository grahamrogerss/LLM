#!/usr/bin/env python3
"""Generate controlled samples and summarize lexical diversity by temperature."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tiktoken
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.checkpoints import load_model_checkpoint
from src.generation import diversity_metrics, generate
from src.training import select_device, set_seed


DEFAULT_PROMPTS = (
    "The leader considered",
    "At the edge of the forest",
    "When the message arrived",
)


def checkpoint_paths(root: Path) -> dict[str, Path]:
    return {
        "base": root / "checkpoints" / "gpt2_124m_base.pth",
        "alice": root / "results" / "checkpoints" / "gpt2_alice.pth",
        "art_of_war": root / "results" / "checkpoints" / "gpt2_art_of_war.pth",
        "sms": root / "results" / "checkpoints" / "gpt2_sms.pth",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["base", "alice", "art_of_war", "sms"])
    parser.add_argument("--temperatures", nargs="+", type=float, default=[0, 0.3, 0.7, 1.0, 1.3, 1.5])
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33, 44, 55])
    parser.add_argument("--prompts", nargs="+", default=list(DEFAULT_PROMPTS))
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "temperature_sweep")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = tiktoken.get_encoding("gpt2")
    device = select_device()
    paths = checkpoint_paths(PROJECT_ROOT)
    rows: list[dict[str, object]] = []

    for model_name in args.models:
        path = paths.get(model_name, Path(model_name))
        if not path.exists():
            raise FileNotFoundError(f"Missing checkpoint for {model_name}: {path}")
        model = load_model_checkpoint(path, device)
        for temperature in args.temperatures:
            seeds = args.seeds[:1] if temperature == 0 else args.seeds
            for prompt in args.prompts:
                prompt_ids = tokenizer.encode(prompt)
                encoded = torch.tensor(prompt_ids, device=device).repeat(len(seeds), 1)
                generators = None
                if temperature > 0:
                    generators = [torch.Generator().manual_seed(seed) for seed in seeds]
                output = generate(
                    model,
                    encoded,
                    max_new_tokens=args.max_new_tokens,
                    context_length=model.config.context_length,
                    temperature=temperature,
                    top_k=args.top_k,
                    generators=generators,
                )
                for row_index, seed in enumerate(seeds):
                    row: dict[str, object] = {
                        "model": model_name,
                        "temperature": temperature,
                        "seed": seed,
                        "prompt": prompt,
                        "output": tokenizer.decode(output[row_index].tolist()).replace("\n", " "),
                    }
                    continuation = output[row_index, len(prompt_ids) :].tolist()
                    row.update(diversity_metrics(continuation))
                    rows.append(row)
        del model
        if device.type == "mps":
            torch.mps.empty_cache()

    raw_path = args.output_dir / "samples.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    grouped: dict[tuple[str, float], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["model"]), float(row["temperature"]))].append(row)
    summary: list[dict[str, object]] = []
    metric_names = ("distinct_1", "distinct_2", "token_repetition_rate", "repeated_bigram_rate")
    for (model_name, temperature), group in sorted(grouped.items()):
        item: dict[str, object] = {
            "model": model_name,
            "temperature": temperature,
            "sample_count": len(group),
        }
        for metric in metric_names:
            values = [float(row[metric]) for row in group]
            item[f"mean_{metric}"] = statistics.mean(values)
            item[f"stdev_{metric}"] = statistics.stdev(values) if len(values) > 1 else 0.0
        summary.append(item)

    summary_path = args.output_dir / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for model_name in args.models:
        model_rows = [row for row in summary if row["model"] == model_name]
        temperatures = [float(row["temperature"]) for row in model_rows]
        axes[0].plot(temperatures, [row["mean_distinct_2"] for row in model_rows], marker="o", label=model_name)
        axes[1].plot(temperatures, [row["mean_repeated_bigram_rate"] for row in model_rows], marker="o", label=model_name)
    axes[0].set(title="Bigram diversity", xlabel="Temperature", ylabel="Mean distinct-2")
    axes[1].set(title="Bigram repetition", xlabel="Temperature", ylabel="Mean repeated-bigram rate")
    axes[0].legend()
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(args.output_dir / "temperature_metrics.png", dpi=160)
    plt.close(figure)

    config = vars(args).copy()
    config["output_dir"] = str(config["output_dir"])
    (args.output_dir / "experiment_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(rows)} samples to {raw_path}")
    print(f"Wrote aggregate metrics to {summary_path}")


if __name__ == "__main__":
    main()
