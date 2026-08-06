"""Checkpoint conversion and loading helpers."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from src.model import GPTConfig, GPTModel, load_openai_gpt2_weights


def convert_local_openai_checkpoint(
    source_dir: Path, destination: Path
) -> GPTConfig:
    """Convert the locally downloaded TensorFlow GPT-2 124M weights to PyTorch."""

    import tensorflow as tf

    from gpt_download import load_gpt2_params_from_tf_ckpt

    settings = json.loads((source_dir / "hparams.json").read_text(encoding="utf-8"))
    checkpoint = tf.train.latest_checkpoint(str(source_dir))
    if checkpoint is None:
        raise FileNotFoundError(f"No TensorFlow checkpoint found in {source_dir}")
    params = load_gpt2_params_from_tf_ckpt(checkpoint, settings)
    config = GPTConfig(
        vocab_size=int(settings["n_vocab"]),
        context_length=int(settings["n_ctx"]),
        emb_dim=int(settings["n_embd"]),
        n_heads=int(settings["n_head"]),
        n_layers=int(settings["n_layer"]),
        drop_rate=0.0,
        qkv_bias=True,
    )
    model = GPTModel(config)
    load_openai_gpt2_weights(model, params)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config.as_dict(), "model_state_dict": model.state_dict()}, destination)
    return config


def load_model_checkpoint(path: Path, device: torch.device) -> GPTModel:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    config = GPTConfig(**payload["config"])
    model = GPTModel(config)
    model.load_state_dict(payload["model_state_dict"])
    return model.to(device)


def save_model_checkpoint(model: GPTModel, path: Path, metadata: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": model.config.as_dict(),
            "model_state_dict": model.state_dict(),
            "metadata": metadata,
        },
        path,
    )
