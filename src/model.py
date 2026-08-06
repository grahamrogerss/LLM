"""GPT-2-style model implemented with basic PyTorch building blocks.

The implementation is extracted from the chapter notebooks so experiment
scripts can import it without executing notebook demonstrations or training.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int = 50_257
    context_length: int = 256
    emb_dim: int = 768
    n_heads: int = 12
    n_layers: int = 12
    drop_rate: float = 0.0
    qkv_bias: bool = True

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class LayerNorm(nn.Module):
    def __init__(self, emb_dim: int) -> None:
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        variance = x.var(dim=-1, keepdim=True, unbiased=False)
        normalized = (x - mean) / torch.sqrt(variance + self.eps)
        return self.scale * normalized + self.shift


class GELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        coefficient = torch.sqrt(torch.tensor(2.0 / torch.pi, device=x.device))
        return 0.5 * x * (1 + torch.tanh(coefficient * (x + 0.044715 * x.pow(3))))


class FeedForward(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(config.emb_dim, 4 * config.emb_dim),
            GELU(),
            nn.Linear(4 * config.emb_dim, config.emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        if config.emb_dim % config.n_heads != 0:
            raise ValueError("emb_dim must be divisible by n_heads")

        self.d_out = config.emb_dim
        self.num_heads = config.n_heads
        self.head_dim = config.emb_dim // config.n_heads
        self.W_query = nn.Linear(config.emb_dim, config.emb_dim, bias=config.qkv_bias)
        self.W_key = nn.Linear(config.emb_dim, config.emb_dim, bias=config.qkv_bias)
        self.W_value = nn.Linear(config.emb_dim, config.emb_dim, bias=config.qkv_bias)
        self.out_proj = nn.Linear(config.emb_dim, config.emb_dim)
        self.dropout = nn.Dropout(config.drop_rate)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(config.context_length, config.context_length), diagonal=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, num_tokens, _ = x.shape
        keys = self.W_key(x).view(batch_size, num_tokens, self.num_heads, self.head_dim)
        queries = self.W_query(x).view(batch_size, num_tokens, self.num_heads, self.head_dim)
        values = self.W_value(x).view(batch_size, num_tokens, self.num_heads, self.head_dim)

        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        scores = queries @ keys.transpose(2, 3)
        mask = self.mask.bool()[:num_tokens, :num_tokens]
        scores.masked_fill_(mask, -torch.inf)
        weights = torch.softmax(scores / self.head_dim**0.5, dim=-1)
        weights = self.dropout(weights)

        context = (weights @ values).transpose(1, 2)
        context = context.contiguous().view(batch_size, num_tokens, self.d_out)
        return self.out_proj(context)


class TransformerBlock(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.att = MultiHeadAttention(config)
        self.ff = FeedForward(config)
        self.norm1 = LayerNorm(config.emb_dim)
        self.norm2 = LayerNorm(config.emb_dim)
        self.drop_shortcut = nn.Dropout(config.drop_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_shortcut(self.att(self.norm1(x)))
        x = x + self.drop_shortcut(self.ff(self.norm2(x)))
        return x


class GPTModel(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.emb_dim)
        self.pos_emb = nn.Embedding(config.context_length, config.emb_dim)
        self.drop_emb = nn.Dropout(config.drop_rate)
        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.final_norm = LayerNorm(config.emb_dim)
        self.out_head = nn.Linear(config.emb_dim, config.vocab_size, bias=False)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        _, sequence_length = token_ids.shape
        positions = torch.arange(sequence_length, device=token_ids.device)
        x = self.tok_emb(token_ids) + self.pos_emb(positions)
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        return self.out_head(x)


def _assign(left: torch.Tensor, right: np.ndarray) -> nn.Parameter:
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch: expected {left.shape}, received {right.shape}")
    return nn.Parameter(torch.as_tensor(right, dtype=left.dtype))


def load_openai_gpt2_weights(model: GPTModel, params: dict[str, Any]) -> None:
    """Load parameters produced by ``gpt_download.download_and_load_gpt2``."""

    model.pos_emb.weight = _assign(model.pos_emb.weight, params["wpe"])
    model.tok_emb.weight = _assign(model.tok_emb.weight, params["wte"])

    for block_index, block_params in enumerate(params["blocks"]):
        block = model.trf_blocks[block_index]
        q_w, k_w, v_w = np.split(block_params["attn"]["c_attn"]["w"], 3, axis=-1)
        q_b, k_b, v_b = np.split(block_params["attn"]["c_attn"]["b"], 3, axis=-1)
        block.att.W_query.weight = _assign(block.att.W_query.weight, q_w.T)
        block.att.W_key.weight = _assign(block.att.W_key.weight, k_w.T)
        block.att.W_value.weight = _assign(block.att.W_value.weight, v_w.T)
        block.att.W_query.bias = _assign(block.att.W_query.bias, q_b)
        block.att.W_key.bias = _assign(block.att.W_key.bias, k_b)
        block.att.W_value.bias = _assign(block.att.W_value.bias, v_b)
        block.att.out_proj.weight = _assign(
            block.att.out_proj.weight, block_params["attn"]["c_proj"]["w"].T
        )
        block.att.out_proj.bias = _assign(
            block.att.out_proj.bias, block_params["attn"]["c_proj"]["b"]
        )
        block.ff.layers[0].weight = _assign(
            block.ff.layers[0].weight, block_params["mlp"]["c_fc"]["w"].T
        )
        block.ff.layers[0].bias = _assign(
            block.ff.layers[0].bias, block_params["mlp"]["c_fc"]["b"]
        )
        block.ff.layers[2].weight = _assign(
            block.ff.layers[2].weight, block_params["mlp"]["c_proj"]["w"].T
        )
        block.ff.layers[2].bias = _assign(
            block.ff.layers[2].bias, block_params["mlp"]["c_proj"]["b"]
        )
        block.norm1.scale = _assign(block.norm1.scale, block_params["ln_1"]["g"])
        block.norm1.shift = _assign(block.norm1.shift, block_params["ln_1"]["b"])
        block.norm2.scale = _assign(block.norm2.scale, block_params["ln_2"]["g"])
        block.norm2.shift = _assign(block.norm2.shift, block_params["ln_2"]["b"])

    model.final_norm.scale = _assign(model.final_norm.scale, params["g"])
    model.final_norm.shift = _assign(model.final_norm.shift, params["b"])
    model.out_head.weight = _assign(model.out_head.weight, params["wte"])
