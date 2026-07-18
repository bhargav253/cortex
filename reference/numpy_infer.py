"""NumPy prefill/decode inference for TinyStories-1M."""

from pathlib import Path
from typing import Optional

import numpy as np
from transformers import AutoTokenizer

from kv_cache import (
    KVCache,
    append_layer_cache,
    cache_length,
    empty_kv_cache,
    layer_cache_length,
)


ROOT = Path(__file__).resolve().parents[1]
LOCAL_MODEL_DIR = ROOT / "models" / "hf" / "TinyStories-1M"
WEIGHTS_PATH = ROOT / "export" / "tinystories_1m_fp32.npz"
PROMPT = "Once upon a time"


def linear(
    x: np.ndarray, weight: np.ndarray, bias: Optional[np.ndarray] = None
) -> np.ndarray:
    y = x @ weight.T
    if bias is not None:
        y = y + bias
    return y.astype(np.float32)


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x, dtype=np.float32)
    return (e / np.sum(e, axis=-1, keepdims=True)).astype(np.float32)


def layernorm(
    x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float
) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    y = (x - mean) / np.sqrt(var + eps)
    return (y * gamma + beta).astype(np.float32)


def gelu_new(x: np.ndarray) -> np.ndarray:
    coeff = np.float32(np.sqrt(2.0 / np.pi))
    return (
        0.5
        * x
        * (1.0 + np.tanh(coeff * (x + np.float32(0.044715) * (x**3))))
    ).astype(np.float32)


def causal_mask(seq_len: int) -> np.ndarray:
    return np.tril(np.ones((seq_len, seq_len), dtype=bool))


def causal_decode_mask(query_len: int, key_len: int, past_len: int) -> np.ndarray:
    query_positions = past_len + np.arange(query_len)[:, None]
    key_positions = np.arange(key_len)[None, :]
    return key_positions <= query_positions


def split_heads(x: np.ndarray, num_heads: int) -> np.ndarray:
    batch, seq_len, hidden = x.shape
    head_dim = hidden // num_heads
    x = x.reshape(batch, seq_len, num_heads, head_dim)
    return np.transpose(x, (0, 2, 1, 3))


def merge_heads(x: np.ndarray) -> np.ndarray:
    batch, num_heads, seq_len, head_dim = x.shape
    x = np.transpose(x, (0, 2, 1, 3))
    return x.reshape(batch, seq_len, num_heads * head_dim)


def self_attention(
    hidden: np.ndarray,
    weights: np.lib.npyio.NpzFile,
    layer: int,
    num_heads: int,
    cache: Optional[KVCache] = None,
    use_cache: bool = False,
) -> np.ndarray:
    prefix = f"transformer.h.{layer}.attn.attention"
    query = linear(hidden, weights[f"{prefix}.q_proj.weight"])
    key = linear(hidden, weights[f"{prefix}.k_proj.weight"])
    value = linear(hidden, weights[f"{prefix}.v_proj.weight"])

    query = split_heads(query, num_heads)
    key = split_heads(key, num_heads)
    value = split_heads(value, num_heads)

    past_len = layer_cache_length(cache, layer)
    if use_cache:
        if cache is None:
            raise ValueError("use_cache=True requires a KV cache")
        append_layer_cache(cache, layer, key, value)
        key = cache[layer]["key"]
        value = cache[layer]["value"]

    scores = query @ np.swapaxes(key, -1, -2)

    query_len = hidden.shape[1]
    key_len = key.shape[2]
    if use_cache:
        mask = causal_decode_mask(query_len, key_len, past_len)
    else:
        mask = causal_mask(query_len)
    scores = np.where(mask[None, None, :, :], scores, np.float32(-1.0e9))
    probs = softmax(scores)
    context = probs @ value
    context = merge_heads(context)

    return linear(
        context,
        weights[f"{prefix}.out_proj.weight"],
        weights[f"{prefix}.out_proj.bias"],
    )


def forward(
    input_ids: np.ndarray,
    weights: np.lib.npyio.NpzFile,
    cache: Optional[KVCache] = None,
    use_cache: bool = False,
) -> np.ndarray:
    num_layers = int(weights["config.num_layers"])
    num_heads = int(weights["config.num_heads"])
    eps = float(weights["config.layer_norm_epsilon"])

    batch, seq_len = input_ids.shape
    past_len = cache_length(cache) if use_cache else 0
    position_ids = past_len + np.arange(seq_len, dtype=np.int64)[None, :]
    position_ids = np.repeat(position_ids, batch, axis=0)

    hidden = weights["transformer.wte.weight"][input_ids]
    hidden = hidden + weights["transformer.wpe.weight"][position_ids]
    hidden = hidden.astype(np.float32)

    for layer in range(num_layers):
        prefix = f"transformer.h.{layer}"

        residual = hidden
        hidden = layernorm(
            hidden,
            weights[f"{prefix}.ln_1.weight"],
            weights[f"{prefix}.ln_1.bias"],
            eps,
        )
        hidden = residual + self_attention(
            hidden,
            weights,
            layer,
            num_heads,
            cache=cache,
            use_cache=use_cache,
        )

        residual = hidden
        hidden = layernorm(
            hidden,
            weights[f"{prefix}.ln_2.weight"],
            weights[f"{prefix}.ln_2.bias"],
            eps,
        )
        hidden = linear(
            hidden,
            weights[f"{prefix}.mlp.c_fc.weight"],
            weights[f"{prefix}.mlp.c_fc.bias"],
        )
        hidden = gelu_new(hidden)
        hidden = linear(
            hidden,
            weights[f"{prefix}.mlp.c_proj.weight"],
            weights[f"{prefix}.mlp.c_proj.bias"],
        )
        hidden = residual + hidden

    hidden = layernorm(
        hidden,
        weights["transformer.ln_f.weight"],
        weights["transformer.ln_f.bias"],
        eps,
    )
    return linear(hidden, weights["transformer.wte.weight"])


def prefill(
    input_ids: np.ndarray, weights: np.lib.npyio.NpzFile
) -> tuple[np.ndarray, KVCache]:
    cache = empty_kv_cache(int(weights["config.num_layers"]))
    logits = forward(input_ids, weights, cache=cache, use_cache=True)
    return logits, cache


def decode_one_token(
    input_id: np.ndarray, weights: np.lib.npyio.NpzFile, cache: KVCache
) -> np.ndarray:
    if input_id.ndim == 1:
        input_id = input_id[:, None]
    if input_id.shape[1] != 1:
        raise ValueError("decode_one_token expects shape batch x 1")
    return forward(input_id, weights, cache=cache, use_cache=True)


def load_weights(path: Path = WEIGHTS_PATH) -> np.lib.npyio.NpzFile:
    if not path.exists():
        raise SystemExit(
            "Exported weights are missing. Run:\n"
            "  .venv/bin/python export/export_weights.py"
        )
    return np.load(path)


def tokenize(prompt: str = PROMPT) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_DIR)
    encoded = tokenizer(prompt, return_tensors="np")
    return encoded["input_ids"].astype(np.int64)


def main() -> None:
    input_ids = tokenize(PROMPT)
    with load_weights() as weights:
        logits = forward(input_ids, weights)

    next_token_id = int(np.argmax(logits[:, -1, :], axis=-1)[0])
    tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_DIR)

    print(f"Prompt: {PROMPT!r}")
    print(f"Input token IDs: {input_ids.tolist()[0]}")
    print(f"NumPy logits shape: {logits.shape}")
    print(f"Greedy next token ID: {next_token_id}")
    print(f"Greedy next token text: {tokenizer.decode([next_token_id])!r}")


if __name__ == "__main__":
    main()
