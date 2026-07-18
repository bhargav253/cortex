"""KV-cache helpers for the NumPy TinyStories reference."""

from typing import Dict, List, Optional

import numpy as np


LayerCache = Dict[str, np.ndarray]
KVCache = List[LayerCache]


def empty_kv_cache(num_layers: int) -> KVCache:
    return [{} for _ in range(num_layers)]


def cache_length(cache: Optional[KVCache]) -> int:
    if not cache or not cache[0]:
        return 0
    return int(cache[0]["key"].shape[2])


def layer_cache_length(cache: Optional[KVCache], layer: int) -> int:
    if not cache or not cache[layer]:
        return 0
    return int(cache[layer]["key"].shape[2])


def append_layer_cache(
    cache: KVCache, layer: int, key: np.ndarray, value: np.ndarray
) -> None:
    if cache[layer]:
        cache[layer]["key"] = np.concatenate([cache[layer]["key"], key], axis=2)
        cache[layer]["value"] = np.concatenate([cache[layer]["value"], value], axis=2)
    else:
        cache[layer]["key"] = key.copy()
        cache[layer]["value"] = value.copy()


def layer_key_value(cache: KVCache, layer: int) -> tuple[np.ndarray, np.ndarray]:
    return cache[layer]["key"], cache[layer]["value"]
