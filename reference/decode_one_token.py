"""Verify one-token NumPy decode with KV cache."""

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from numpy_infer import PROMPT, decode_one_token, forward, load_weights, prefill
from kv_cache import cache_length


ROOT = Path(__file__).resolve().parents[1]
LOCAL_MODEL_DIR = ROOT / "models" / "hf" / "TinyStories-1M"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one-token cached NumPy decode.")
    parser.add_argument("--prompt", default=PROMPT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_DIR)
    input_ids = tokenizer(args.prompt, return_tensors="np")["input_ids"].astype(np.int64)

    with load_weights() as weights:
        prefill_logits, cache = prefill(input_ids, weights)
        first_new_token = np.argmax(prefill_logits[:, -1, :], axis=-1).astype(np.int64)
        decode_logits = decode_one_token(first_new_token[:, None], weights, cache)

        full_input_ids = np.concatenate([input_ids, first_new_token[:, None]], axis=1)
        full_logits = forward(full_input_ids, weights)

    cached_last = decode_logits[:, -1, :]
    full_last = full_logits[:, -1, :]
    diff = np.abs(cached_last - full_last)

    torch.set_grad_enabled(False)
    model = AutoModelForCausalLM.from_pretrained(LOCAL_MODEL_DIR)
    model.eval()
    torch_input_ids = torch.from_numpy(full_input_ids)
    with torch.no_grad():
        torch_last = model(input_ids=torch_input_ids).logits[:, -1, :].detach().cpu().numpy()

    torch_diff = np.abs(cached_last - torch_last)
    cached_next = int(np.argmax(cached_last, axis=-1)[0])
    torch_next = int(np.argmax(torch_last, axis=-1)[0])

    print(f"Prompt: {args.prompt!r}")
    print(f"Prompt token IDs: {input_ids.tolist()[0]}")
    print(f"Prefill chose token ID: {int(first_new_token[0])}")
    print(f"Prefill chose token text: {tokenizer.decode(first_new_token.tolist())!r}")
    print(f"Cache length after decode: {cache_length(cache)}")
    print(f"Cached decode logits shape: {decode_logits.shape}")
    print(f"Cached-vs-full NumPy max abs diff: {float(np.max(diff)):.8f}")
    print(f"Cached-vs-full NumPy mean abs diff: {float(np.mean(diff)):.8f}")
    print(f"Cached-vs-PyTorch max abs diff: {float(np.max(torch_diff)):.8f}")
    print(f"Cached-vs-PyTorch mean abs diff: {float(np.mean(torch_diff)):.8f}")
    print(f"Cached decode next token ID: {cached_next}")
    print(f"PyTorch full next token ID: {torch_next}")
    print(f"Cached decode next token text: {tokenizer.decode([cached_next])!r}")
    print(f"PyTorch full next token text: {tokenizer.decode([torch_next])!r}")

    if cached_next != torch_next:
        raise SystemExit("Cached NumPy decode next-token mismatch")


if __name__ == "__main__":
    main()
