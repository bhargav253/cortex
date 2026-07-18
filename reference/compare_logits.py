"""Compare TinyStories-1M PyTorch logits against the NumPy reference."""

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from numpy_infer import PROMPT, forward, load_weights


ROOT = Path(__file__).resolve().parents[1]
LOCAL_MODEL_DIR = ROOT / "models" / "hf" / "TinyStories-1M"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare PyTorch and NumPy TinyStories logits."
    )
    parser.add_argument("--prompt", default=PROMPT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    torch.set_grad_enabled(False)
    tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(LOCAL_MODEL_DIR)
    model.eval()

    torch_inputs = tokenizer(args.prompt, return_tensors="pt")
    np_input_ids = torch_inputs["input_ids"].cpu().numpy().astype(np.int64)

    with torch.no_grad():
        torch_logits = model(**torch_inputs).logits.detach().cpu().numpy()

    with load_weights() as weights:
        numpy_logits = forward(np_input_ids, weights)

    diff = np.abs(torch_logits - numpy_logits)
    max_abs_diff = float(np.max(diff))
    mean_abs_diff = float(np.mean(diff))

    torch_next = int(np.argmax(torch_logits[:, -1, :], axis=-1)[0])
    numpy_next = int(np.argmax(numpy_logits[:, -1, :], axis=-1)[0])

    print(f"Prompt: {args.prompt!r}")
    print(f"Input token IDs: {np_input_ids.tolist()[0]}")
    print(f"PyTorch logits shape: {torch_logits.shape}")
    print(f"NumPy logits shape: {numpy_logits.shape}")
    print(f"Max abs diff: {max_abs_diff:.8f}")
    print(f"Mean abs diff: {mean_abs_diff:.8f}")
    print(f"PyTorch next token ID: {torch_next}")
    print(f"NumPy next token ID: {numpy_next}")
    print(f"PyTorch next token text: {tokenizer.decode([torch_next])!r}")
    print(f"NumPy next token text: {tokenizer.decode([numpy_next])!r}")

    if torch_next != numpy_next:
        raise SystemExit("Next-token mismatch between PyTorch and NumPy")


if __name__ == "__main__":
    main()
