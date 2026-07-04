"""Run a CPU-only TinyStories-1M next-token inference smoke test."""

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


LOCAL_MODEL_DIR = Path(__file__).resolve().parent / "hf" / "TinyStories-1M"
PROMPT = "Once upon a time"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a CPU TinyStories-1M next-token inference smoke test."
    )
    parser.add_argument(
        "--prompt",
        default=PROMPT,
        help=f"Prompt text to run through the model. Default: {PROMPT!r}",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=1,
        help="Number of new tokens to generate. Default: 1",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not LOCAL_MODEL_DIR.exists():
        raise SystemExit(
            "Local model directory is missing. Run:\n"
            "  python models/download_tinystories.py"
        )

    torch.set_grad_enabled(False)
    device = torch.device("cpu")

    tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(LOCAL_MODEL_DIR)
    model.to(device)
    model.eval()

    inputs = tokenizer(args.prompt, return_tensors="pt").to(device)

    if args.max_new_tokens < 1:
        raise SystemExit("--max-new-tokens must be at least 1")

    with torch.no_grad():
        output = model(**inputs)
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    logits = output.logits
    next_token_id = torch.argmax(logits[:, -1, :], dim=-1)
    next_token = tokenizer.decode(next_token_id)
    generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    new_token_ids = generated_ids[0, inputs["input_ids"].shape[1] :]
    new_text = tokenizer.decode(new_token_ids, skip_special_tokens=True)

    print(f"Prompt: {args.prompt!r}")
    print(f"Input token IDs: {inputs['input_ids'].tolist()[0]}")
    print(f"Logits shape: {tuple(logits.shape)}")
    print(f"Greedy next token ID: {next_token_id.item()}")
    print(f"Greedy next token text: {next_token!r}")
    print(f"Generated new token IDs: {new_token_ids.tolist()}")
    print(f"Generated new text: {new_text!r}")
    print(f"Full generated text: {generated_text!r}")


if __name__ == "__main__":
    main()
