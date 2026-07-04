"""Download TinyStories-1M into the project-local model directory.

This keeps the Hugging Face files inspectable and avoids relying on the global
Hugging Face cache layout for this project.
"""

from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "roneneldan/TinyStories-1M"
LOCAL_MODEL_DIR = Path(__file__).resolve().parent / "hf" / "TinyStories-1M"


def main() -> None:
    LOCAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Downloading tokenizer for {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.save_pretrained(LOCAL_MODEL_DIR)

    print(f"Downloading model for {MODEL_ID}...")
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
    model.save_pretrained(LOCAL_MODEL_DIR, safe_serialization=True)

    print(f"Saved model files to: {LOCAL_MODEL_DIR}")


if __name__ == "__main__":
    main()

