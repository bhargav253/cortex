"""Export TinyStories-1M PyTorch weights to a NumPy .npz archive."""

from pathlib import Path

import numpy as np
from transformers import AutoConfig, AutoModelForCausalLM


ROOT = Path(__file__).resolve().parents[1]
LOCAL_MODEL_DIR = ROOT / "models" / "hf" / "TinyStories-1M"
EXPORT_PATH = ROOT / "export" / "tinystories_1m_fp32.npz"


def main() -> None:
    if not LOCAL_MODEL_DIR.exists():
        raise SystemExit(
            "Local model directory is missing. Run:\n"
            "  python models/download_tinystories.py"
        )

    config = AutoConfig.from_pretrained(LOCAL_MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(LOCAL_MODEL_DIR)
    model.eval()

    arrays = {
        name: param.detach().cpu().numpy().astype(np.float32)
        for name, param in model.named_parameters()
    }

    arrays["config.num_layers"] = np.array(config.num_layers, dtype=np.int32)
    arrays["config.hidden_size"] = np.array(config.hidden_size, dtype=np.int32)
    arrays["config.num_heads"] = np.array(config.num_heads, dtype=np.int32)
    arrays["config.vocab_size"] = np.array(config.vocab_size, dtype=np.int32)
    arrays["config.max_position_embeddings"] = np.array(
        config.max_position_embeddings, dtype=np.int32
    )
    arrays["config.layer_norm_epsilon"] = np.array(
        config.layer_norm_epsilon, dtype=np.float32
    )

    EXPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(EXPORT_PATH, **arrays)

    print(f"Wrote {EXPORT_PATH}")
    print(f"Arrays: {len(arrays)}")


if __name__ == "__main__":
    main()
