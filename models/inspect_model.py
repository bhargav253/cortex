"""Inspect TinyStories-1M config, parameters, and activation shapes."""

from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


LOCAL_MODEL_DIR = Path(__file__).resolve().parent / "hf" / "TinyStories-1M"
SHAPE_TRACE_PATH = Path(__file__).resolve().parents[1] / "analysis" / "shape_trace.txt"
DOCS_PATH = Path(__file__).resolve().parents[1] / "docs" / "model_shapes.md"
PROMPT = "Once upon a time"


def format_shape(shape) -> str:
    return "x".join(str(dim) for dim in shape)


def config_value(config, *names, default="unknown"):
    for name in names:
        value = getattr(config, name, None)
        if value is not None:
            return value
    return default


def module_hook_names(num_layers: int) -> list[str]:
    names = ["transformer.wte", "transformer.wpe"]
    for layer in range(num_layers):
        prefix = f"transformer.h.{layer}"
        names.extend(
            [
                f"{prefix}.ln_1",
                f"{prefix}.attn.attention.q_proj",
                f"{prefix}.attn.attention.k_proj",
                f"{prefix}.attn.attention.v_proj",
                f"{prefix}.attn.attention.out_proj",
                f"{prefix}.ln_2",
                f"{prefix}.mlp.c_fc",
                f"{prefix}.mlp.act",
                f"{prefix}.mlp.c_proj",
            ]
        )
    names.extend(["transformer.ln_f", "lm_head"])
    return names


def main() -> None:
    if not LOCAL_MODEL_DIR.exists():
        raise SystemExit(
            "Local model directory is missing. Run:\n"
            "  python models/download_tinystories.py"
        )

    torch.set_grad_enabled(False)

    config = AutoConfig.from_pretrained(LOCAL_MODEL_DIR)
    tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(LOCAL_MODEL_DIR)
    model.eval()

    inputs = tokenizer(PROMPT, return_tensors="pt")
    batch_size, seq_len = inputs["input_ids"].shape
    num_layers = config_value(config, "num_layers", "n_layer")
    hidden_size = config_value(config, "hidden_size", "n_embd")
    num_heads = config_value(config, "num_heads", "n_head")
    head_dim = hidden_size // num_heads

    activation_shapes = []
    hook_names = module_hook_names(num_layers)

    hooks = []
    modules = dict(model.named_modules())

    def make_hook(name):
        def hook(_module, _inputs, output):
            if isinstance(output, tuple):
                output = output[0]
            if hasattr(output, "shape"):
                activation_shapes.append((name, tuple(output.shape)))

        return hook

    for name in hook_names:
        module = modules.get(name)
        if module is not None:
            hooks.append(module.register_forward_hook(make_hook(name)))

    with torch.no_grad():
        output = model(**inputs, output_attentions=True)

    for hook in hooks:
        hook.remove()

    parameter_rows = [
        (name, tuple(param.shape), param.numel())
        for name, param in model.named_parameters()
    ]
    attention_rows = []
    for layer, attention in enumerate(output.attentions or []):
        attention_shape = tuple(attention.shape)
        attention_rows.extend(
            [
                (
                    layer,
                    "attention scores before softmax",
                    (batch_size, num_heads, seq_len, seq_len),
                    "Derived; same shape as attention probabilities.",
                ),
                (
                    layer,
                    "attention probabilities after softmax",
                    attention_shape,
                    "Captured from model output_attentions=True.",
                ),
                (
                    layer,
                    "attention-value matmul per head",
                    (batch_size, num_heads, seq_len, head_dim),
                    "Derived from probs @ V.",
                ),
            ]
        )

    trace_lines = [
        f"Prompt: {PROMPT!r}",
        f"Input IDs shape: {format_shape(inputs['input_ids'].shape)}",
        f"Logits shape: {format_shape(output.logits.shape)}",
        "",
        "Activation shapes:",
    ]
    trace_lines.extend(
        f"{name:<48} {format_shape(shape)}" for name, shape in activation_shapes
    )
    trace_lines.extend(["", "Attention internal shapes:"])
    trace_lines.extend(
        f"layer {layer:<2} {name:<36} {format_shape(shape)} ({note})"
        for layer, name, shape, note in attention_rows
    )
    SHAPE_TRACE_PATH.write_text("\n".join(trace_lines) + "\n")

    lines = [
        "# TinyStories-1M Model Shapes",
        "",
        "## Source",
        "",
        f"- Local model path: `{LOCAL_MODEL_DIR}`",
        f"- Prompt: `{PROMPT}`",
        f"- Model class: `{model.__class__.__name__}`",
        f"- Config model type: `{config.model_type}`",
        "",
        "## Key Config",
        "",
        f"- Layers: `{num_layers}`",
        f"- Hidden size: `{hidden_size}`",
        f"- Attention heads: `{num_heads}`",
        f"- Head dimension: `{head_dim}`",
        f"- Vocabulary size: `{config_value(config, 'vocab_size')}`",
        f"- Context length: `{config_value(config, 'max_position_embeddings', 'n_positions')}`",
        f"- Activation: `{getattr(config, 'activation_function', 'unknown')}`",
        f"- LayerNorm epsilon: `{getattr(config, 'layer_norm_epsilon', 'unknown')}`",
        "",
        "## Smoke Test Output",
        "",
        f"- Input IDs shape: `{format_shape(inputs['input_ids'].shape)}`",
        f"- Logits shape: `{format_shape(output.logits.shape)}`",
        "",
        "## Activation Shapes",
        "",
        "These are captured from all 8 repeated transformer blocks, not only block 0.",
        "",
        "| Module | Output shape |",
        "|---|---:|",
    ]

    for name, shape in activation_shapes:
        lines.append(f"| `{name}` | `{format_shape(shape)}` |")

    lines.extend(
        [
            "",
            "## Parameter Shapes",
            "",
            "| Parameter | Shape | Elements |",
            "|---|---:|---:|",
        ]
    )

    for name, shape, numel in parameter_rows:
        lines.append(f"| `{name}` | `{format_shape(shape)}` | `{numel}` |")

    lines.extend(
        [
            "",
            "## Attention Internal Shapes",
            "",
            "Attention score tensors are not named PyTorch submodules in this Hugging Face model. The score and attention-value shapes below are derived from the captured attention probabilities and the model config.",
            "",
            "| Layer | Tensor | Shape | Note |",
            "|---:|---|---:|---|",
        ]
    )

    for layer, name, shape, note in attention_rows:
        lines.append(f"| `{layer}` | `{name}` | `{format_shape(shape)}` | {note} |")

    DOCS_PATH.write_text("\n".join(lines) + "\n")

    print(f"Wrote {SHAPE_TRACE_PATH}")
    print(f"Wrote {DOCS_PATH}")
    print(f"Model class: {model.__class__.__name__}")
    print(f"Logits shape: {tuple(output.logits.shape)}")
    print(f"Parameters: {sum(numel for _, _, numel in parameter_rows):,}")


if __name__ == "__main__":
    main()
