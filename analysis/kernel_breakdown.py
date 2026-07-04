"""Generate a kernel breakdown for TinyStories-1M.

The estimates are intentionally simple. They are for architecture reasoning,
not for final performance prediction.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
LOCAL_MODEL_DIR = ROOT / "models" / "hf" / "TinyStories-1M"
CSV_PATH = ROOT / "analysis" / "kernel_breakdown.csv"
DOCS_PATH = ROOT / "docs" / "kernel_list.md"
PROMPT = "Once upon a time"
FP32_BYTES = 4
INT64_BYTES = 8


@dataclass
class KernelRow:
    order: int
    scope: str
    kernel: str
    kind: str
    input_shape: str
    weight_shape: str
    output_shape: str
    macs: int
    bytes_read: int
    bytes_written: int
    first_vortex_target: str
    notes: str

    @property
    def arithmetic_intensity(self) -> str:
        total_bytes = self.bytes_read + self.bytes_written
        if total_bytes == 0:
            return "0.0000"
        return f"{self.macs / total_bytes:.4f}"


def shape(*dims: int) -> str:
    return "x".join(str(dim) for dim in dims)


def tensor_bytes(*dims: int, bytes_per_element: int = FP32_BYTES) -> int:
    count = 1
    for dim in dims:
        count *= dim
    return count * bytes_per_element


def add_row(rows: list[KernelRow], **kwargs) -> None:
    rows.append(KernelRow(order=len(rows) + 1, **kwargs))


def linear_bytes(batch: int, seq: int, in_dim: int, out_dim: int, bias: bool) -> tuple[int, int]:
    bytes_read = tensor_bytes(batch, seq, in_dim)
    bytes_read += tensor_bytes(in_dim, out_dim)
    if bias:
        bytes_read += tensor_bytes(out_dim)
    bytes_written = tensor_bytes(batch, seq, out_dim)
    return bytes_read, bytes_written


def main() -> None:
    if not LOCAL_MODEL_DIR.exists():
        raise SystemExit(
            "Local model directory is missing. Run:\n"
            "  python models/download_tinystories.py"
        )

    config = AutoConfig.from_pretrained(LOCAL_MODEL_DIR)
    tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_DIR)
    inputs = tokenizer(PROMPT, return_tensors="pt")

    batch, seq = inputs["input_ids"].shape
    layers = config.num_layers
    hidden = config.hidden_size
    heads = config.num_heads
    head_dim = hidden // heads
    vocab = config.vocab_size
    context = config.max_position_embeddings
    mlp = getattr(config, "intermediate_size", None) or 4 * hidden

    rows: list[KernelRow] = []

    add_row(
        rows,
        scope="input",
        kernel="token embedding lookup",
        kind="embedding lookup",
        input_shape=shape(batch, seq),
        weight_shape=shape(vocab, hidden),
        output_shape=shape(batch, seq, hidden),
        macs=0,
        bytes_read=tensor_bytes(batch, seq, bytes_per_element=INT64_BYTES)
        + tensor_bytes(batch, seq, hidden),
        bytes_written=tensor_bytes(batch, seq, hidden),
        first_vortex_target="No",
        notes="Mostly indexed memory reads. Tokenizer stays on CPU.",
    )
    add_row(
        rows,
        scope="input",
        kernel="position embedding lookup",
        kind="embedding lookup",
        input_shape=shape(batch, seq),
        weight_shape=shape(context, hidden),
        output_shape=shape(batch, seq, hidden),
        macs=0,
        bytes_read=tensor_bytes(batch, seq, bytes_per_element=INT64_BYTES)
        + tensor_bytes(batch, seq, hidden),
        bytes_written=tensor_bytes(batch, seq, hidden),
        first_vortex_target="No",
        notes="Learned absolute position embeddings for this GPT-Neo model.",
    )
    add_row(
        rows,
        scope="input",
        kernel="embedding residual add",
        kind="elementwise add",
        input_shape=f"{shape(batch, seq, hidden)} + {shape(batch, seq, hidden)}",
        weight_shape="-",
        output_shape=shape(batch, seq, hidden),
        macs=0,
        bytes_read=2 * tensor_bytes(batch, seq, hidden),
        bytes_written=tensor_bytes(batch, seq, hidden),
        first_vortex_target="Yes",
        notes="Adds token and position embeddings.",
    )

    for layer in range(layers):
        scope = f"block {layer}"

        add_row(
            rows,
            scope=scope,
            kernel="ln_1",
            kind="LayerNorm",
            input_shape=shape(batch, seq, hidden),
            weight_shape=f"gamma/beta {shape(hidden)}",
            output_shape=shape(batch, seq, hidden),
            macs=0,
            bytes_read=tensor_bytes(batch, seq, hidden) + 2 * tensor_bytes(hidden),
            bytes_written=tensor_bytes(batch, seq, hidden),
            first_vortex_target="Yes",
            notes="Reduction over hidden dimension per token plus affine scale/bias.",
        )

        for proj in ("q_proj", "k_proj", "v_proj"):
            bytes_read, bytes_written = linear_bytes(batch, seq, hidden, hidden, bias=False)
            add_row(
                rows,
                scope=scope,
                kernel=proj,
                kind="linear / GEMM",
                input_shape=shape(batch, seq, hidden),
                weight_shape=shape(hidden, hidden),
                output_shape=shape(batch, seq, hidden),
                macs=batch * seq * hidden * hidden,
                bytes_read=bytes_read,
                bytes_written=bytes_written,
                first_vortex_target="Yes",
                notes="One learned projection for attention.",
            )

        attn_matrix_bytes = tensor_bytes(batch, heads, seq, seq)
        qkv_bytes = tensor_bytes(batch, heads, seq, head_dim)
        add_row(
            rows,
            scope=scope,
            kernel="attention scores QK^T",
            kind="matmul",
            input_shape=f"Q {shape(batch, heads, seq, head_dim)}, K {shape(batch, heads, seq, head_dim)}",
            weight_shape="-",
            output_shape=shape(batch, heads, seq, seq),
            macs=batch * heads * seq * seq * head_dim,
            bytes_read=2 * qkv_bytes,
            bytes_written=attn_matrix_bytes,
            first_vortex_target="Yes",
            notes="Computes which prior tokens each token attends to.",
        )
        add_row(
            rows,
            scope=scope,
            kernel="causal mask",
            kind="elementwise mask",
            input_shape=shape(batch, heads, seq, seq),
            weight_shape="-",
            output_shape=shape(batch, heads, seq, seq),
            macs=0,
            bytes_read=attn_matrix_bytes,
            bytes_written=attn_matrix_bytes,
            first_vortex_target="Maybe",
            notes="Prevents attention to future tokens.",
        )
        add_row(
            rows,
            scope=scope,
            kernel="softmax",
            kind="reduction",
            input_shape=shape(batch, heads, seq, seq),
            weight_shape="-",
            output_shape=shape(batch, heads, seq, seq),
            macs=0,
            bytes_read=attn_matrix_bytes,
            bytes_written=attn_matrix_bytes,
            first_vortex_target="Yes",
            notes="Exponentiate, sum, and normalize along the key-token axis.",
        )
        add_row(
            rows,
            scope=scope,
            kernel="attention value matmul",
            kind="matmul",
            input_shape=f"probs {shape(batch, heads, seq, seq)}, V {shape(batch, heads, seq, head_dim)}",
            weight_shape="-",
            output_shape=shape(batch, heads, seq, head_dim),
            macs=batch * heads * seq * seq * head_dim,
            bytes_read=attn_matrix_bytes + qkv_bytes,
            bytes_written=qkv_bytes,
            first_vortex_target="Yes",
            notes="Uses attention probabilities to mix value vectors.",
        )

        bytes_read, bytes_written = linear_bytes(batch, seq, hidden, hidden, bias=True)
        add_row(
            rows,
            scope=scope,
            kernel="attention out_proj",
            kind="linear / GEMM",
            input_shape=shape(batch, seq, hidden),
            weight_shape=shape(hidden, hidden),
            output_shape=shape(batch, seq, hidden),
            macs=batch * seq * hidden * hidden,
            bytes_read=bytes_read,
            bytes_written=bytes_written,
            first_vortex_target="Yes",
            notes="Mixes attention head output back into hidden dimension.",
        )
        add_row(
            rows,
            scope=scope,
            kernel="attention residual add",
            kind="elementwise add",
            input_shape=f"{shape(batch, seq, hidden)} + {shape(batch, seq, hidden)}",
            weight_shape="-",
            output_shape=shape(batch, seq, hidden),
            macs=0,
            bytes_read=2 * tensor_bytes(batch, seq, hidden),
            bytes_written=tensor_bytes(batch, seq, hidden),
            first_vortex_target="Yes",
            notes="Adds attention result to block input.",
        )
        add_row(
            rows,
            scope=scope,
            kernel="ln_2",
            kind="LayerNorm",
            input_shape=shape(batch, seq, hidden),
            weight_shape=f"gamma/beta {shape(hidden)}",
            output_shape=shape(batch, seq, hidden),
            macs=0,
            bytes_read=tensor_bytes(batch, seq, hidden) + 2 * tensor_bytes(hidden),
            bytes_written=tensor_bytes(batch, seq, hidden),
            first_vortex_target="Yes",
            notes="Reduction over hidden dimension before MLP.",
        )

        bytes_read, bytes_written = linear_bytes(batch, seq, hidden, mlp, bias=True)
        add_row(
            rows,
            scope=scope,
            kernel="mlp c_fc",
            kind="linear / GEMM",
            input_shape=shape(batch, seq, hidden),
            weight_shape=shape(hidden, mlp),
            output_shape=shape(batch, seq, mlp),
            macs=batch * seq * hidden * mlp,
            bytes_read=bytes_read,
            bytes_written=bytes_written,
            first_vortex_target="Yes",
            notes="MLP expansion from hidden size to intermediate size.",
        )
        add_row(
            rows,
            scope=scope,
            kernel="GELU",
            kind="elementwise activation",
            input_shape=shape(batch, seq, mlp),
            weight_shape="-",
            output_shape=shape(batch, seq, mlp),
            macs=0,
            bytes_read=tensor_bytes(batch, seq, mlp),
            bytes_written=tensor_bytes(batch, seq, mlp),
            first_vortex_target="Yes",
            notes=f"Activation function from config: {config.activation_function}.",
        )

        bytes_read, bytes_written = linear_bytes(batch, seq, mlp, hidden, bias=True)
        add_row(
            rows,
            scope=scope,
            kernel="mlp c_proj",
            kind="linear / GEMM",
            input_shape=shape(batch, seq, mlp),
            weight_shape=shape(mlp, hidden),
            output_shape=shape(batch, seq, hidden),
            macs=batch * seq * mlp * hidden,
            bytes_read=bytes_read,
            bytes_written=bytes_written,
            first_vortex_target="Yes",
            notes="MLP projection back to hidden size.",
        )
        add_row(
            rows,
            scope=scope,
            kernel="MLP residual add",
            kind="elementwise add",
            input_shape=f"{shape(batch, seq, hidden)} + {shape(batch, seq, hidden)}",
            weight_shape="-",
            output_shape=shape(batch, seq, hidden),
            macs=0,
            bytes_read=2 * tensor_bytes(batch, seq, hidden),
            bytes_written=tensor_bytes(batch, seq, hidden),
            first_vortex_target="Yes",
            notes="Adds MLP output to attention residual stream.",
        )

    add_row(
        rows,
        scope="output",
        kernel="final ln_f",
        kind="LayerNorm",
        input_shape=shape(batch, seq, hidden),
        weight_shape=f"gamma/beta {shape(hidden)}",
        output_shape=shape(batch, seq, hidden),
        macs=0,
        bytes_read=tensor_bytes(batch, seq, hidden) + 2 * tensor_bytes(hidden),
        bytes_written=tensor_bytes(batch, seq, hidden),
        first_vortex_target="Yes",
        notes="Final normalization before vocabulary projection.",
    )

    bytes_read, bytes_written = linear_bytes(batch, seq, hidden, vocab, bias=False)
    add_row(
        rows,
        scope="output",
        kernel="lm_head",
        kind="linear / GEMM",
        input_shape=shape(batch, seq, hidden),
        weight_shape=shape(hidden, vocab),
        output_shape=shape(batch, seq, vocab),
        macs=batch * seq * hidden * vocab,
        bytes_read=bytes_read,
        bytes_written=bytes_written,
        first_vortex_target="Later",
        notes="Large vocab projection. Weight is tied with token embeddings in this model.",
    )
    add_row(
        rows,
        scope="output",
        kernel="greedy argmax",
        kind="CPU sampling",
        input_shape=shape(batch, vocab),
        weight_shape="-",
        output_shape=shape(batch),
        macs=0,
        bytes_read=tensor_bytes(batch, vocab),
        bytes_written=tensor_bytes(batch, bytes_per_element=INT64_BYTES),
        first_vortex_target="No",
        notes="Sampling/selection should stay on CPU initially.",
    )

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "order",
                "scope",
                "kernel",
                "kind",
                "input_shape",
                "weight_shape",
                "output_shape",
                "macs",
                "bytes_read",
                "bytes_written",
                "arithmetic_intensity_macs_per_byte",
                "first_vortex_target",
                "notes",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "order": row.order,
                    "scope": row.scope,
                    "kernel": row.kernel,
                    "kind": row.kind,
                    "input_shape": row.input_shape,
                    "weight_shape": row.weight_shape,
                    "output_shape": row.output_shape,
                    "macs": row.macs,
                    "bytes_read": row.bytes_read,
                    "bytes_written": row.bytes_written,
                    "arithmetic_intensity_macs_per_byte": row.arithmetic_intensity,
                    "first_vortex_target": row.first_vortex_target,
                    "notes": row.notes,
                }
            )

    total_macs = sum(row.macs for row in rows)
    total_bytes = sum(row.bytes_read + row.bytes_written for row in rows)
    matmul_macs = sum(row.macs for row in rows if "matmul" in row.kind or "GEMM" in row.kind)
    lm_head_macs = sum(row.macs for row in rows if row.kernel == "lm_head")

    doc_lines = [
        "# TinyStories-1M Kernel Breakdown",
        "",
        "## Scope",
        "",
        f"- Prompt: `{PROMPT}`",
        f"- Input token shape: `{shape(batch, seq)}`",
        f"- Layers: `{layers}`",
        f"- Hidden size: `{hidden}`",
        f"- Attention heads: `{heads}`",
        f"- Head dimension: `{head_dim}`",
        f"- MLP intermediate size: `{mlp}`",
        f"- Vocabulary size: `{vocab}`",
        "",
        "The counts below describe one prefill forward pass for the prompt. They are rough static estimates for learning and architecture planning, not measured runtime.",
        "",
        "## Summary",
        "",
        f"- Kernel rows: `{len(rows)}`",
        f"- Estimated MACs: `{total_macs:,}`",
        f"- Estimated bytes moved: `{total_bytes:,}`",
        f"- Estimated overall arithmetic intensity: `{total_macs / total_bytes:.4f}` MAC/byte",
        f"- Estimated matmul/linear MACs: `{matmul_macs:,}`",
        f"- Estimated LM head MACs: `{lm_head_macs:,}`",
        "",
        "## Step-by-Step Forward Pass",
        "",
        "1. Token embedding lookup converts token IDs into hidden vectors.",
        "2. Position embedding lookup produces one position vector per token.",
        "3. The embedding vectors are added to form the initial residual stream.",
        "4. Each transformer block runs LayerNorm, attention, residual add, LayerNorm, MLP, and residual add.",
        "5. Attention uses Q/K/V projections, QK^T scores, causal masking, softmax, value mixing, and an output projection.",
        "6. The MLP expands hidden vectors, applies GELU, then projects back to hidden size.",
        "7. Final LayerNorm prepares the hidden vectors for output.",
        "8. The LM head projects hidden vectors to vocabulary logits.",
        "9. Greedy argmax picks the next token on CPU for now.",
        "",
        "## Kernel Table",
        "",
        "| # | Scope | Kernel | Type | Input | Weight | Output | MACs | Bytes | AI | Vortex target? |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]

    for row in rows:
        doc_lines.append(
            f"| {row.order} | {row.scope} | {row.kernel} | {row.kind} | "
            f"`{row.input_shape}` | `{row.weight_shape}` | `{row.output_shape}` | "
            f"`{row.macs:,}` | `{row.bytes_read + row.bytes_written:,}` | "
            f"`{row.arithmetic_intensity}` | {row.first_vortex_target} |"
        )

    doc_lines.extend(
        [
            "",
            "## First Kernel Priorities",
            "",
            "A practical first porting order is:",
            "",
            "1. Elementwise add or GELU, because correctness is easy to check.",
            "2. LayerNorm, because it introduces reductions over hidden size.",
            "3. Small linear projection, such as Q projection.",
            "4. Attention score matmul and attention-value matmul.",
            "5. MLP projections.",
            "6. LM head later, because the vocabulary projection is large and may need special handling.",
        ]
    )

    DOCS_PATH.write_text("\n".join(doc_lines) + "\n")
    print(f"Wrote {CSV_PATH}")
    print(f"Wrote {DOCS_PATH}")
    print(f"Kernel rows: {len(rows)}")
    print(f"Estimated MACs: {total_macs:,}")


if __name__ == "__main__":
    main()
