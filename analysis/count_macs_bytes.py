"""Count rough MACs and memory traffic for TinyStories-1M kernels.

The estimates are static FP32 tensor-traffic counts for architecture planning.
They are not measured runtime counters, and they do not model cache hierarchy,
kernel fusion, vectorization, or NumPy allocation behavior.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
LOCAL_MODEL_DIR = ROOT / "models" / "hf" / "TinyStories-1M"
CSV_PATH = ROOT / "analysis" / "kernel_stats.csv"
SUMMARY_PATH = ROOT / "analysis" / "summary.md"
PROMPT = "Once upon a time"
FP32_BYTES = 4
INT64_BYTES = 8


@dataclass
class KernelStats:
    order: int
    phase: str
    scope: str
    kernel: str
    kind: str
    input_shape: str
    output_shape: str
    macs: int = 0
    weight_bytes_read: int = 0
    activation_bytes_read: int = 0
    activation_bytes_written: int = 0
    kv_cache_bytes_read: int = 0
    kv_cache_bytes_written: int = 0
    temp_bytes: int = 0
    notes: str = ""

    @property
    def bytes_read(self) -> int:
        return (
            self.weight_bytes_read
            + self.activation_bytes_read
            + self.kv_cache_bytes_read
        )

    @property
    def bytes_written(self) -> int:
        return self.activation_bytes_written + self.kv_cache_bytes_written

    @property
    def total_bytes(self) -> int:
        return self.bytes_read + self.bytes_written + self.temp_bytes

    @property
    def arithmetic_intensity(self) -> float:
        if self.total_bytes == 0:
            return 0.0
        return self.macs / self.total_bytes


def shape(*dims: int) -> str:
    return "x".join(str(dim) for dim in dims)


def bytes_for(*dims: int, bytes_per_element: int = FP32_BYTES) -> int:
    count = 1
    for dim in dims:
        count *= dim
    return count * bytes_per_element


def add_row(rows: list[KernelStats], **kwargs) -> None:
    rows.append(KernelStats(order=len(rows) + 1, **kwargs))


def add_linear(
    rows: list[KernelStats],
    phase: str,
    scope: str,
    kernel: str,
    batch: int,
    seq: int,
    in_dim: int,
    out_dim: int,
    bias: bool,
    notes: str,
) -> None:
    weight_bytes = bytes_for(out_dim, in_dim)
    if bias:
        weight_bytes += bytes_for(out_dim)
    add_row(
        rows,
        phase=phase,
        scope=scope,
        kernel=kernel,
        kind="linear / GEMM",
        input_shape=shape(batch, seq, in_dim),
        output_shape=shape(batch, seq, out_dim),
        macs=batch * seq * in_dim * out_dim,
        weight_bytes_read=weight_bytes,
        activation_bytes_read=bytes_for(batch, seq, in_dim),
        activation_bytes_written=bytes_for(batch, seq, out_dim),
        notes=notes,
    )


def add_layernorm(
    rows: list[KernelStats],
    phase: str,
    scope: str,
    name: str,
    batch: int,
    seq: int,
    hidden: int,
) -> None:
    add_row(
        rows,
        phase=phase,
        scope=scope,
        kernel=name,
        kind="LayerNorm",
        input_shape=shape(batch, seq, hidden),
        output_shape=shape(batch, seq, hidden),
        weight_bytes_read=2 * bytes_for(hidden),
        activation_bytes_read=bytes_for(batch, seq, hidden),
        activation_bytes_written=bytes_for(batch, seq, hidden),
        notes="Reduction over hidden dimension plus gamma/beta affine.",
    )


def add_residual(
    rows: list[KernelStats],
    phase: str,
    scope: str,
    name: str,
    batch: int,
    seq: int,
    hidden: int,
) -> None:
    add_row(
        rows,
        phase=phase,
        scope=scope,
        kernel=name,
        kind="elementwise add",
        input_shape=f"{shape(batch, seq, hidden)} + {shape(batch, seq, hidden)}",
        output_shape=shape(batch, seq, hidden),
        activation_bytes_read=2 * bytes_for(batch, seq, hidden),
        activation_bytes_written=bytes_for(batch, seq, hidden),
        notes="Residual stream add.",
    )


def add_attention_rows(
    rows: list[KernelStats],
    phase: str,
    scope: str,
    batch: int,
    query_tokens: int,
    key_tokens: int,
    heads: int,
    head_dim: int,
    cache_write_tokens: int,
) -> None:
    q_bytes = bytes_for(batch, heads, query_tokens, head_dim)
    new_kv_bytes = bytes_for(batch, heads, cache_write_tokens, head_dim)
    cached_kv_bytes = bytes_for(batch, heads, key_tokens, head_dim)
    score_bytes = bytes_for(batch, heads, query_tokens, key_tokens)
    qk_activation_read = q_bytes if phase == "decode" else q_bytes + cached_kv_bytes
    av_activation_read = score_bytes if phase == "decode" else score_bytes + cached_kv_bytes

    if cache_write_tokens:
        add_row(
            rows,
            phase=phase,
            scope=scope,
            kernel="kv cache append",
            kind="KV-cache write",
            input_shape=(
                f"K/V {shape(batch, heads, cache_write_tokens, head_dim)}"
            ),
            output_shape=f"K/V cache {shape(batch, heads, key_tokens, head_dim)}",
            activation_bytes_read=2 * new_kv_bytes,
            kv_cache_bytes_written=2 * new_kv_bytes,
            notes="Writes newly computed K/V into the per-layer cache.",
        )

    add_row(
        rows,
        phase=phase,
        scope=scope,
        kernel="attention scores QK^T",
        kind="matmul",
        input_shape=(
            f"Q {shape(batch, heads, query_tokens, head_dim)}, "
            f"K {shape(batch, heads, key_tokens, head_dim)}"
        ),
        output_shape=shape(batch, heads, query_tokens, key_tokens),
        macs=batch * heads * query_tokens * key_tokens * head_dim,
        activation_bytes_read=qk_activation_read,
        kv_cache_bytes_read=cached_kv_bytes if phase == "decode" else 0,
        activation_bytes_written=score_bytes,
        temp_bytes=score_bytes,
        notes="Compares current queries against available keys.",
    )
    add_row(
        rows,
        phase=phase,
        scope=scope,
        kernel="causal mask",
        kind="elementwise mask",
        input_shape=shape(batch, heads, query_tokens, key_tokens),
        output_shape=shape(batch, heads, query_tokens, key_tokens),
        activation_bytes_read=score_bytes,
        activation_bytes_written=score_bytes,
        notes="Masks future positions before softmax.",
    )
    add_row(
        rows,
        phase=phase,
        scope=scope,
        kernel="softmax",
        kind="reduction",
        input_shape=shape(batch, heads, query_tokens, key_tokens),
        output_shape=shape(batch, heads, query_tokens, key_tokens),
        activation_bytes_read=score_bytes,
        activation_bytes_written=score_bytes,
        temp_bytes=score_bytes,
        notes="Normalizes attention scores over key tokens.",
    )
    add_row(
        rows,
        phase=phase,
        scope=scope,
        kernel="attention value matmul",
        kind="matmul",
        input_shape=(
            f"probs {shape(batch, heads, query_tokens, key_tokens)}, "
            f"V {shape(batch, heads, key_tokens, head_dim)}"
        ),
        output_shape=shape(batch, heads, query_tokens, head_dim),
        macs=batch * heads * query_tokens * key_tokens * head_dim,
        activation_bytes_read=av_activation_read,
        kv_cache_bytes_read=cached_kv_bytes if phase == "decode" else 0,
        activation_bytes_written=q_bytes,
        notes="Mixes available value vectors using attention probabilities.",
    )


def add_transformer_block(
    rows: list[KernelStats],
    phase: str,
    layer: int,
    batch: int,
    query_tokens: int,
    key_tokens: int,
    hidden: int,
    heads: int,
    head_dim: int,
    mlp: int,
    cache_write_tokens: int,
) -> None:
    scope = f"block {layer}"
    add_layernorm(rows, phase, scope, "ln_1", batch, query_tokens, hidden)
    for proj in ("q_proj", "k_proj", "v_proj"):
        add_linear(
            rows,
            phase,
            scope,
            proj,
            batch,
            query_tokens,
            hidden,
            hidden,
            bias=False,
            notes="Attention projection for current token span.",
        )
    add_attention_rows(
        rows,
        phase,
        scope,
        batch,
        query_tokens,
        key_tokens,
        heads,
        head_dim,
        cache_write_tokens,
    )
    add_linear(
        rows,
        phase,
        scope,
        "attention out_proj",
        batch,
        query_tokens,
        hidden,
        hidden,
        bias=True,
        notes="Mixes attention heads back into hidden dimension.",
    )
    add_residual(rows, phase, scope, "attention residual add", batch, query_tokens, hidden)
    add_layernorm(rows, phase, scope, "ln_2", batch, query_tokens, hidden)
    add_linear(
        rows,
        phase,
        scope,
        "mlp c_fc",
        batch,
        query_tokens,
        hidden,
        mlp,
        bias=True,
        notes="MLP expansion.",
    )
    add_row(
        rows,
        phase=phase,
        scope=scope,
        kernel="GELU",
        kind="elementwise activation",
        input_shape=shape(batch, query_tokens, mlp),
        output_shape=shape(batch, query_tokens, mlp),
        activation_bytes_read=bytes_for(batch, query_tokens, mlp),
        activation_bytes_written=bytes_for(batch, query_tokens, mlp),
        notes="New GELU activation.",
    )
    add_linear(
        rows,
        phase,
        scope,
        "mlp c_proj",
        batch,
        query_tokens,
        mlp,
        hidden,
        bias=True,
        notes="MLP projection back to hidden size.",
    )
    add_residual(rows, phase, scope, "MLP residual add", batch, query_tokens, hidden)


def add_input_rows(
    rows: list[KernelStats],
    phase: str,
    batch: int,
    seq: int,
    hidden: int,
    vocab: int,
    context: int,
) -> None:
    add_row(
        rows,
        phase=phase,
        scope="input",
        kernel="token embedding lookup",
        kind="embedding lookup",
        input_shape=shape(batch, seq),
        output_shape=shape(batch, seq, hidden),
        weight_bytes_read=bytes_for(batch, seq, hidden),
        activation_bytes_read=bytes_for(batch, seq, bytes_per_element=INT64_BYTES),
        activation_bytes_written=bytes_for(batch, seq, hidden),
        notes=f"Indexed reads from token embedding table {shape(vocab, hidden)}.",
    )
    add_row(
        rows,
        phase=phase,
        scope="input",
        kernel="position embedding lookup",
        kind="embedding lookup",
        input_shape=shape(batch, seq),
        output_shape=shape(batch, seq, hidden),
        weight_bytes_read=bytes_for(batch, seq, hidden),
        activation_bytes_read=bytes_for(batch, seq, bytes_per_element=INT64_BYTES),
        activation_bytes_written=bytes_for(batch, seq, hidden),
        notes=f"Indexed reads from position table {shape(context, hidden)}.",
    )
    add_residual(rows, phase, "input", "embedding residual add", batch, seq, hidden)


def add_output_rows(
    rows: list[KernelStats],
    phase: str,
    batch: int,
    seq: int,
    hidden: int,
    vocab: int,
) -> None:
    add_layernorm(rows, phase, "output", "final ln_f", batch, seq, hidden)
    add_linear(
        rows,
        phase,
        "output",
        "lm_head",
        batch,
        seq,
        hidden,
        vocab,
        bias=False,
        notes="Vocabulary projection using tied token embedding weights.",
    )
    add_row(
        rows,
        phase=phase,
        scope="output",
        kernel="greedy argmax",
        kind="CPU sampling",
        input_shape=shape(batch, vocab),
        output_shape=shape(batch),
        activation_bytes_read=bytes_for(batch, vocab),
        activation_bytes_written=bytes_for(batch, bytes_per_element=INT64_BYTES),
        notes="CPU-side token selection for now.",
    )


def build_rows() -> tuple[list[KernelStats], dict[str, int]]:
    if not LOCAL_MODEL_DIR.exists():
        raise SystemExit(
            "Local model directory is missing. Run:\n"
            "  .venv/bin/python models/download_tinystories.py"
        )

    config = AutoConfig.from_pretrained(LOCAL_MODEL_DIR)
    tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_DIR)
    inputs = tokenizer(PROMPT, return_tensors="pt")

    batch, prompt_tokens = inputs["input_ids"].shape
    layers = int(config.num_layers)
    hidden = int(config.hidden_size)
    heads = int(config.num_heads)
    head_dim = hidden // heads
    vocab = int(config.vocab_size)
    context = int(config.max_position_embeddings)
    mlp = int(getattr(config, "intermediate_size", None) or 4 * hidden)

    rows: list[KernelStats] = []

    add_input_rows(rows, "prefill", batch, prompt_tokens, hidden, vocab, context)
    for layer in range(layers):
        add_transformer_block(
            rows,
            "prefill",
            layer,
            batch,
            prompt_tokens,
            prompt_tokens,
            hidden,
            heads,
            head_dim,
            mlp,
            cache_write_tokens=prompt_tokens,
        )
    add_output_rows(rows, "prefill", batch, prompt_tokens, hidden, vocab)

    decode_tokens = 1
    cache_tokens_after_decode = prompt_tokens + decode_tokens
    add_input_rows(rows, "decode", batch, decode_tokens, hidden, vocab, context)
    for layer in range(layers):
        add_transformer_block(
            rows,
            "decode",
            layer,
            batch,
            decode_tokens,
            cache_tokens_after_decode,
            hidden,
            heads,
            head_dim,
            mlp,
            cache_write_tokens=decode_tokens,
        )
    add_output_rows(rows, "decode", batch, decode_tokens, hidden, vocab)

    metadata = {
        "batch": batch,
        "prompt_tokens": prompt_tokens,
        "decode_tokens": decode_tokens,
        "cache_tokens_after_decode": cache_tokens_after_decode,
        "layers": layers,
        "hidden": hidden,
        "heads": heads,
        "head_dim": head_dim,
        "mlp": mlp,
        "vocab": vocab,
        "context": context,
    }
    return rows, metadata


def phase_totals(rows: list[KernelStats], phase: str) -> dict[str, int]:
    phase_rows = [row for row in rows if row.phase == phase]
    return {
        "rows": len(phase_rows),
        "macs": sum(row.macs for row in phase_rows),
        "weight_bytes_read": sum(row.weight_bytes_read for row in phase_rows),
        "activation_bytes_read": sum(row.activation_bytes_read for row in phase_rows),
        "activation_bytes_written": sum(
            row.activation_bytes_written for row in phase_rows
        ),
        "kv_cache_bytes_read": sum(row.kv_cache_bytes_read for row in phase_rows),
        "kv_cache_bytes_written": sum(
            row.kv_cache_bytes_written for row in phase_rows
        ),
        "temp_bytes": sum(row.temp_bytes for row in phase_rows),
        "total_bytes": sum(row.total_bytes for row in phase_rows),
    }


def write_csv(rows: list[KernelStats]) -> None:
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            lineterminator="\n",
            fieldnames=[
                "order",
                "phase",
                "scope",
                "kernel",
                "kind",
                "input_shape",
                "output_shape",
                "macs",
                "weight_bytes_read",
                "activation_bytes_read",
                "activation_bytes_written",
                "kv_cache_bytes_read",
                "kv_cache_bytes_written",
                "temp_bytes",
                "bytes_read",
                "bytes_written",
                "total_bytes",
                "arithmetic_intensity_macs_per_byte",
                "notes",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "order": row.order,
                    "phase": row.phase,
                    "scope": row.scope,
                    "kernel": row.kernel,
                    "kind": row.kind,
                    "input_shape": row.input_shape,
                    "output_shape": row.output_shape,
                    "macs": row.macs,
                    "weight_bytes_read": row.weight_bytes_read,
                    "activation_bytes_read": row.activation_bytes_read,
                    "activation_bytes_written": row.activation_bytes_written,
                    "kv_cache_bytes_read": row.kv_cache_bytes_read,
                    "kv_cache_bytes_written": row.kv_cache_bytes_written,
                    "temp_bytes": row.temp_bytes,
                    "bytes_read": row.bytes_read,
                    "bytes_written": row.bytes_written,
                    "total_bytes": row.total_bytes,
                    "arithmetic_intensity_macs_per_byte": (
                        f"{row.arithmetic_intensity:.6f}"
                    ),
                    "notes": row.notes,
                }
            )


def fmt_int(value: int) -> str:
    return f"{value:,}"


def fmt_ai(macs: int, bytes_: int) -> str:
    if bytes_ == 0:
        return "0.000000"
    return f"{macs / bytes_:.6f}"


def write_summary(rows: list[KernelStats], metadata: dict[str, int]) -> None:
    prefill = phase_totals(rows, "prefill")
    decode = phase_totals(rows, "decode")
    totals = {
        key: prefill[key] + decode[key]
        for key in prefill
        if key != "rows"
    }

    top_macs = sorted(rows, key=lambda row: row.macs, reverse=True)[:8]
    top_bytes = sorted(rows, key=lambda row: row.total_bytes, reverse=True)[:8]

    lines = [
        "# Phase 1F MAC and Memory Traffic Summary",
        "",
        "## Scope",
        "",
        f"- Prompt: `{PROMPT}`",
        f"- Prompt tokens: `{metadata['prompt_tokens']}`",
        f"- Decode tokens modeled: `{metadata['decode_tokens']}`",
        f"- Cache tokens after decode: `{metadata['cache_tokens_after_decode']}`",
        f"- Layers: `{metadata['layers']}`",
        f"- Hidden size: `{metadata['hidden']}`",
        f"- Attention heads: `{metadata['heads']}`",
        f"- Head dimension: `{metadata['head_dim']}`",
        f"- MLP intermediate size: `{metadata['mlp']}`",
        f"- Vocabulary size: `{metadata['vocab']}`",
        "",
        "The counts are static FP32 tensor-traffic estimates for architecture planning. They are not measured runtime counters and do not model cache hierarchy, kernel fusion, vectorization, or NumPy allocation behavior.",
        "",
        "## Phase Totals",
        "",
        "| Phase | Kernel rows | MACs | Total bytes | Weight read | Activation read | Activation written | KV read | KV written | Temp bytes | AI MAC/byte |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for phase, values in (("prefill", prefill), ("decode", decode)):
        lines.append(
            f"| {phase} | `{values['rows']}` | `{fmt_int(values['macs'])}` | "
            f"`{fmt_int(values['total_bytes'])}` | "
            f"`{fmt_int(values['weight_bytes_read'])}` | "
            f"`{fmt_int(values['activation_bytes_read'])}` | "
            f"`{fmt_int(values['activation_bytes_written'])}` | "
            f"`{fmt_int(values['kv_cache_bytes_read'])}` | "
            f"`{fmt_int(values['kv_cache_bytes_written'])}` | "
            f"`{fmt_int(values['temp_bytes'])}` | "
            f"`{fmt_ai(values['macs'], values['total_bytes'])}` |"
        )

    lines.extend(
        [
            f"| combined | `{len(rows)}` | `{fmt_int(totals['macs'])}` | "
            f"`{fmt_int(totals['total_bytes'])}` | "
            f"`{fmt_int(totals['weight_bytes_read'])}` | "
            f"`{fmt_int(totals['activation_bytes_read'])}` | "
            f"`{fmt_int(totals['activation_bytes_written'])}` | "
            f"`{fmt_int(totals['kv_cache_bytes_read'])}` | "
            f"`{fmt_int(totals['kv_cache_bytes_written'])}` | "
            f"`{fmt_int(totals['temp_bytes'])}` | "
            f"`{fmt_ai(totals['macs'], totals['total_bytes'])}` |",
            "",
            "## Decode KV-Cache Shape",
            "",
            "For one decoded token after the 4-token prompt, each layer writes new K/V and attends over five K/V positions:",
            "",
            "```text",
            "new Q:        1 x 16 x 1 x 4",
            "new K/V:      1 x 16 x 1 x 4",
            "cached K/V:   1 x 16 x 5 x 4",
            "QK^T scores:  1 x 16 x 1 x 5",
            "```",
            "",
            "The decode attention matmuls are small in MACs for this prompt, but they explicitly read cached K/V. That is the traffic Phase 1E introduced and Phase 1F now accounts for.",
            "",
            "## Top MAC Kernels",
            "",
            "| Phase | Scope | Kernel | MACs | Total bytes | AI MAC/byte |",
            "|---|---|---|---:|---:|---:|",
        ]
    )

    for row in top_macs:
        lines.append(
            f"| {row.phase} | {row.scope} | {row.kernel} | "
            f"`{fmt_int(row.macs)}` | `{fmt_int(row.total_bytes)}` | "
            f"`{row.arithmetic_intensity:.6f}` |"
        )

    lines.extend(
        [
            "",
            "## Top Traffic Kernels",
            "",
            "| Phase | Scope | Kernel | MACs | Total bytes | AI MAC/byte |",
            "|---|---|---|---:|---:|---:|",
        ]
    )

    for row in top_bytes:
        lines.append(
            f"| {row.phase} | {row.scope} | {row.kernel} | "
            f"`{fmt_int(row.macs)}` | `{fmt_int(row.total_bytes)}` | "
            f"`{row.arithmetic_intensity:.6f}` |"
        )

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- `kernel_stats.csv` is the detailed machine-readable output.",
            "- Prefill computes the full prompt and writes prompt K/V to cache.",
            "- Decode computes one new token, appends new K/V, and reads cached K/V.",
            "- `lm_head` dominates this tiny 4-token prompt because vocabulary size is large relative to hidden size.",
            "- For larger prompts, prefill attention grows with `S^2`; decode attention grows with cached sequence length.",
        ]
    )

    SUMMARY_PATH.write_text("\n".join(lines) + "\n")


def main() -> None:
    rows, metadata = build_rows()
    write_csv(rows)
    write_summary(rows, metadata)

    prefill = phase_totals(rows, "prefill")
    decode = phase_totals(rows, "decode")
    print(f"Wrote {CSV_PATH}")
    print(f"Wrote {SUMMARY_PATH}")
    print(f"Rows: {len(rows)}")
    print(f"Prefill MACs: {prefill['macs']:,}")
    print(f"Prefill bytes: {prefill['total_bytes']:,}")
    print(f"Decode MACs: {decode['macs']:,}")
    print(f"Decode bytes: {decode['total_bytes']:,}")


if __name__ == "__main__":
    main()
