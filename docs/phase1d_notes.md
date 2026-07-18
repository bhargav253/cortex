# Phase 1D Notes

Phase 1D starts the NumPy reference runtime.

The goal is:

```text
PyTorch weights
  -> exported NumPy arrays
  -> custom NumPy prefill inference
  -> compare logits against PyTorch
```

This matters because Vortex will eventually run kernels, not Hugging Face or
PyTorch directly. The NumPy path proves we understand the math before moving to
simulator kernels.

## Files

```text
export/export_weights.py
reference/numpy_infer.py
reference/compare_logits.py
```

## Commands

Export weights:

```bash
.venv/bin/python export/export_weights.py
```

Run NumPy inference:

```bash
.venv/bin/python reference/numpy_infer.py
```

Compare PyTorch and NumPy logits:

```bash
.venv/bin/python reference/compare_logits.py
```

## Current Scope

This is prefill-only inference:

```text
full prompt -> logits
```

It does not implement KV cache or one-token decode yet.

For the default prompt, the NumPy path should match PyTorch closely and choose
the same greedy next token.

## Verification Results

Default prompt:

```bash
.venv/bin/python reference/compare_logits.py
```

Observed:

```text
Prompt: 'Once upon a time'
Max abs diff: 0.00004315
Mean abs diff: 0.00000349
PyTorch next token ID: 11
NumPy next token ID: 11
PyTorch next token text: ','
NumPy next token text: ','
```

Second prompt:

```bash
.venv/bin/python reference/compare_logits.py --prompt "The little cat"
```

Observed:

```text
Prompt: 'The little cat'
Max abs diff: 0.00002670
Mean abs diff: 0.00000367
PyTorch next token ID: 373
NumPy next token ID: 373
PyTorch next token text: ' was'
NumPy next token text: ' was'
```

## GPT-Neo Attention Detail

This TinyStories GPT-Neo implementation does not scale `QK^T` by
`sqrt(head_dim)` in the Hugging Face attention code. The NumPy reference follows
the exact implementation so the logits match PyTorch.
