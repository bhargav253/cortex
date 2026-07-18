# Phase 1E Notes

Phase 1E adds a decode-style path with KV cache to the NumPy reference.

The goal is:

```text
prefill full prompt
  -> save K/V tensors per layer
  -> decode one new token using cached K/V
  -> compare cached decode against full recompute and PyTorch
```

## Files

```text
reference/kv_cache.py
reference/decode_one_token.py
reference/numpy_infer.py
```

## Commands

Run one-token cached decode:

```bash
.venv/bin/python reference/decode_one_token.py
```

The script:

1. Tokenizes the prompt.
2. Runs NumPy prefill with KV cache enabled.
3. Chooses the first generated token greedily.
4. Runs NumPy decode for that one new token using the cache.
5. Compares cached decode with a full NumPy recompute.
6. Compares cached decode with PyTorch on the same full sequence.

## Current Scope

This is one-token decode only.

It does not yet implement:

```text
multi-token decode loop
sampling modes beyond greedy argmax
KV-cache memory traffic accounting
```

Those are natural next steps after this correctness checkpoint.

## Verification Results

Default prompt:

```bash
.venv/bin/python reference/decode_one_token.py
```

Observed:

```text
Prompt: 'Once upon a time'
Prefill chose token text: ','
Cache length after decode: 5
Cached decode logits shape: (1, 1, 50257)
Cached-vs-full NumPy max abs diff: 0.00003958
Cached-vs-full NumPy mean abs diff: 0.00000435
Cached-vs-PyTorch max abs diff: 0.00005436
Cached-vs-PyTorch mean abs diff: 0.00000478
Cached decode next token text: ' there'
PyTorch full next token text: ' there'
```

Second prompt:

```bash
.venv/bin/python reference/decode_one_token.py --prompt "The little cat"
```

Observed:

```text
Prompt: 'The little cat'
Prefill chose token text: ' was'
Cache length after decode: 4
Cached decode logits shape: (1, 1, 50257)
Cached-vs-full NumPy max abs diff: 0.00002623
Cached-vs-full NumPy mean abs diff: 0.00000416
Cached-vs-PyTorch max abs diff: 0.00003147
Cached-vs-PyTorch mean abs diff: 0.00000331
Cached decode next token text: ' very'
PyTorch full next token text: ' very'
```

## Implementation Note

The KV cache is stored per layer. During prefill, each layer must use its own
cache length when building the causal mask. Using a global cache length from
another layer gives incorrect cached-decode logits.
