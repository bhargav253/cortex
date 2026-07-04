# Phase 1A Notes

## What Hugging Face Provides

For this project, Hugging Face is the source of the TinyStories-1M reference
model. The downloaded model directory contains the tokenizer, model config, and
model weights.

The tokenizer converts text into integer token IDs. The model consumes token IDs
and returns logits. Logits are raw scores over the vocabulary for each token
position. For next-token generation, we inspect the final position's logits and
choose a next token.

## Local Model Policy

The model is downloaded into `models/hf/TinyStories-1M/`. That directory is
ignored by Git because it contains generated/downloaded model files and large
binary weights.

## First Smoke Test

The first correctness target is intentionally small:

```text
prompt text -> tokenizer -> token IDs -> PyTorch CPU model -> logits -> next token
```

This does not prove accelerator performance. It proves that we have a trusted
CPU reference path before building a NumPy runtime or Vortex kernels.

