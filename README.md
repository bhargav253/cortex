# Cortex

Modeling-first LLM accelerator research project.

The initial focus is Phase 1: load a tiny language model, inspect its structure,
trace its tensor shapes, and break inference into kernels that can later be
ported to a Vortex-like GPGPU simulator.

## Current Scope

- PyTorch CPU reference for TinyStories-1M
- Project-local Hugging Face model download under `models/hf/`
- Shape tracing and kernel breakdown
- NumPy reference runtime after the model structure is understood

Vortex integration is intentionally deferred until Phase 2.

## Repository Layout

```text
analysis/        Scripts and generated small reports for model/kernel analysis.
docs/            Human-written and generated project notes.
export/          Future exported weights or metadata for the custom runtime.
kernels/opencl/  Future standalone kernels for simulator/GPGPU experiments.
models/          Model download, loading, and inspection utilities.
models/hf/       Ignored local Hugging Face model files.
reference/       Future PyTorch correctness/reference code.
runtime/         Future NumPy or custom inference runtime.
tests/           Unit and regression tests.
```

`plan/` is private planning material and is ignored by Git.

There is intentionally no separate `model/` directory. `models/` is plural
because it holds model-related utilities and can later contain setup paths for
more than one downloaded model.
