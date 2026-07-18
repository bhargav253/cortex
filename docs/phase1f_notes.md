# Phase 1F Notes

Phase 1F adds a static MAC and memory traffic analyzer.

The goal is:

```text
known TinyStories shapes
  -> per-kernel MAC counts
  -> per-kernel traffic estimates
  -> prefill vs decode comparison
  -> identify compute-heavy and traffic-heavy kernels
```

## Files

```text
analysis/count_macs_bytes.py
analysis/kernel_stats.csv
analysis/summary.md
```

## Command

Run the analyzer:

```bash
.venv/bin/python analysis/count_macs_bytes.py
```

The script models:

```text
prefill for the default 4-token prompt
one-token decode after that prompt
```

## Current Scope

The counts are static FP32 tensor-traffic estimates for architecture planning.
They are not measured runtime counters.

The model includes:

```text
MACs
weight bytes read
activation bytes read
activation bytes written
KV-cache bytes read
KV-cache bytes written
temporary bytes
arithmetic intensity
```

It does not yet model:

```text
hardware cache reuse
kernel fusion
vectorization
NoC traffic
memory-bank contention
NumPy allocation behavior
quantized traffic
```

## Verification Results

Observed command output:

```text
Rows: 268
Prefill MACs: 14,455,040
Prefill bytes: 15,901,084
Decode MACs: 3,614,784
Decode bytes: 14,991,264
```

The prefill MAC count matches the earlier Phase 1C kernel breakdown:

```text
14,455,040 MACs
```

The byte count is different from Phase 1C because Phase 1F separates traffic
into weight, activation, KV-cache, and temporary-byte categories.

## Key Takeaways

For this tiny 4-token prompt, `lm_head` dominates both MACs and traffic because
the vocabulary projection is large compared with the model hidden size.

Decode has fewer MACs than prefill, but it explicitly introduces KV-cache reads
and writes:

```text
new Q:        1 x 16 x 1 x 4
new K/V:      1 x 16 x 1 x 4
cached K/V:   1 x 16 x 5 x 4
QK^T scores:  1 x 16 x 1 x 5
```

For larger prompts, prefill attention grows with sequence length squared, while
decode attention grows with cached sequence length.
