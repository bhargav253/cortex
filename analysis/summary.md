# Phase 1F MAC and Memory Traffic Summary

## Scope

- Prompt: `Once upon a time`
- Prompt tokens: `4`
- Decode tokens modeled: `1`
- Cache tokens after decode: `5`
- Layers: `8`
- Hidden size: `64`
- Attention heads: `16`
- Head dimension: `4`
- MLP intermediate size: `256`
- Vocabulary size: `50257`

The counts are static FP32 tensor-traffic estimates for architecture planning. They are not measured runtime counters and do not model cache hierarchy, kernel fusion, vectorization, or NumPy allocation behavior.

## Phase Totals

| Phase | Kernel rows | MACs | Total bytes | Weight read | Activation read | Activation written | KV read | KV written | Temp bytes | AI MAC/byte |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prefill | `134` | `14,455,040` | `15,901,084` | `14,461,696` | `426,372` | `980,248` | `0` | `16,384` | `16,384` | `0.909060` |
| decode | `134` | `3,614,784` | `14,991,264` | `14,460,160` | `254,804` | `246,604` | `20,480` | `4,096` | `5,120` | `0.241126` |
| combined | `268` | `18,069,824` | `30,892,348` | `28,921,856` | `681,176` | `1,226,852` | `20,480` | `20,480` | `21,504` | `0.584929` |

## Decode KV-Cache Shape

For one decoded token after the 4-token prompt, each layer writes new K/V and attends over five K/V positions:

```text
new Q:        1 x 16 x 1 x 4
new K/V:      1 x 16 x 1 x 4
cached K/V:   1 x 16 x 5 x 4
QK^T scores:  1 x 16 x 1 x 5
```

The decode attention matmuls are small in MACs for this prompt, but they explicitly read cached K/V. That is the traffic Phase 1E introduced and Phase 1F now accounts for.

## Top MAC Kernels

| Phase | Scope | Kernel | MACs | Total bytes | AI MAC/byte |
|---|---|---|---:|---:|---:|
| prefill | output | lm_head | `12,865,792` | `13,670,928` | `0.941106` |
| decode | output | lm_head | `3,216,448` | `13,067,076` | `0.246149` |
| prefill | block 0 | mlp c_fc | `65,536` | `71,680` | `0.914286` |
| prefill | block 0 | mlp c_proj | `65,536` | `70,912` | `0.924188` |
| prefill | block 1 | mlp c_fc | `65,536` | `71,680` | `0.914286` |
| prefill | block 1 | mlp c_proj | `65,536` | `70,912` | `0.924188` |
| prefill | block 2 | mlp c_fc | `65,536` | `71,680` | `0.914286` |
| prefill | block 2 | mlp c_proj | `65,536` | `70,912` | `0.924188` |

## Top Traffic Kernels

| Phase | Scope | Kernel | MACs | Total bytes | AI MAC/byte |
|---|---|---|---:|---:|---:|
| prefill | output | lm_head | `12,865,792` | `13,670,928` | `0.941106` |
| decode | output | lm_head | `3,216,448` | `13,067,076` | `0.246149` |
| prefill | output | greedy argmax | `0` | `201,036` | `0.000000` |
| decode | output | greedy argmax | `0` | `201,036` | `0.000000` |
| prefill | block 0 | mlp c_fc | `65,536` | `71,680` | `0.914286` |
| prefill | block 1 | mlp c_fc | `65,536` | `71,680` | `0.914286` |
| prefill | block 2 | mlp c_fc | `65,536` | `71,680` | `0.914286` |
| prefill | block 3 | mlp c_fc | `65,536` | `71,680` | `0.914286` |

## Notes

- `kernel_stats.csv` is the detailed machine-readable output.
- Prefill computes the full prompt and writes prompt K/V to cache.
- Decode computes one new token, appends new K/V, and reads cached K/V.
- `lm_head` dominates this tiny 4-token prompt because vocabulary size is large relative to hidden size.
- For larger prompts, prefill attention grows with `S^2`; decode attention grows with cached sequence length.
