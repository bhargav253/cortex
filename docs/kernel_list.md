# TinyStories-1M Kernel Breakdown

## Scope

- Prompt: `Once upon a time`
- Input token shape: `1x4`
- Layers: `8`
- Hidden size: `64`
- Attention heads: `16`
- Head dimension: `4`
- MLP intermediate size: `256`
- Vocabulary size: `50257`

The counts below describe one prefill forward pass for the prompt. They are rough static estimates for learning and architecture planning, not measured runtime.

## Summary

- Kernel rows: `126`
- Estimated MACs: `14,455,040`
- Estimated bytes moved: `15,851,932`
- Estimated overall arithmetic intensity: `0.9119` MAC/byte
- Estimated matmul/linear MACs: `14,455,040`
- Estimated LM head MACs: `12,865,792`

## Step-by-Step Forward Pass

1. Token embedding lookup converts token IDs into hidden vectors.
2. Position embedding lookup produces one position vector per token.
3. The embedding vectors are added to form the initial residual stream.
4. Each transformer block runs LayerNorm, attention, residual add, LayerNorm, MLP, and residual add.
5. Attention uses Q/K/V projections, QK^T scores, causal masking, softmax, value mixing, and an output projection.
6. The MLP expands hidden vectors, applies GELU, then projects back to hidden size.
7. Final LayerNorm prepares the hidden vectors for output.
8. The LM head projects hidden vectors to vocabulary logits.
9. Greedy argmax picks the next token on CPU for now.

## Kernel Table

| # | Scope | Kernel | Type | Input | Weight | Output | MACs | Bytes | AI | Vortex target? |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | input | token embedding lookup | embedding lookup | `1x4` | `50257x64` | `1x4x64` | `0` | `2,080` | `0.0000` | No |
| 2 | input | position embedding lookup | embedding lookup | `1x4` | `2048x64` | `1x4x64` | `0` | `2,080` | `0.0000` | No |
| 3 | input | embedding residual add | elementwise add | `1x4x64 + 1x4x64` | `-` | `1x4x64` | `0` | `3,072` | `0.0000` | Yes |
| 4 | block 0 | ln_1 | LayerNorm | `1x4x64` | `gamma/beta 64` | `1x4x64` | `0` | `2,560` | `0.0000` | Yes |
| 5 | block 0 | q_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,432` | `0.8889` | Yes |
| 6 | block 0 | k_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,432` | `0.8889` | Yes |
| 7 | block 0 | v_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,432` | `0.8889` | Yes |
| 8 | block 0 | attention scores QK^T | matmul | `Q 1x16x4x4, K 1x16x4x4` | `-` | `1x16x4x4` | `1,024` | `3,072` | `0.3333` | Yes |
| 9 | block 0 | causal mask | elementwise mask | `1x16x4x4` | `-` | `1x16x4x4` | `0` | `2,048` | `0.0000` | Maybe |
| 10 | block 0 | softmax | reduction | `1x16x4x4` | `-` | `1x16x4x4` | `0` | `2,048` | `0.0000` | Yes |
| 11 | block 0 | attention value matmul | matmul | `probs 1x16x4x4, V 1x16x4x4` | `-` | `1x16x4x4` | `1,024` | `3,072` | `0.3333` | Yes |
| 12 | block 0 | attention out_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,688` | `0.8767` | Yes |
| 13 | block 0 | attention residual add | elementwise add | `1x4x64 + 1x4x64` | `-` | `1x4x64` | `0` | `3,072` | `0.0000` | Yes |
| 14 | block 0 | ln_2 | LayerNorm | `1x4x64` | `gamma/beta 64` | `1x4x64` | `0` | `2,560` | `0.0000` | Yes |
| 15 | block 0 | mlp c_fc | linear / GEMM | `1x4x64` | `64x256` | `1x4x256` | `65,536` | `71,680` | `0.9143` | Yes |
| 16 | block 0 | GELU | elementwise activation | `1x4x256` | `-` | `1x4x256` | `0` | `8,192` | `0.0000` | Yes |
| 17 | block 0 | mlp c_proj | linear / GEMM | `1x4x256` | `256x64` | `1x4x64` | `65,536` | `70,912` | `0.9242` | Yes |
| 18 | block 0 | MLP residual add | elementwise add | `1x4x64 + 1x4x64` | `-` | `1x4x64` | `0` | `3,072` | `0.0000` | Yes |
| 19 | block 1 | ln_1 | LayerNorm | `1x4x64` | `gamma/beta 64` | `1x4x64` | `0` | `2,560` | `0.0000` | Yes |
| 20 | block 1 | q_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,432` | `0.8889` | Yes |
| 21 | block 1 | k_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,432` | `0.8889` | Yes |
| 22 | block 1 | v_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,432` | `0.8889` | Yes |
| 23 | block 1 | attention scores QK^T | matmul | `Q 1x16x4x4, K 1x16x4x4` | `-` | `1x16x4x4` | `1,024` | `3,072` | `0.3333` | Yes |
| 24 | block 1 | causal mask | elementwise mask | `1x16x4x4` | `-` | `1x16x4x4` | `0` | `2,048` | `0.0000` | Maybe |
| 25 | block 1 | softmax | reduction | `1x16x4x4` | `-` | `1x16x4x4` | `0` | `2,048` | `0.0000` | Yes |
| 26 | block 1 | attention value matmul | matmul | `probs 1x16x4x4, V 1x16x4x4` | `-` | `1x16x4x4` | `1,024` | `3,072` | `0.3333` | Yes |
| 27 | block 1 | attention out_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,688` | `0.8767` | Yes |
| 28 | block 1 | attention residual add | elementwise add | `1x4x64 + 1x4x64` | `-` | `1x4x64` | `0` | `3,072` | `0.0000` | Yes |
| 29 | block 1 | ln_2 | LayerNorm | `1x4x64` | `gamma/beta 64` | `1x4x64` | `0` | `2,560` | `0.0000` | Yes |
| 30 | block 1 | mlp c_fc | linear / GEMM | `1x4x64` | `64x256` | `1x4x256` | `65,536` | `71,680` | `0.9143` | Yes |
| 31 | block 1 | GELU | elementwise activation | `1x4x256` | `-` | `1x4x256` | `0` | `8,192` | `0.0000` | Yes |
| 32 | block 1 | mlp c_proj | linear / GEMM | `1x4x256` | `256x64` | `1x4x64` | `65,536` | `70,912` | `0.9242` | Yes |
| 33 | block 1 | MLP residual add | elementwise add | `1x4x64 + 1x4x64` | `-` | `1x4x64` | `0` | `3,072` | `0.0000` | Yes |
| 34 | block 2 | ln_1 | LayerNorm | `1x4x64` | `gamma/beta 64` | `1x4x64` | `0` | `2,560` | `0.0000` | Yes |
| 35 | block 2 | q_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,432` | `0.8889` | Yes |
| 36 | block 2 | k_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,432` | `0.8889` | Yes |
| 37 | block 2 | v_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,432` | `0.8889` | Yes |
| 38 | block 2 | attention scores QK^T | matmul | `Q 1x16x4x4, K 1x16x4x4` | `-` | `1x16x4x4` | `1,024` | `3,072` | `0.3333` | Yes |
| 39 | block 2 | causal mask | elementwise mask | `1x16x4x4` | `-` | `1x16x4x4` | `0` | `2,048` | `0.0000` | Maybe |
| 40 | block 2 | softmax | reduction | `1x16x4x4` | `-` | `1x16x4x4` | `0` | `2,048` | `0.0000` | Yes |
| 41 | block 2 | attention value matmul | matmul | `probs 1x16x4x4, V 1x16x4x4` | `-` | `1x16x4x4` | `1,024` | `3,072` | `0.3333` | Yes |
| 42 | block 2 | attention out_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,688` | `0.8767` | Yes |
| 43 | block 2 | attention residual add | elementwise add | `1x4x64 + 1x4x64` | `-` | `1x4x64` | `0` | `3,072` | `0.0000` | Yes |
| 44 | block 2 | ln_2 | LayerNorm | `1x4x64` | `gamma/beta 64` | `1x4x64` | `0` | `2,560` | `0.0000` | Yes |
| 45 | block 2 | mlp c_fc | linear / GEMM | `1x4x64` | `64x256` | `1x4x256` | `65,536` | `71,680` | `0.9143` | Yes |
| 46 | block 2 | GELU | elementwise activation | `1x4x256` | `-` | `1x4x256` | `0` | `8,192` | `0.0000` | Yes |
| 47 | block 2 | mlp c_proj | linear / GEMM | `1x4x256` | `256x64` | `1x4x64` | `65,536` | `70,912` | `0.9242` | Yes |
| 48 | block 2 | MLP residual add | elementwise add | `1x4x64 + 1x4x64` | `-` | `1x4x64` | `0` | `3,072` | `0.0000` | Yes |
| 49 | block 3 | ln_1 | LayerNorm | `1x4x64` | `gamma/beta 64` | `1x4x64` | `0` | `2,560` | `0.0000` | Yes |
| 50 | block 3 | q_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,432` | `0.8889` | Yes |
| 51 | block 3 | k_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,432` | `0.8889` | Yes |
| 52 | block 3 | v_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,432` | `0.8889` | Yes |
| 53 | block 3 | attention scores QK^T | matmul | `Q 1x16x4x4, K 1x16x4x4` | `-` | `1x16x4x4` | `1,024` | `3,072` | `0.3333` | Yes |
| 54 | block 3 | causal mask | elementwise mask | `1x16x4x4` | `-` | `1x16x4x4` | `0` | `2,048` | `0.0000` | Maybe |
| 55 | block 3 | softmax | reduction | `1x16x4x4` | `-` | `1x16x4x4` | `0` | `2,048` | `0.0000` | Yes |
| 56 | block 3 | attention value matmul | matmul | `probs 1x16x4x4, V 1x16x4x4` | `-` | `1x16x4x4` | `1,024` | `3,072` | `0.3333` | Yes |
| 57 | block 3 | attention out_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,688` | `0.8767` | Yes |
| 58 | block 3 | attention residual add | elementwise add | `1x4x64 + 1x4x64` | `-` | `1x4x64` | `0` | `3,072` | `0.0000` | Yes |
| 59 | block 3 | ln_2 | LayerNorm | `1x4x64` | `gamma/beta 64` | `1x4x64` | `0` | `2,560` | `0.0000` | Yes |
| 60 | block 3 | mlp c_fc | linear / GEMM | `1x4x64` | `64x256` | `1x4x256` | `65,536` | `71,680` | `0.9143` | Yes |
| 61 | block 3 | GELU | elementwise activation | `1x4x256` | `-` | `1x4x256` | `0` | `8,192` | `0.0000` | Yes |
| 62 | block 3 | mlp c_proj | linear / GEMM | `1x4x256` | `256x64` | `1x4x64` | `65,536` | `70,912` | `0.9242` | Yes |
| 63 | block 3 | MLP residual add | elementwise add | `1x4x64 + 1x4x64` | `-` | `1x4x64` | `0` | `3,072` | `0.0000` | Yes |
| 64 | block 4 | ln_1 | LayerNorm | `1x4x64` | `gamma/beta 64` | `1x4x64` | `0` | `2,560` | `0.0000` | Yes |
| 65 | block 4 | q_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,432` | `0.8889` | Yes |
| 66 | block 4 | k_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,432` | `0.8889` | Yes |
| 67 | block 4 | v_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,432` | `0.8889` | Yes |
| 68 | block 4 | attention scores QK^T | matmul | `Q 1x16x4x4, K 1x16x4x4` | `-` | `1x16x4x4` | `1,024` | `3,072` | `0.3333` | Yes |
| 69 | block 4 | causal mask | elementwise mask | `1x16x4x4` | `-` | `1x16x4x4` | `0` | `2,048` | `0.0000` | Maybe |
| 70 | block 4 | softmax | reduction | `1x16x4x4` | `-` | `1x16x4x4` | `0` | `2,048` | `0.0000` | Yes |
| 71 | block 4 | attention value matmul | matmul | `probs 1x16x4x4, V 1x16x4x4` | `-` | `1x16x4x4` | `1,024` | `3,072` | `0.3333` | Yes |
| 72 | block 4 | attention out_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,688` | `0.8767` | Yes |
| 73 | block 4 | attention residual add | elementwise add | `1x4x64 + 1x4x64` | `-` | `1x4x64` | `0` | `3,072` | `0.0000` | Yes |
| 74 | block 4 | ln_2 | LayerNorm | `1x4x64` | `gamma/beta 64` | `1x4x64` | `0` | `2,560` | `0.0000` | Yes |
| 75 | block 4 | mlp c_fc | linear / GEMM | `1x4x64` | `64x256` | `1x4x256` | `65,536` | `71,680` | `0.9143` | Yes |
| 76 | block 4 | GELU | elementwise activation | `1x4x256` | `-` | `1x4x256` | `0` | `8,192` | `0.0000` | Yes |
| 77 | block 4 | mlp c_proj | linear / GEMM | `1x4x256` | `256x64` | `1x4x64` | `65,536` | `70,912` | `0.9242` | Yes |
| 78 | block 4 | MLP residual add | elementwise add | `1x4x64 + 1x4x64` | `-` | `1x4x64` | `0` | `3,072` | `0.0000` | Yes |
| 79 | block 5 | ln_1 | LayerNorm | `1x4x64` | `gamma/beta 64` | `1x4x64` | `0` | `2,560` | `0.0000` | Yes |
| 80 | block 5 | q_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,432` | `0.8889` | Yes |
| 81 | block 5 | k_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,432` | `0.8889` | Yes |
| 82 | block 5 | v_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,432` | `0.8889` | Yes |
| 83 | block 5 | attention scores QK^T | matmul | `Q 1x16x4x4, K 1x16x4x4` | `-` | `1x16x4x4` | `1,024` | `3,072` | `0.3333` | Yes |
| 84 | block 5 | causal mask | elementwise mask | `1x16x4x4` | `-` | `1x16x4x4` | `0` | `2,048` | `0.0000` | Maybe |
| 85 | block 5 | softmax | reduction | `1x16x4x4` | `-` | `1x16x4x4` | `0` | `2,048` | `0.0000` | Yes |
| 86 | block 5 | attention value matmul | matmul | `probs 1x16x4x4, V 1x16x4x4` | `-` | `1x16x4x4` | `1,024` | `3,072` | `0.3333` | Yes |
| 87 | block 5 | attention out_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,688` | `0.8767` | Yes |
| 88 | block 5 | attention residual add | elementwise add | `1x4x64 + 1x4x64` | `-` | `1x4x64` | `0` | `3,072` | `0.0000` | Yes |
| 89 | block 5 | ln_2 | LayerNorm | `1x4x64` | `gamma/beta 64` | `1x4x64` | `0` | `2,560` | `0.0000` | Yes |
| 90 | block 5 | mlp c_fc | linear / GEMM | `1x4x64` | `64x256` | `1x4x256` | `65,536` | `71,680` | `0.9143` | Yes |
| 91 | block 5 | GELU | elementwise activation | `1x4x256` | `-` | `1x4x256` | `0` | `8,192` | `0.0000` | Yes |
| 92 | block 5 | mlp c_proj | linear / GEMM | `1x4x256` | `256x64` | `1x4x64` | `65,536` | `70,912` | `0.9242` | Yes |
| 93 | block 5 | MLP residual add | elementwise add | `1x4x64 + 1x4x64` | `-` | `1x4x64` | `0` | `3,072` | `0.0000` | Yes |
| 94 | block 6 | ln_1 | LayerNorm | `1x4x64` | `gamma/beta 64` | `1x4x64` | `0` | `2,560` | `0.0000` | Yes |
| 95 | block 6 | q_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,432` | `0.8889` | Yes |
| 96 | block 6 | k_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,432` | `0.8889` | Yes |
| 97 | block 6 | v_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,432` | `0.8889` | Yes |
| 98 | block 6 | attention scores QK^T | matmul | `Q 1x16x4x4, K 1x16x4x4` | `-` | `1x16x4x4` | `1,024` | `3,072` | `0.3333` | Yes |
| 99 | block 6 | causal mask | elementwise mask | `1x16x4x4` | `-` | `1x16x4x4` | `0` | `2,048` | `0.0000` | Maybe |
| 100 | block 6 | softmax | reduction | `1x16x4x4` | `-` | `1x16x4x4` | `0` | `2,048` | `0.0000` | Yes |
| 101 | block 6 | attention value matmul | matmul | `probs 1x16x4x4, V 1x16x4x4` | `-` | `1x16x4x4` | `1,024` | `3,072` | `0.3333` | Yes |
| 102 | block 6 | attention out_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,688` | `0.8767` | Yes |
| 103 | block 6 | attention residual add | elementwise add | `1x4x64 + 1x4x64` | `-` | `1x4x64` | `0` | `3,072` | `0.0000` | Yes |
| 104 | block 6 | ln_2 | LayerNorm | `1x4x64` | `gamma/beta 64` | `1x4x64` | `0` | `2,560` | `0.0000` | Yes |
| 105 | block 6 | mlp c_fc | linear / GEMM | `1x4x64` | `64x256` | `1x4x256` | `65,536` | `71,680` | `0.9143` | Yes |
| 106 | block 6 | GELU | elementwise activation | `1x4x256` | `-` | `1x4x256` | `0` | `8,192` | `0.0000` | Yes |
| 107 | block 6 | mlp c_proj | linear / GEMM | `1x4x256` | `256x64` | `1x4x64` | `65,536` | `70,912` | `0.9242` | Yes |
| 108 | block 6 | MLP residual add | elementwise add | `1x4x64 + 1x4x64` | `-` | `1x4x64` | `0` | `3,072` | `0.0000` | Yes |
| 109 | block 7 | ln_1 | LayerNorm | `1x4x64` | `gamma/beta 64` | `1x4x64` | `0` | `2,560` | `0.0000` | Yes |
| 110 | block 7 | q_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,432` | `0.8889` | Yes |
| 111 | block 7 | k_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,432` | `0.8889` | Yes |
| 112 | block 7 | v_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,432` | `0.8889` | Yes |
| 113 | block 7 | attention scores QK^T | matmul | `Q 1x16x4x4, K 1x16x4x4` | `-` | `1x16x4x4` | `1,024` | `3,072` | `0.3333` | Yes |
| 114 | block 7 | causal mask | elementwise mask | `1x16x4x4` | `-` | `1x16x4x4` | `0` | `2,048` | `0.0000` | Maybe |
| 115 | block 7 | softmax | reduction | `1x16x4x4` | `-` | `1x16x4x4` | `0` | `2,048` | `0.0000` | Yes |
| 116 | block 7 | attention value matmul | matmul | `probs 1x16x4x4, V 1x16x4x4` | `-` | `1x16x4x4` | `1,024` | `3,072` | `0.3333` | Yes |
| 117 | block 7 | attention out_proj | linear / GEMM | `1x4x64` | `64x64` | `1x4x64` | `16,384` | `18,688` | `0.8767` | Yes |
| 118 | block 7 | attention residual add | elementwise add | `1x4x64 + 1x4x64` | `-` | `1x4x64` | `0` | `3,072` | `0.0000` | Yes |
| 119 | block 7 | ln_2 | LayerNorm | `1x4x64` | `gamma/beta 64` | `1x4x64` | `0` | `2,560` | `0.0000` | Yes |
| 120 | block 7 | mlp c_fc | linear / GEMM | `1x4x64` | `64x256` | `1x4x256` | `65,536` | `71,680` | `0.9143` | Yes |
| 121 | block 7 | GELU | elementwise activation | `1x4x256` | `-` | `1x4x256` | `0` | `8,192` | `0.0000` | Yes |
| 122 | block 7 | mlp c_proj | linear / GEMM | `1x4x256` | `256x64` | `1x4x64` | `65,536` | `70,912` | `0.9242` | Yes |
| 123 | block 7 | MLP residual add | elementwise add | `1x4x64 + 1x4x64` | `-` | `1x4x64` | `0` | `3,072` | `0.0000` | Yes |
| 124 | output | final ln_f | LayerNorm | `1x4x64` | `gamma/beta 64` | `1x4x64` | `0` | `2,560` | `0.0000` | Yes |
| 125 | output | lm_head | linear / GEMM | `1x4x64` | `64x50257` | `1x4x50257` | `12,865,792` | `13,670,928` | `0.9411` | Later |
| 126 | output | greedy argmax | CPU sampling | `1x50257` | `-` | `1` | `0` | `201,036` | `0.0000` | No |

## First Kernel Priorities

A practical first porting order is:

1. Elementwise add or GELU, because correctness is easy to check.
2. LayerNorm, because it introduces reductions over hidden size.
3. Small linear projection, such as Q projection.
4. Attention score matmul and attention-value matmul.
5. MLP projections.
6. LM head later, because the vocabulary projection is large and may need special handling.
