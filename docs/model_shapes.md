# TinyStories-1M Model Shapes

## Source

- Local model path: `/media/poseidon/HDD2/projects/cortex/models/hf/TinyStories-1M`
- Prompt: `Once upon a time`
- Model class: `GPTNeoForCausalLM`
- Config model type: `gpt_neo`

## Key Config

- Layers: `8`
- Hidden size: `64`
- Attention heads: `16`
- Head dimension: `4`
- Vocabulary size: `50257`
- Context length: `2048`
- Activation: `gelu_new`
- LayerNorm epsilon: `1e-05`

## Smoke Test Output

- Input IDs shape: `1x4`
- Logits shape: `1x4x50257`

## Activation Shapes

These are captured from all 8 repeated transformer blocks, not only block 0.

| Module | Output shape |
|---|---:|
| `transformer.wte` | `1x4x64` |
| `transformer.wpe` | `1x4x64` |
| `transformer.h.0.ln_1` | `1x4x64` |
| `transformer.h.0.attn.attention.q_proj` | `1x4x64` |
| `transformer.h.0.attn.attention.k_proj` | `1x4x64` |
| `transformer.h.0.attn.attention.v_proj` | `1x4x64` |
| `transformer.h.0.attn.attention.out_proj` | `1x4x64` |
| `transformer.h.0.ln_2` | `1x4x64` |
| `transformer.h.0.mlp.c_fc` | `1x4x256` |
| `transformer.h.0.mlp.act` | `1x4x256` |
| `transformer.h.0.mlp.c_proj` | `1x4x64` |
| `transformer.h.1.ln_1` | `1x4x64` |
| `transformer.h.1.attn.attention.q_proj` | `1x4x64` |
| `transformer.h.1.attn.attention.k_proj` | `1x4x64` |
| `transformer.h.1.attn.attention.v_proj` | `1x4x64` |
| `transformer.h.1.attn.attention.out_proj` | `1x4x64` |
| `transformer.h.1.ln_2` | `1x4x64` |
| `transformer.h.1.mlp.c_fc` | `1x4x256` |
| `transformer.h.1.mlp.act` | `1x4x256` |
| `transformer.h.1.mlp.c_proj` | `1x4x64` |
| `transformer.h.2.ln_1` | `1x4x64` |
| `transformer.h.2.attn.attention.q_proj` | `1x4x64` |
| `transformer.h.2.attn.attention.k_proj` | `1x4x64` |
| `transformer.h.2.attn.attention.v_proj` | `1x4x64` |
| `transformer.h.2.attn.attention.out_proj` | `1x4x64` |
| `transformer.h.2.ln_2` | `1x4x64` |
| `transformer.h.2.mlp.c_fc` | `1x4x256` |
| `transformer.h.2.mlp.act` | `1x4x256` |
| `transformer.h.2.mlp.c_proj` | `1x4x64` |
| `transformer.h.3.ln_1` | `1x4x64` |
| `transformer.h.3.attn.attention.q_proj` | `1x4x64` |
| `transformer.h.3.attn.attention.k_proj` | `1x4x64` |
| `transformer.h.3.attn.attention.v_proj` | `1x4x64` |
| `transformer.h.3.attn.attention.out_proj` | `1x4x64` |
| `transformer.h.3.ln_2` | `1x4x64` |
| `transformer.h.3.mlp.c_fc` | `1x4x256` |
| `transformer.h.3.mlp.act` | `1x4x256` |
| `transformer.h.3.mlp.c_proj` | `1x4x64` |
| `transformer.h.4.ln_1` | `1x4x64` |
| `transformer.h.4.attn.attention.q_proj` | `1x4x64` |
| `transformer.h.4.attn.attention.k_proj` | `1x4x64` |
| `transformer.h.4.attn.attention.v_proj` | `1x4x64` |
| `transformer.h.4.attn.attention.out_proj` | `1x4x64` |
| `transformer.h.4.ln_2` | `1x4x64` |
| `transformer.h.4.mlp.c_fc` | `1x4x256` |
| `transformer.h.4.mlp.act` | `1x4x256` |
| `transformer.h.4.mlp.c_proj` | `1x4x64` |
| `transformer.h.5.ln_1` | `1x4x64` |
| `transformer.h.5.attn.attention.q_proj` | `1x4x64` |
| `transformer.h.5.attn.attention.k_proj` | `1x4x64` |
| `transformer.h.5.attn.attention.v_proj` | `1x4x64` |
| `transformer.h.5.attn.attention.out_proj` | `1x4x64` |
| `transformer.h.5.ln_2` | `1x4x64` |
| `transformer.h.5.mlp.c_fc` | `1x4x256` |
| `transformer.h.5.mlp.act` | `1x4x256` |
| `transformer.h.5.mlp.c_proj` | `1x4x64` |
| `transformer.h.6.ln_1` | `1x4x64` |
| `transformer.h.6.attn.attention.q_proj` | `1x4x64` |
| `transformer.h.6.attn.attention.k_proj` | `1x4x64` |
| `transformer.h.6.attn.attention.v_proj` | `1x4x64` |
| `transformer.h.6.attn.attention.out_proj` | `1x4x64` |
| `transformer.h.6.ln_2` | `1x4x64` |
| `transformer.h.6.mlp.c_fc` | `1x4x256` |
| `transformer.h.6.mlp.act` | `1x4x256` |
| `transformer.h.6.mlp.c_proj` | `1x4x64` |
| `transformer.h.7.ln_1` | `1x4x64` |
| `transformer.h.7.attn.attention.q_proj` | `1x4x64` |
| `transformer.h.7.attn.attention.k_proj` | `1x4x64` |
| `transformer.h.7.attn.attention.v_proj` | `1x4x64` |
| `transformer.h.7.attn.attention.out_proj` | `1x4x64` |
| `transformer.h.7.ln_2` | `1x4x64` |
| `transformer.h.7.mlp.c_fc` | `1x4x256` |
| `transformer.h.7.mlp.act` | `1x4x256` |
| `transformer.h.7.mlp.c_proj` | `1x4x64` |
| `transformer.ln_f` | `1x4x64` |
| `lm_head` | `1x4x50257` |

## Parameter Shapes

| Parameter | Shape | Elements |
|---|---:|---:|
| `transformer.wte.weight` | `50257x64` | `3216448` |
| `transformer.wpe.weight` | `2048x64` | `131072` |
| `transformer.h.0.ln_1.weight` | `64` | `64` |
| `transformer.h.0.ln_1.bias` | `64` | `64` |
| `transformer.h.0.attn.attention.k_proj.weight` | `64x64` | `4096` |
| `transformer.h.0.attn.attention.v_proj.weight` | `64x64` | `4096` |
| `transformer.h.0.attn.attention.q_proj.weight` | `64x64` | `4096` |
| `transformer.h.0.attn.attention.out_proj.weight` | `64x64` | `4096` |
| `transformer.h.0.attn.attention.out_proj.bias` | `64` | `64` |
| `transformer.h.0.ln_2.weight` | `64` | `64` |
| `transformer.h.0.ln_2.bias` | `64` | `64` |
| `transformer.h.0.mlp.c_fc.weight` | `256x64` | `16384` |
| `transformer.h.0.mlp.c_fc.bias` | `256` | `256` |
| `transformer.h.0.mlp.c_proj.weight` | `64x256` | `16384` |
| `transformer.h.0.mlp.c_proj.bias` | `64` | `64` |
| `transformer.h.1.ln_1.weight` | `64` | `64` |
| `transformer.h.1.ln_1.bias` | `64` | `64` |
| `transformer.h.1.attn.attention.k_proj.weight` | `64x64` | `4096` |
| `transformer.h.1.attn.attention.v_proj.weight` | `64x64` | `4096` |
| `transformer.h.1.attn.attention.q_proj.weight` | `64x64` | `4096` |
| `transformer.h.1.attn.attention.out_proj.weight` | `64x64` | `4096` |
| `transformer.h.1.attn.attention.out_proj.bias` | `64` | `64` |
| `transformer.h.1.ln_2.weight` | `64` | `64` |
| `transformer.h.1.ln_2.bias` | `64` | `64` |
| `transformer.h.1.mlp.c_fc.weight` | `256x64` | `16384` |
| `transformer.h.1.mlp.c_fc.bias` | `256` | `256` |
| `transformer.h.1.mlp.c_proj.weight` | `64x256` | `16384` |
| `transformer.h.1.mlp.c_proj.bias` | `64` | `64` |
| `transformer.h.2.ln_1.weight` | `64` | `64` |
| `transformer.h.2.ln_1.bias` | `64` | `64` |
| `transformer.h.2.attn.attention.k_proj.weight` | `64x64` | `4096` |
| `transformer.h.2.attn.attention.v_proj.weight` | `64x64` | `4096` |
| `transformer.h.2.attn.attention.q_proj.weight` | `64x64` | `4096` |
| `transformer.h.2.attn.attention.out_proj.weight` | `64x64` | `4096` |
| `transformer.h.2.attn.attention.out_proj.bias` | `64` | `64` |
| `transformer.h.2.ln_2.weight` | `64` | `64` |
| `transformer.h.2.ln_2.bias` | `64` | `64` |
| `transformer.h.2.mlp.c_fc.weight` | `256x64` | `16384` |
| `transformer.h.2.mlp.c_fc.bias` | `256` | `256` |
| `transformer.h.2.mlp.c_proj.weight` | `64x256` | `16384` |
| `transformer.h.2.mlp.c_proj.bias` | `64` | `64` |
| `transformer.h.3.ln_1.weight` | `64` | `64` |
| `transformer.h.3.ln_1.bias` | `64` | `64` |
| `transformer.h.3.attn.attention.k_proj.weight` | `64x64` | `4096` |
| `transformer.h.3.attn.attention.v_proj.weight` | `64x64` | `4096` |
| `transformer.h.3.attn.attention.q_proj.weight` | `64x64` | `4096` |
| `transformer.h.3.attn.attention.out_proj.weight` | `64x64` | `4096` |
| `transformer.h.3.attn.attention.out_proj.bias` | `64` | `64` |
| `transformer.h.3.ln_2.weight` | `64` | `64` |
| `transformer.h.3.ln_2.bias` | `64` | `64` |
| `transformer.h.3.mlp.c_fc.weight` | `256x64` | `16384` |
| `transformer.h.3.mlp.c_fc.bias` | `256` | `256` |
| `transformer.h.3.mlp.c_proj.weight` | `64x256` | `16384` |
| `transformer.h.3.mlp.c_proj.bias` | `64` | `64` |
| `transformer.h.4.ln_1.weight` | `64` | `64` |
| `transformer.h.4.ln_1.bias` | `64` | `64` |
| `transformer.h.4.attn.attention.k_proj.weight` | `64x64` | `4096` |
| `transformer.h.4.attn.attention.v_proj.weight` | `64x64` | `4096` |
| `transformer.h.4.attn.attention.q_proj.weight` | `64x64` | `4096` |
| `transformer.h.4.attn.attention.out_proj.weight` | `64x64` | `4096` |
| `transformer.h.4.attn.attention.out_proj.bias` | `64` | `64` |
| `transformer.h.4.ln_2.weight` | `64` | `64` |
| `transformer.h.4.ln_2.bias` | `64` | `64` |
| `transformer.h.4.mlp.c_fc.weight` | `256x64` | `16384` |
| `transformer.h.4.mlp.c_fc.bias` | `256` | `256` |
| `transformer.h.4.mlp.c_proj.weight` | `64x256` | `16384` |
| `transformer.h.4.mlp.c_proj.bias` | `64` | `64` |
| `transformer.h.5.ln_1.weight` | `64` | `64` |
| `transformer.h.5.ln_1.bias` | `64` | `64` |
| `transformer.h.5.attn.attention.k_proj.weight` | `64x64` | `4096` |
| `transformer.h.5.attn.attention.v_proj.weight` | `64x64` | `4096` |
| `transformer.h.5.attn.attention.q_proj.weight` | `64x64` | `4096` |
| `transformer.h.5.attn.attention.out_proj.weight` | `64x64` | `4096` |
| `transformer.h.5.attn.attention.out_proj.bias` | `64` | `64` |
| `transformer.h.5.ln_2.weight` | `64` | `64` |
| `transformer.h.5.ln_2.bias` | `64` | `64` |
| `transformer.h.5.mlp.c_fc.weight` | `256x64` | `16384` |
| `transformer.h.5.mlp.c_fc.bias` | `256` | `256` |
| `transformer.h.5.mlp.c_proj.weight` | `64x256` | `16384` |
| `transformer.h.5.mlp.c_proj.bias` | `64` | `64` |
| `transformer.h.6.ln_1.weight` | `64` | `64` |
| `transformer.h.6.ln_1.bias` | `64` | `64` |
| `transformer.h.6.attn.attention.k_proj.weight` | `64x64` | `4096` |
| `transformer.h.6.attn.attention.v_proj.weight` | `64x64` | `4096` |
| `transformer.h.6.attn.attention.q_proj.weight` | `64x64` | `4096` |
| `transformer.h.6.attn.attention.out_proj.weight` | `64x64` | `4096` |
| `transformer.h.6.attn.attention.out_proj.bias` | `64` | `64` |
| `transformer.h.6.ln_2.weight` | `64` | `64` |
| `transformer.h.6.ln_2.bias` | `64` | `64` |
| `transformer.h.6.mlp.c_fc.weight` | `256x64` | `16384` |
| `transformer.h.6.mlp.c_fc.bias` | `256` | `256` |
| `transformer.h.6.mlp.c_proj.weight` | `64x256` | `16384` |
| `transformer.h.6.mlp.c_proj.bias` | `64` | `64` |
| `transformer.h.7.ln_1.weight` | `64` | `64` |
| `transformer.h.7.ln_1.bias` | `64` | `64` |
| `transformer.h.7.attn.attention.k_proj.weight` | `64x64` | `4096` |
| `transformer.h.7.attn.attention.v_proj.weight` | `64x64` | `4096` |
| `transformer.h.7.attn.attention.q_proj.weight` | `64x64` | `4096` |
| `transformer.h.7.attn.attention.out_proj.weight` | `64x64` | `4096` |
| `transformer.h.7.attn.attention.out_proj.bias` | `64` | `64` |
| `transformer.h.7.ln_2.weight` | `64` | `64` |
| `transformer.h.7.ln_2.bias` | `64` | `64` |
| `transformer.h.7.mlp.c_fc.weight` | `256x64` | `16384` |
| `transformer.h.7.mlp.c_fc.bias` | `256` | `256` |
| `transformer.h.7.mlp.c_proj.weight` | `64x256` | `16384` |
| `transformer.h.7.mlp.c_proj.bias` | `64` | `64` |
| `transformer.ln_f.weight` | `64` | `64` |
| `transformer.ln_f.bias` | `64` | `64` |

## Attention Internal Shapes

Attention score tensors are not named PyTorch submodules in this Hugging Face model. The score and attention-value shapes below are derived from the captured attention probabilities and the model config.

| Layer | Tensor | Shape | Note |
|---:|---|---:|---|
| `0` | `attention scores before softmax` | `1x16x4x4` | Derived; same shape as attention probabilities. |
| `0` | `attention probabilities after softmax` | `1x16x4x4` | Captured from model output_attentions=True. |
| `0` | `attention-value matmul per head` | `1x16x4x4` | Derived from probs @ V. |
| `1` | `attention scores before softmax` | `1x16x4x4` | Derived; same shape as attention probabilities. |
| `1` | `attention probabilities after softmax` | `1x16x4x4` | Captured from model output_attentions=True. |
| `1` | `attention-value matmul per head` | `1x16x4x4` | Derived from probs @ V. |
| `2` | `attention scores before softmax` | `1x16x4x4` | Derived; same shape as attention probabilities. |
| `2` | `attention probabilities after softmax` | `1x16x4x4` | Captured from model output_attentions=True. |
| `2` | `attention-value matmul per head` | `1x16x4x4` | Derived from probs @ V. |
| `3` | `attention scores before softmax` | `1x16x4x4` | Derived; same shape as attention probabilities. |
| `3` | `attention probabilities after softmax` | `1x16x4x4` | Captured from model output_attentions=True. |
| `3` | `attention-value matmul per head` | `1x16x4x4` | Derived from probs @ V. |
| `4` | `attention scores before softmax` | `1x16x4x4` | Derived; same shape as attention probabilities. |
| `4` | `attention probabilities after softmax` | `1x16x4x4` | Captured from model output_attentions=True. |
| `4` | `attention-value matmul per head` | `1x16x4x4` | Derived from probs @ V. |
| `5` | `attention scores before softmax` | `1x16x4x4` | Derived; same shape as attention probabilities. |
| `5` | `attention probabilities after softmax` | `1x16x4x4` | Captured from model output_attentions=True. |
| `5` | `attention-value matmul per head` | `1x16x4x4` | Derived from probs @ V. |
| `6` | `attention scores before softmax` | `1x16x4x4` | Derived; same shape as attention probabilities. |
| `6` | `attention probabilities after softmax` | `1x16x4x4` | Captured from model output_attentions=True. |
| `6` | `attention-value matmul per head` | `1x16x4x4` | Derived from probs @ V. |
| `7` | `attention scores before softmax` | `1x16x4x4` | Derived; same shape as attention probabilities. |
| `7` | `attention probabilities after softmax` | `1x16x4x4` | Captured from model output_attentions=True. |
| `7` | `attention-value matmul per head` | `1x16x4x4` | Derived from probs @ V. |
