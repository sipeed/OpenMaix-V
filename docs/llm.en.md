# Putting Three Core Operators Back into a Transformer Block

[Home](../README.en.md) · [Level 1](level1.en.md) · Previous: [08 · Maix-V Hardware](map.en.md) · **Current: 09 · Transformer Blocks** · Next: [10 · stories260K](story.en.md) · [中文](llm.md)

Consider a simplified pre-norm attention block taking `[T, H]`: apply `RMSNorm` per row, project to `Q`, `K`, and `V`, run causal attention, apply the output projection, and add the residual. Production LLMs add RoPE, GQA, multi-head reshapes, or linear attention. Here we verify three standalone mathematical steps:

| Example | Tensor Contract | Hand Check & Anti-Example |
| :--- | :--- | :--- |
| `linear` | `X[T,K]`, `W[N,K]`, `bias[N]`, `Y[T,N]` | `Y = X Wᵀ + b`; first entry `1×1 + 2×0 - 1×2 + 1 = 0`. Rejects `W[K,N]`; use non-square matrices + exact values so `N == K` doesn't hide transposes |
| `rmsnorm` | `X[T,H]`, `scale[H]` | Divides by `sqrt(mean(x²) + ε)` then multiplies `scale`; `[3, 4]` has mean square `12.5`; zero row stays zero (no mean subtraction) |
| `attention` | Single-head `Q, K[T,D]`, `V[T,Dv]` | `Q Kᵀ / sqrt(D)` masked to `j <= i`, row-max shifted softmax. Row 0 sees only itself; row 1 scores `0` and `-1/sqrt(2)` (see `uniform.json` for equal-weight case) |

All small examples use Python floats with `1e-6` abs tolerance (dims `1..128`, magnitudes `<= 1e6`) for regression—not quantized board budgets. On hardware, align layout and dequantization first, then add task-level metrics.

## Prefill, Decode, KV Budgets & Speculative Verification

Prefill processes many rows at once; decode processes few rows while reusing historical `K/V`. For standard attention keeping two caches per layer per position, single-sequence bytes equal `2 × layers × positions × kv_heads × head_dim × bytes_per_elem`: e.g., `32 × 4096 × 8 × 128 × 2 = 512 MiB` (excluding allocator padding, workspace, weights, draft models, or hybrid states).

Speculative decoding proposes multiple candidate tokens and verifies multiple rows together—report proposed count, accepted count, and emitted tokens separately, never conflating verify rows with user batch size. Separate prefill prompt length/time, TTFT, inter-token latency, thinking vs. answer tokens, and incomplete requests. When switching models, verify weight layout, scale groups, graph manifest, prompt template, tokenizer, and software version individually.

---

[Home](../README.en.md) · [Level 1](level1.en.md) · Previous: [08 · Maix-V Hardware](map.en.md) · **Current: 09 · Transformer Blocks** · Next: [10 · stories260K](story.en.md) · [中文](llm.md)
