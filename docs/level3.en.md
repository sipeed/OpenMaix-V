# Level 3 · Try a 4B model

[Home](../README.en.md) · Previous: [Level 2 · Start with stories260K](level2.en.md) · **Current: Level 3** · Next: [Level 4 · Run a practical 35B MoE model yourself](level4.en.md) · [中文](level3.md)

> **Note**: This open-source toolchain is still under active iteration; it is currently educational in scope and has low runtime efficiency. This page records only verified 4B work-in-progress results. These model-specific batch-prefill experiments are separate from the repository's current general single-row compiler interface (`tools/lowbit.py`).

## 1. Target Model & Current Scope

This stage uses the text-only language tower of **[Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)** (pinned revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`, vision encoder disabled: 36 Transformer layers + `lm_head`, `hidden = 2560`, `intermediate = 9728`, GQA `32Q / 8KV`, `head_dim = 128`, RoPE base `5,000,000`) with FP4 weights to verify correctness and prefill/decode progression on MaixStation silicon.

## 2. Self-Compiled Board Progress

All rows below are single-run measurements using our own self-compiled FP4 graphs on MaixStation boards. The token-by-token run and the batch v2/v2.1 runs used two boards of the same model; the 1,592-token timings are **first-token times recorded by the board runner (including the first token, excluding model load)**—for v2.1 on the long prompt, model load took `3,276.043 ms` separately and guard checks took `4.388 ms` outside the timer, and the 14-token short-prompt time excludes embedding lookup and model load:

| Stage | Board | 1,592-Token Prompt to First Token | Derived Input Rate | 14-Token Short Prompt First Token | Decode Rate | Verification Scope |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Self-compiled token-by-token prefill** | Board #1 | `42.40 s` | `~37.5 input tok/s` | — | `~25.6 tok/s` | Completed 1,592-token sequential prefill + decode |
| **Self-compiled batch prefill v2** | Board #2 | `6.265 s` | `~254 input tok/s` | `465.8 ms` | — | Layer-0 13 batches byte-exact vs. CPU ref; all 36 layers' K/V and full first-token logits byte-exact vs. CPU ref (merge width 16) |
| **Self-compiled batch prefill v2.1** | Board #2 | `4.234 s` | `~376 input tok/s` | `313.7 ms` | `~25.7 tok/s` (reusing earlier decode graph) | Same byte-exact match across all 36 layers' K/V and full first-token logits vs. CPU ref |

- On the same board, batch prefill improved by **`~1.48×`** from v2 (`6.265 s`) to v2.1 (`4.234 s`) (the earlier `42.40 s` token-by-token run was a single run on a separate board, so no cross-board ratio is claimed), while remaining low-efficiency compared with production fused runtimes. The current focus is educational clarity in tiling, batching, and layer-by-layer verification.
- See also the [Level 1 single-layer timing decomposition](level1.en.md#unit-time) for how transfer and compute budgets are measured at 4B dimensions.

## 3. Explicit Boundaries

1. **Earlier Exploratory Runs (Different Model or Call Structure — Not Directly Comparable)**:
   - An earlier single-slot unmerged strict-check run on `Qwen3-VL-4B-Instruct` (80 positions, `80,373` calls, 67 tokens to natural EOS) matched `70,210,048 B` of layer/logit outputs with zero diffs against the CPU table reference at `~3.15 tok/s` including per-layer guard/readback checks (not a clean warmed benchmark).
   - Earlier exploratory runs on legacy text-only **[Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)** (pinned revision `1cfa9a72`) at 27 calls/layer ran a short prompt at `~3.16 tok/s` over 7 decode steps; that is a different model and call layout and does not carry over to the table above.
2. **Current Scope Boundary**: These board runs cover fixed short prompts and one 1,592-token prompt only; they do not establish long-context, multi-user, or production steady-state throughput.

---

[Home](../README.en.md) · Previous: [Level 2 · Start with stories260K](level2.en.md) · **Current: Level 3** · Next: [Level 4 · Run a practical 35B MoE model yourself](level4.en.md) · [中文](level3.md)
