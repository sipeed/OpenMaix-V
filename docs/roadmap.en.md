# Community Roadmap & Open Tasks

[Home](../README.en.md) · [Level 0](level0.en.md) · [Level 1](level1.en.md) · [Level 2](level2.en.md) · [Level 3](level3.en.md) · [Level 4](level4.en.md) · **Current: Roadmap** · [中文](roadmap.md)

This open-source toolchain is still actively iterating, currently educational in focus, and not yet tuned for production speed. None of the targets below have been completed yet—the speed numbers are engineering goals, not achieved results. Pick an item and bring a failing shape, a reproducible error case, or real board data.

---

## 1. From Teaching Demos to Real Deployment: Automatic Structural Fusion

Take a real open model. The goal is for a user to supply only the model file, input shapes, and target device, and have the compiler automatically emit both **prefill** and **decode** execution graphs—recognizing common blocks, deciding where to fuse and tile, and reporting clear reasons when falling back on unsupported shapes. All fusion here is automatically detected from the model graph, not hand-written per model.

- **Attention**: Chain norm, Q/K/V projections, optional Q/K norm, RoPE, and KV cache writes; run tiled scores, masking, online softmax, and weighted V sums without writing the full attention matrix back to DRAM; fuse output projection and residual add.
- **Gated FFN**: Share the input across gate and up projections, fuse SiLU and elementwise multiply, then chain the down projection and residual add while keeping intermediates on chip.
- **Mixture of Experts (MoE)**: Fuse router scoring, top-k expert selection, token grouping by expert, multi-core expert execution, and weighted combine—supporting shared experts and multi-chip dispatch without bouncing back to the host every layer.
- **Single Layer to Whole Model**: Move from one call per layer to one whole-model submission per generated token; support paged batch prefill with partial tail pages; keep weights and caches resident on device so multiple requests reuse the same graph without re-uploading weights from the host.

**Definition of done**: Provide before/after graphs and reproduction commands, listing any ops still left on CPU; on the same device, weights, and inputs, verify layer outputs, caches, and token choices match the reference byte for byte (same algorithm and rounding; if changing precision or reduction order, report error bounds, first divergence, and task quality); report call counts, DRAM read/write bytes, peak memory, time-to-first-token, and decode speed across short prompt, long prompt, and multi-request runs.

**Reference starting point (current 4B prototype)**: 1,592 input tokens processed in 13 batched calls reached the first token in `4.234 s` (`~376` input tokens/s), followed by `~25.7` tokens/s decode. **Engineering targets (bandwidth-derived estimates, not measurements)**: `> 3,000` input tokens/s on single-request prefill and `> 50` tokens/s on short-context decode.

---

## 2. Further Directions by Difficulty

### Starter

1. **Arbitrary-size projections**: Support unaligned shapes such as rows `1, 7, 129, 1,592`, widths `63, 172, 4,097`, and outputs `127, 129, 513` without manual padding; report tiling plan, zero-pad overhead, and on-chip footprint while matching the reference byte for byte on tail blocks.
2. **Public cross-check test vectors**: Curated boundary values, rounding midpoints, and overflow cases for every weight format, with CPU references and board outputs so any simulator can self-test.

### Intermediate

3. **Per-layer mixed precision (BF16 / FP8 / FP4)**: Given a memory cap and error tolerance, automatically choose per-layer formats with explanations; report TTFT, decode speed, peak memory, and output deltas on identical inputs and held-out checks.
4. **Automatic minimal reproducer on mismatch**: Bisect a layer-level divergence down to the first failing operator, position, and channel, exporting a weight-free minimal test case.
5. **Pre-board static checker**: Catch cross-core ordering bugs, potential deadlocks, and buffer overruns offline on a PC before running on silicon.

### Challenge

6. **Latency predictor**: Calibrate on one set of shapes and blind-test on unseen shapes, core counts, and sequence lengths, reporting median and worst-case error and explicitly rejecting unsupported combinations.
7. **Multi-chip execution**: Automatically partition one model specification across multiple chips and report communication overhead.
8. **Long context (256K)**: Paged KV cache management at 256K tokens where per-page latency scales linearly with page count and outputs match the reference byte for byte.

---

[Home](../README.en.md) · [中文](roadmap.md)
