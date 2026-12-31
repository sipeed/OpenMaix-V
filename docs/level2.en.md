# Level 2 · Start with stories260K

[Home](../README.en.md) · Previous: [Level 1 · The instruction set in detail](level1.en.md) · **Current: Level 2 Index** · Next: [Level 3 · Try a 4B model](level3.en.md) · [中文](level2.md)

> **Board regression tests** matched all eight BF16 predictions. The [512-step comparison across four prefixes and four formats](four.en.md) covered 32 runs (31 matched on the first pass; after fixing the simulator, the remaining run matched byte for byte on a follow-up run on another board). Item 7 below counts only the first six-run batch for prefix `[1]`. Its 64,537 calls include 64,512 generation calls, five control calls and 20 single-graph comparisons, excluding the follow-up runs. Section 3 reports eight 512-step board trials using our self-compiled single-graph FP8 kernel.

Building on Level 1's operator experiments, Level 2 connects a complete 5-layer Transformer (**260,032 parameters**: GQA 8Q/4KV + RoPE + KV Cache + SwiGLU) end to end—from pure-Python greedy decoding and 8-token prefill ONNX + board verification to single-step external KV-cache decoding and 200-tensor feedback auditing.

![Level 2 Minimal End-to-End Model stories260K Verification Loop](assets/level2_story.en.svg)

## 5-Step Hands-On Index

**No weights or board yet?** From the repository root, run these five tests with Python 3.10 or later. They use synthetic data and the standard library.

```sh
python3 -B -m unittest discover -s tests -p 'test_compare_story.py' -v
python3 -B -m unittest discover -s tests -p 'test_cache.py' -v
```

Expect two tests and then three, both ending in `OK`. In `test_feedback`, changing the first key vector breaks the next step at row 0. Copying that change into later inputs restores continuity, but the scores alone cannot tell you whether the keys are correct. The test still rejects the changed values with an absolute tolerance of 1.

For a real run, get the [two files for step 10](story.en.md). Step 12 needs a second set of scores in `result.f32le` from a simulator or board. Step 14 needs a separate recording in `../captured` with 14 inputs and 11 outputs per step. The exports in steps 11 and 13 only supply the references.

| Step | Stage & Goal | Guide | Commands & Scope |
| :---: | :--- | :--- | :--- |
| **10** | **Generate the First Token with 260,032 Params**: Pure-Python embedding, 5-layer GQA/RoPE/KV/SwiGLU, and BOS greedy decode (*requires pinned upstream weights & tokenizer*) | [docs/story.en.md](story.en.md) | `python3 story.py ../stories260K --steps 8` |
| **11** | **Export 8-Token Prefill ONNX & Check 16 Tensors**: Cross-check 8-token static ONNX prefill against token-by-token KV decode across 16 tensors (*no external KV I/O*) | [docs/prefill.en.md](prefill.en.md) | `python3 optional/export_story.py ../stories260K ../prefill8` (optional deps, new dir) |
| **12** | **Compare Simulation & Board Logits**: Stdlib audit of all 8 predicted token IDs, max abs error, MAE, RMSE, and top-2 margin (`--dtype f16`, `--atol`) | [docs/scores.en.md](scores.en.md) | `python3 compare_story.py ../prefill8/logits.f32le result.f32le` |
| **13** | **Single-Step External KV Decode & Zero-Cache Anti-Example**: Feed 5 pairs of `7×32` history KV across 8 steps (88/88 tensors match) and prove why text-only checks miss broken caches | [docs/decode.en.md](decode.en.md) | `python3 optional/export_decode.py ../stories260K ../decode8` (optional deps, new dir) |
| **14** | **Audit 200 Cache-Feedback Tensors**: Build each step's history strictly from the candidate's own outputs across 8 steps to catch hidden cache-writeback bugs | [docs/cache.en.md](cache.en.md) | `python3 check_cache.py ../decode8 ../captured` |

<!-- unit-timing -->
When compiling multiple heads into one graph, compare output bytes first, then total call times within each round. [The paired experiment](level1.en.md#unit-time) includes records and calculations for three operations.

## Verified Status & Boundaries

### 1. Board tests with the OpenMaix-V compiler

OpenMaix-V generated all graphs in these seven experiments with its own self-contained compiler. The division of work changes between runs. In the eight-step `Heads` test (item 6), the NPU performed rotation and attention. In the 512-step runs (item 7), the board CPU handled both, along with the normalization scalar, KV cache and token selection.

1. **Two-Core Row Permutation (`pairs_resized`, MD5 `41a9cd8d`)**: Each core copies one `16,384 B` row from `X` to the swapped slot in `Y`; all 3 test inputs matched `32,768/32,768 B` byte for byte (`350.2–383.2 μs`; verifies self-compiled multi-core read/write, not shared-OCM inter-core handoff).
2. **BF16 Matrix Projection Kernels (`project64` `64→128` and `project192` `192→128`, IDMA queue loading)**: All 4 integer controls (`identity`, `dense`, `sel`, `full`) matched `512/512 B` byte for byte (`347.9–378.5 μs`). Real Layer-0 `stories260K` QKV weights matched identically across two board runs with `max_abs = 5.7e-6` vs. simulator (`max val 12.01`, rel `4.8e-7`, cosine `1.000000000`, `312.5–336.0 μs`).
3. **5-Layer `stories260K` Linear Projections on Silicon (8-Step Autoregressive Decode)**: Every layer's QKV, output projection, gate/up, down, and `lm_head` ran on the NPU via self-compiled `project64/192` (plus `Group21` shared-input kernels `group3/4`), feeding its own predictions and KV cache from `BOS=1`. Result: **8/8 tokens exact** (`403 407 261 378 432 383 286 261`), `max_logits = 0.0984` vs. FP32 `decode8` (`min_cosine = 0.999991`), `max_kv = 0.0632`. All three board runs produced the exact same `26,624 B` trace (MD5 `0c01ffed`), and after adding our split-nibble BF16 accumulation model (`optional/bf16_dot.py`), the self-built file simulator matches the real-board `26,624 B` trace byte for byte (`0/6,656` diffs).
4. **Low-Bit GEMV, Single-Graph FFN, Activations, Sums & RMSNorm on Silicon (`12/14` Byte-Exact vs. OpenMaix-V Sim)**: Independent audit of 14 self-compiled graphs run on MaixStation (`g128` holdouts ×2, `FP4` holdouts ×3 `K=128/512/1024`, single-graph `g128` & `FP4` SwiGLU FFN `K=512`, `SiLU / sigmoid` `N=4096`, `sum / squares / residual`, and `RMSNorm N=64 / N=192`):
   - **Board vs. `OpenMaix-V` Self-Built Sim (`12/14` byte-exact)**: First 12 graphs (including both `g128` and `FP4` single-graph FFNs and all holdouts) match byte for byte; the remaining 2 graphs carry known `sqrt`/`recip` ULP residuals (`RMSNorm N=64` max `7.15e-7`, `RMSNorm N=192` max `2.38e-6`).
5. **Fused 5-Layer `stories260K` (RMSNorm + Linear + `SiLU×Up` + Residual on Silicon, 21 Calls/Step)**: Five fused self-compiled graphs prepend `RMSNorm` to `QKV / Gate / Head`, fuse `SiLU×Up` inside `Gate`, and fuse residual adds inside `Out / Down`. On silicon: all 5 single graphs (`512 / 256 / 768 / 256 / 2,048 B`) matched **Board = `OpenMaix-V` Sim 5/5 byte for byte**; the full 8-step run (168 NPU calls) matched **8/8 tokens** with a `26,624 B` trace **byte-identical between MaixStation silicon and PC self-sim loopback** (MD5 `a8900741`; vs. FP32 reference: `max_kv = 0.0632`, `max_logits = 0.1068`, `min_cosine = 0.999993`), achieving a median full-step time of **`4.350 ms`** (range `4.234–5.045 ms`, separate run without API/CPU breakdown).
6. **RoPE & 1/2/4-Core Multi-Head Attention on Silicon (`Heads`, All Core Layer Ops on NPU)**: Self-compiled RoPE (`rotate`) and 1/2/4-core parallel attention (`attend1 / attend2 / attend4`: dot-product scores, softmax, and weighted V sum) passed a full 3-mode real-silicon run on MaixStation (first multi-core attention graphs on silicon). In single-graph checks, `rotate` matched `OpenMaix-V` self-sim with `0/128` diffs, and `attend1/2/4` matched scores with `0` diffs while probs/V-sum retain known reciprocal ULP diffs `5.96e-8–4.77e-7`. Across all three full-model 8-step modes (`61 / 41 / 31` calls/step, `1,064` total NPU calls), all three matched **8/8 tokens** and produced the exact same `26,624 B` trace matching `OpenMaix-V` (`FourRound`) PC loopback byte for byte (MD5 `8ca485a0`; `audit_story`: `max_kv = 0.0632`, `max_logits = 0.1068`, `min_cosine = 0.999993`). **The host still handles embedding lookup, position tables, KV cache management, input packing, range checks, and argmax**; scope is fixed `BOS=1` 8-step decode only, and trace identity does not imply every intermediate tensor is bit-identical.
7. **Four-Format 512-Step Board Run & 4B-Sized `K4096` Alternating Timing (64,537 Calls, Same Locked Round)**: On silicon from prefix `[1]` across 512 steps (21 calls/step), **all `6 × 512` picks and `6 × 1,048,576 B` logits matched the self-built simulator byte for byte**, alongside 5/5 known-graph checks and 20/20 `128 × K4096` checks (DrMOS `37.0 °C`, NPU `36.84 °C`, `14.13 W`):
   - **512-Step Total Time & Throughput (`512 / sum(step_ms)`, excl. startup; median / P95 / 21-call API median)**:
     - FP4 (E2M1 + per-16 E4M3FN) free decode: `2.804 s` (**`182.62 tok/s`**, med `5.521` / P95 `7.159` / API `2.554 ms`); forced prefix: `2.850 s` (`179.64 pos/s`, med `5.636` / P95 `7.124` / API `2.542 ms`).
     - MXFP4 (E2M1 + per-32 E8M0, expanded onto the same FP4 graph) free decode: `2.770 s` (**`184.82 tok/s`**, med `5.322` / P95 `7.082` / API `2.518 ms`); forced prefix: `2.815 s` (`181.91 pos/s`, med `5.315` / P95 `7.729` / API `2.530 ms`)—same graph, fixed order in one round, `1.2%` total throughput gap (not native MXFP4 speed).
     - INT4 `g128` forced: `2.825 s` (`181.25 pos/s`, med `5.359` / API `2.550 ms`); BF16 forced: `2.965 s` (`172.65 pos/s`, med `5.750` / API `2.616 ms`).
   - **4B-Sized `128 × K4096` Alternating 10×10 Board Timing**: `g128` 10/10 exact, median **`406.0 μs`** (`380.0–449.4`); `FP4` 10/10 exact, median **`408.1 μs`** (`373.6–461.0`, `+0.5%` despite `+5.9%` weight+scale bytes—single graph only, not full-model speed).
   - **Explicit Boundaries**: Scalar `1/rms` (`sqrt`/`recip`) ran on the board CPU in this round; RoPE, attention, KV cache, and argmax ran on the board CPU ("rest" rises from `~1.4` to `~4.4 ms` over 512 positions). The initial six runs used forced inputs for `g128` and `BF16`. Both formats also passed free generation on another board. See **[Comparing two FP4 weight formats (docs/four.en.md)](four.en.md)** for per-32-position charts and a comparison of weight formats.

![OpenMaix-V Self-Compiled 5-Layer stories260K on MaixStation (8-Step Median)](assets/story_own_calls.en.svg)

| Board 8-Step Median (Range), ms | Linear 34 calls (same run) | Linear 21 calls (same run) | Fused 21 calls (sep. run) | Heads 1-head / 61 calls | Heads 2-head / 41 calls | Heads 4-head / 31 calls |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full step latency** | `6.15` (`6.07–6.67`) | `4.81` (`4.27–5.81`) | **`4.350`** (`4.234–5.045`) | `11.286` (`10.729–11.771`) | `7.993` (`7.766–9.612`) | `6.494` (`6.444–7.355`) |
| Synchronous NPU API calls subtotal | `3.84` | `2.93` | *not split* | `7.423` | `5.065` | `4.072` |
| Rest (copy, packing & host work) | `2.32` | `1.89` | *not split* | `3.817` | `2.905` | `2.430` |

- **Explicit Scope Boundary**:
  - In `Heads` (1/2/4-core), **RMSNorm, all linear projections, RoPE, multi-head attention (scores / softmax / weighted V), `SiLU×Up`, and residual adds** execute on self-compiled NPU graphs; **embedding lookup, position tables, KV cache management, input packing, range checks, and argmax remain on the host**. Because `stories260K` is tiny, extra calls make 4-head (`6.494 ms`, 31 calls) slower than fused 21-call (`4.350 ms`, separate run; do not attribute the entire gap to launch/packing), and this is not yet a single-call whole-model graph. Do not sum separate medians.
  - **Host-Sim Only (Not Yet Run on Silicon)**: All 21 published numerical CRCs (`optional.public_cases / fused_cases / gated_cases`), multi-segment and streaming OCM-reuse low-bit projections (`K=1024..12288`, `optional.check_segments / check_gdown / check_stream`), direct float offline packing (`optional.g128_pack`), and `optional.check_fraction` (`exp2 / log2 / softmax`) are OpenMaix-V host-side simulation results only.
  - Offline verification: `python3 -m optional.story_reference <decode8_dir> --mode both`, `python3 bin/maix-asm graph examples/flow/vector.omk /tmp/vec.axmodel -D N=128`, `python3 bin/maix-sim graph-trace <model.axmodel> > /tmp/trace.json`.

### 2. Host Reference Checks (Single-Step KV & 4-Prefix × 512-Step Weight-Format Study)

- **Pure-CPU Reference Path**: Pure-Python 64-step decode matches upstream text, ONNX single-step KV decode passes 88/88 tensor checks (max err `~6.44e-6`), and `check_cache.py` passes all 200 feedback tensors.
- **[4-Prefix × 512-Step Weight-Format Divergence Study (docs/story-long.en.md)](story-long.en.md)** and **[MXFP8 Grouped-Scale Study (docs/story-mx8.en.md)](story-mx8.en.md)** (host FP64 accumulation isolating weight rounding; does not test device arithmetic, native device graphs, or board speed): across 2,045 forced-prefix predictions, exact top-1 matches are FP16 `2044` / BF16 `2038` / MXFP8 (E4M3 + E8M0 per 32) `1936` / FP8 E4M3FN `1927` / FP4 E2M1 `1745` (per-prefix stats in [data/story/long.json](../data/story/long.json) and [data/story/mx8.json](../data/story/mx8.json), original scalar baseline verified by `optional/check_story_long.py` within `1.81e-13`). For the separate 512-step board runs with low-bit weights, see [the four-prefix results](four.en.md). The counts above measure agreement with the FP32 model on the host.

### 3. Can the five-layer model generate 512 steps with a self-compiled FP8 graph?

Using a single self-compiled FP8 projection graph accepting one BF16 row and a 128×128 tile of E4M3FN weights (per-output-channel FP32 scale equal to row max-abs divided by 240), we ran forced-prefix and free-generation trials across all four prefixes (eight trials of 512 steps each). Every trial matched the matching host reference (`optional/row_fp8.py`) byte for byte across all 512 token choices and 1,048,576 bytes of FP32 scores.

|Prefix|Forced time (s)|Free time (s)|Forced predictions matching the original model|
|---|---:|---:|---:|
|[1]|4.600|4.642|495/512|
|[1,291]|4.570|4.592|480/511|
|[1,338]|4.541|4.588|489/511|
|[1,385]|4.587|4.588|490/511|

Each layer took eight projection calls: 1 combined QKV projection, 1 attention output projection, 2 output tiles each for gate and up, and 2 tiles for down (splitting its 172 inputs into 128 and 44, zero-padding the second tile and summing the two scaled outputs in FP32 on the board CPU). Five layers plus four vocabulary tiles took `(1+1+2+2+2)×5 + 4 = 44` NPU calls per position, while the board CPU handled embedding lookup, normalization, rotation, attention, caching, gate activation, residuals, and argmax. Across 2,045 forced-prefix predictions, 1,954 matched the original FP32-weight, FP64-accumulation host baseline.

The eight complete runs took 36.707417 seconds (`111.59` positions/s), including 18.748072 seconds in synchronous calls (excluding load and disk writes). The 180,224 projection calls exclude controls and an interrupted attempt (a sensor read timed out during `[1,338]` free generation; after a fresh preflight and control pass, a separate batch completed the final three trials). The board graph was built with `flatbuffers 25.2.10`; outer container serialization bytes vary across library versions, so unit tests verify instruction execution and numerical outputs without pinning the reader's `flatbuffers` version.

---

[Home](../README.en.md) · Previous: [Level 1 · The instruction set in detail](level1.en.md) · **Current: Level 2 Index** · Next: [Level 3 · Try a 4B model](level3.en.md) · [中文](level2.md)
