# How to Verify an Operator's Correctness and Speed

[Home](../README.en.md) · [Level 1](level1.en.md) · Previous: [01b · LLM Projection Slice](first.en.md) · **Current: 02 · Operator Bench** · Next: [03 · Export ONNX](onnx.en.md) · [中文](bench.md)

Start with inputs whose exact answers you can compute by hand, then scale up and time them. This experiment runs on any laptop with Python 3.10+ stdlib (see formulas in [Transformer blocks](llm.en.md)):

```sh
python3 bench.py --warmup 5 --runs 30
```

It prints a JSON object whose `results` array contains 9 records: Projection (`Linear`), `RMSNorm`, and `Causal Attention` at `1`, `16`, and `32` rows × `32` columns. Check `success == 30` and empty `failures` before reading `median_ns` and `p95_ns` (divide by `1e6` for milliseconds). Every output is verified individually.

## Analytical Expected Values

With 0-based row `i` and column `j`, set `X[i, j] = i + j + 1`:

| Operator | Input Setup | Closed-Form Expected Output |
| :--- | :--- | :--- |
| Projection (`Linear`) | Anti-diagonal `1` weights, all-`1` bias | Reverses each row and adds `1`; row 0 starts with `33, 32, 31` |
| `RMSNorm` | Alternating `±1` rows, all-`2` scale, `ε = 1e-5` | Mean square is `1`; output is `2 * x / sqrt(1 + ε)` |
| Single-head causal attention | Zero `Q, K`; `V = X` | Uniform weights over visible rows; entry `(i, j)` equals `j + 1 + i / 2` |

For example, row 1 col 0 of attention sees only `1` and `2`, giving `1.5`; reading future rows fails the check. Because zero scores only test uniform attention, run `python3 guide.py check examples/attention.json` for non-uniform weights.

## Reading the Timing Numbers

Timing wraps `guide.reference` (including Python interpreter, validation, compute, and list allocation) and excludes input setup, verification, and JSON printing. Absolute error `> 1e-6`, shape errors, or non-finite values record a failure and exit `2`.

`samples_ns` retains warmup and timed runs (`null` on failure); `failures` lists 0-based indices. Stats drop the first `warmup` runs (default 5) and failures. `P95` takes the `ceil(0.95n)`-th sorted success; `< 20` successes are flagged as small sample. Comparing 16 vs. 32 rows doubles Linear dot products (`512 -> 1024`) while quadrupling visible attention pairs (`136 -> 528`). These are pure-Python CPU timings—never convert them to NPU peak or model tok/s.

## Continuing to a Device

Export the [ONNX projection graph](onnx.en.md) and follow [compile and board bring-up](run.en.md). For apples-to-apples board benchmarking, match exact shapes, confirm compiled ops aren't folded away, verify outputs first, separate `sync_call` vs. `end_to_end`, and save raw records in the [timing schema](lab.en.md).

---

[Home](../README.en.md) · [Level 1](level1.en.md) · Previous: [01b · LLM Projection Slice](first.en.md) · **Current: 02 · Operator Bench** · Next: [03 · Export ONNX](onnx.en.md) · [中文](bench.md)
