# Low-Bit Quantization & Honest Timing Lab

[Home](../README.en.md) · [Level 1](level1.en.md) · Previous: [04 · Compile & Run](run.en.md) · **Current: 05 · Quantization & Timing** · Next: [06 · Trace Profiling](trace.en.md) · [中文](lab.md)

## What Low-Bit Weights Lose

```sh
python3 lab.py quantize examples/weights.json
```

Each row uses one symmetric scale: for `b`-bit signed integers with ceiling `Q = 2^(b-1) - 1`, `scale = max(|row|) / Q` (or `1` for an all-zero row). Values are divided by `scale`, rounded half-to-even, clamped to `[-Q, Q]`, and dequantized by multiplying back by `scale` (the 4-bit example omits `-8` and stores unpacked JSON integers).

Row 0 has `scale = 1` (`-1.5 -> -2`, `0.5 -> 0`). The last row contains an outlier `100`, stretching `scale` to `~14.29` and collapsing `0.2, 0.4, 0.6` to `0`. Try 8-bit mode or splitting the last row into two groups to see how error drops at the cost of extra scale metadata. This educational integer model explains error mechanics—it does not emulate FP4, external quantizers, or hardware rounding.

### How does a byte store two weights?

```sh
python3 -m tools.weight_lut
python3 -m tools.weight_lut --scales 30
```

Read the low four bits first and the high four bits second. For instance, `0x21` selects indices 1 and 2, giving 0.5 and 1 by default. Each group of 16 values shares an FP8 E4M3FN scale. Changing its code from `38` to `30` halves the scale from 1 to 0.5 and halves the output. The default table represents FP4 E2M1. Use `--table` to supply 16 custom FP8 codes. This command reconstructs the floating-point values locally.

## Every Failure Counts

```sh
python3 lab.py timing examples/timing.json
```

This synthetic millisecond sample has 2 warmups followed by 6 attempts (5 valid timings, 1 `null` failure): median is `4 ms`, `P95` is the `ceil(0.95n)`-th sorted success (`6 ms`), and `< 20` successes trigger the small-sample flag. All-failure runs emit `null` latency fields; `success` counts valid timings only, not numeric correctness.

Keep `sync_call` and `end_to_end` in separate files—never mix them. For real board runs, set `"origin": "board"` and fill all required non-empty strings:

| Fields | Meaning |
| :--- | :--- |
| `board`, `sdk`, `runtime` | Board model, SDK, and runtime versions |
| `model_digest`, `mode` | Model digest, core count, and concurrency setting |
| `shape`, `dtype` | Exact tensor shape, precision, and layout |
| `correctness`, `source` | Independent accuracy verdict and auditable raw-log reference |

The script validates schema presence only (it does not fetch `source` or verify claims). Always retain warmup policy, failure causes, thermal/power telemetry, and reproducible inputs.

---

[Home](../README.en.md) · [Level 1](level1.en.md) · Previous: [04 · Compile & Run](run.en.md) · **Current: 05 · Quantization & Timing** · Next: [06 · Trace Profiling](trace.en.md) · [中文](lab.md)
