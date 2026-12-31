# Export the Projection Slice to a Verifiable ONNX Graph

[Home](../README.en.md) · [Level 1](level1.en.md) · Previous: [02 · Operator Bench](bench.en.md) · **Current: 03 · Export ONNX** · Next: [04 · Compile & Run](run.en.md) · [中文](onnx.md)

Suppose two tokens with 3 features each are projected to 2 output channels: how do you confirm a compiled artifact still computes the same numbers? Freeze the input, weight layout, and expected output first. This chapter stops at host export; board runs of this graph across all three core modes are reported in [Level 1](level1.en.md).

## Hand Check First, Then Graph

In [examples/linear.json](../examples/linear.json), `X` has rows `(1, 2, -1)` and `(0, -1, 3)`, while `W` has rows `(1, 0, 2)` and `(-2, 1, 1)` (computed as `X Wᵀ + b`). Run `python3 guide.py check examples/linear.json` (zero extra packages), then mirror it as an optional [ONNX Gemm](https://onnx.ai/onnx/operators/onnx__Gemm.html) graph with opset 13, IR 8, `transB=1`, `X` as input, and `W`/`bias` as constants.

## Export and Verify

Run in an isolated Python environment with NumPy/ONNX installed (verified with CPython 3.11, NumPy 1.26.4, ONNX 1.17.0, protobuf 5.29.6). Neither script downloads files or touches hardware; the output directory must not already exist:

```sh
python3 optional/export_linear.py linear_demo
python3 optional/check_linear.py linear_demo
```

The exporter runs the full ONNX checker, reloads the serialized graph, and evaluates it with [ReferenceEvaluator](https://onnx.ai/onnx/api/reference.html), expecting `(0, -2)` and `(7, 1)` (exact here because values are small representable floats; quantized or general float graphs need explicit error budgets).

| File | Purpose |
| :--- | :--- |
| `linear.onnx` | Single `Gemm` node, fixed input `[2, 3]` and output `[2, 2]` |
| `X.f32le` | 6 little-endian FP32 floats, row-major (24 bytes) |
| `Y.f32le` | 4 expected outputs (16 bytes) |
| `manifest.json` | Environment, shapes, outputs, and SHA-256 digests of the three files |

`check_linear.py` uses Python stdlib only to recompute expected values and SHA-256 digests (digests detect tampering, not author authenticity).

## Next: Self-compile and simulate

With `linear_demo` exported and verified, continue to the [tile simulator](flow.en.md) to check 1/2/4-core splits and then follow [04 · Self-Compile & Run](run.en.md) to run OpenMaix-V's local simulator and board runner.

---

[Home](../README.en.md) · [Level 1](level1.en.md) · Previous: [02 · Operator Bench](bench.en.md) · **Current: 03 · Export ONNX** · Next: [04 · Self-Compile & Run](run.en.md) · [中文](onnx.md)
