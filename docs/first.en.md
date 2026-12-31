# Write an LLM Projection Matrix Multiply from Scratch (Q / K / V / FFN Slice)

[Home](../README.en.md) · [Level 1](level1.en.md) · Previous: [01a · Causal Attention](causal.en.md) · **Current: 01b · LLM Projection Slice** · Next: [02 · Operator Bench](bench.en.md) · [中文](first.md)

In [Causal Attention](causal.en.md) we hand-picked `Q`, `K`, and `V`. In a real LLM, every **Q / K / V / O projection** and **SwiGLU FFN layer (Gate / Up / Down)** repeatedly uses matrix projections (`Y = X Wᵀ + b` or bias-free `X Wᵀ`; their actual share of compute and memory traffic varies with model shape, context length, batch size, and cache reuse). From the repository root with Python 3.10+, build a minimal 2-token projection slice (3 input dims -> 2 output dims, with bias included for teaching) and hand-check all four outputs—completely offline, with zero extra packages.

## Step 1: Fix Inputs and Hand-Checked Outputs

Treat each row as one token with three features `(a, b, c)`, producing two projected outputs:

| Output Column | Formula | Three Weights | Bias |
| :--- | :--- | :--- | :---: |
| Left column | `a + 2c + 1` | `1, 0, 2` | `1` |
| Right column | `-2a + b + c - 1` | `-2, 1, 1` | `-1` |

For token 0 `(1, 2, -1)`, left is `1 - 2 + 1 = 0` and right is `-2 + 2 - 1 - 1 = -2`. For token 1 `(0, -1, 3)`, the outputs are `7` and `1`. Keep these four numbers as your ground truth.

## Step 2: Run the 16-Line Python Implementation

Create `first_linear.py` in the repository root. Each weight row produces one output channel, so both input rows and weight rows have length 3:

```python
x = [[1, 2, -1], [0, -1, 3]]
weight = [[1, 0, 2], [-2, 1, 1]]
bias = [1, -1]

def linear(row):
    scores = []
    for w, offset in zip(weight, bias, strict=True):
        score = offset
        for value, coefficient in zip(row, w, strict=True):
            score += value * coefficient
        scores.append(score)
    return scores

y = [linear(row) for row in x]
print(y)
if y != [[0, -2], [7, 1]]:
    raise ValueError("Check weights and bias")
```

Run `python3 first_linear.py` and verify it prints `[[0, -2], [7, 1]]`, matching `Y = X Wᵀ + b`.

## Step 3: Cross-Check Against an Independent Reference

Run `python3 guide.py check examples/linear.json` and inspect [examples/linear.json](../examples/linear.json). Confirm `backend` is `cpu_reference` and `max_abs_error` is `0.0`. Try changing `bias` to `[0, -1]` in your script: the left column drops by 1 (`[[-1, -2], [6, 1]]`) and raises `ValueError`, showing why shape checks alone miss numeric bugs. Restore `bias` and re-run.

## Next Step: Export and Benchmark

Next, [benchmark three core LLM operators](bench.en.md), then [export this projection slice to ONNX](onnx.en.md) (the exporter reads `examples/linear.json`, not your scratch script, and requires optional packages) and follow the [compile and board bring-up path](run.en.md).

---

[Home](../README.en.md) · [Level 1](level1.en.md) · Previous: [01a · Causal Attention](causal.en.md) · **Current: 01b · LLM Projection Slice** · Next: [02 · Operator Bench](bench.en.md) · [中文](first.md)
