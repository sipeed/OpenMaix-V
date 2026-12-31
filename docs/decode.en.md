# Connect a KV cache to the single-token decoder

[Home](../README.en.md) · [Level 2](level2.en.md) · [Previous · Scores](scores.en.md) · [Next · Cache audit](cache.en.md) · [中文](decode.md)

[Prefill](prefill.en.md) reads eight vectors at once. This time start from the beginning of a sequence and feed one row per call. Each prediction determines which embedding the next call will read. Use the same optional environment and weights as for prefill. Run from the repository root with a fresh output directory.

```sh
python3 optional/export_decode.py ../stories260K ../decode8
```

## Who stores the history?

The graph processes the current token. The caller keeps the cache. Eight steps require at most seven earlier positions. For each of the five layers, start with a zero-filled key array and a zero-filled value array. Each has shape 7×32.

|Input|Shape|Meaning|
|---|---|---|
|X|1×64|Embedding of the current token|
|cos, sin|1×1×8 each|Rotation coefficients at this absolute position, shared by all heads|
|mask|1×8|Zero for occupied slots and the current position, −10000 for empty slots|
|past_key0 through past_key4 and past_value0 through past_value4|7×32 each|Previously rotated keys and stored values|

The graph appends the current entry in temporary slot 7. Step 0 sees only slot 7. Step 1 sees slots 0 and 7. The outputs are logits of shape [1,512] and five new key/value pairs, each vector of shape [1,32].

After step i, write the ten returned vectors into row i of their respective arrays. Stop after step 7 without writing again. Always writing to slot 7 would lose the history needed by the next call.

## Does the model actually use the cache?

Compare each step’s logits and ten new vectors with the Python implementation. All 88 tensors must have matching shapes, finite values and a maximum absolute error of at most 0.0001. All eight predicted IDs must agree.

Repeat each call with the historical keys and values cleared. Keep the current token, position and mask fixed. Discard these extra predictions before continuing. Step 0 has no history, so its scores must stay unchanged. The next seven steps should all show a difference on this input. Inspect `cleared_max_diff` and `cleared_prediction` in manifest.json. The top token can remain the same despite a large score change. Checking the text alone can miss a cache error.

The output directory contains decode8.onnx, manifest.json and 14 inputs and 11 outputs per step. Step numbers start at zero. Binary tensors contain little-endian FP32 in row-major order. Keep the generated graph outside the repository because it contains weights. This script compares two CPU paths. On a device, first replay the saved inputs, then feed the device’s own outputs back into the cache to measure accumulated error.

[Next · Audit each cache update](cache.en.md)
