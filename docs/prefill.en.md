# Compare eight-token prefill with cached decoding

[Home](../README.en.md) · [Level 2](level2.en.md) · [Previous · First tokens](story.en.md) · [Next · Scores](scores.en.md) · [中文](prefill.md)

Run the [small model](story.en.md) first. Prepare the [optional ONNX environment](onnx.en.md). From the repository root, choose an output directory that does not exist yet.

```sh
python3 optional/export_story.py ../stories260K ../prefill8
```

Both paths use the same weights from stories260K.bin, token IDs and embedding lookup. Python processes one token at a time, reusing earlier keys and values. The ONNX graph processes eight rows together. A triangular mask adds −10000 to the scores for future positions. This constant was checked for the input and precision used here.

The input is `[1,403,407,261,378,432,383,286]`. The first number marks the beginning of a sequence. The highest scoring IDs should be `[403,407,261,378,432,383,286,261]`. If the first row agrees and the second diverges, check the rotation angles, the order of shared KV heads and the visible positions.

## Inspect the output

|File|Shape or format|Contents|
|---|---|---|
|prefill8.onnx|FP32, opset 13, IR 8|Five layers from embedded input X to logits|
|X.f32le|8×64|Eight embedding vectors|
|key0 through key4 and value0 through value4, each ending in .f32le|8×32 each|Rotated keys and unrotated values before expansion to eight heads|
|hidden0 through hidden4, each ending in .f32le|8×64 each|Hidden states after each feed-forward residual|
|logits.f32le|8×512|Vocabulary scores for each position|
|manifest.json|JSON|Input and predicted IDs, versions, hashes and 16 maximum absolute errors|

The tensor files hold little-endian FP32 data in row-major order. The script compares 16 ONNX CPU reference tensors against Python, checking shapes, finite values, maximum absolute error at most 0.0001 and agreement of all eight predicted IDs. The evaluator can inspect intermediate tensors. The exported graph exposes only logits. It contains trained weights, so keep the output outside the repository and review the upstream license before redistribution.

Follow the [build guide](run.en.md) to check support for each operator, tensor layout and data type. Undo layout changes before comparing outputs. Choose a separate tolerance for quantized outputs. This static graph has no external KV inputs. For single-token generation, use the [decode graph](decode.en.md). Test host simulation, the device and end-to-end generation separately.

[Next · Check 4,096 scores](scores.en.md)
