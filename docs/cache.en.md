# Audit the cache over eight decoding steps

[Home](../README.en.md) · [Level 2](level2.en.md) · [Previous · Decode](decode.en.md) · [中文](cache.md)

How would you catch a runner that substitutes reference keys and values after the first step? Record the ten vectors it actually returned, then compare them byte for byte with the history supplied to the next call. Repeat for all eight steps.

## Prepare two directories

Use a trusted [single-token export](decode.en.md) as the reference. Capture the run under test with the same file names. Save all 14 inputs before each call and all 11 outputs after it. Convert other layouts and types to row-major little-endian FP32 using the runtime metadata. Both runs should use the same input values and rotation coefficients.

```sh
python3 check_cache.py ../decode8 ../captured
```

The checker starts with five pairs of empty caches. It checks X, cos, sin, mask and the entire history, reads the outputs, finds the winning token and reports each tensor’s maximum absolute error against the CPU reference. It builds the next history exclusively from outputs of the captured run. Unused slots must stay zero.

|Exit code|Meaning|
|---|---|
|0|Eight steps agree on inputs, cache updates and predicted IDs. Numerical errors are reported by default.|
|1|A prediction diverged or the requested `--atol` was exceeded. The report includes the first failing step.|
|2|A file, digest, fixed input or cache is inconsistent. Cache diagnostics identify the first detected step, tensor and slot.|

Try `--atol 0` on two exports from the same environment. Choose an appropriate tolerance for a change of precision. An extra quantization or compression step between calls may invalidate the byte-for-byte cache comparison.

## Break one link

Run `python3 -B -m unittest discover -s tests -p test_cache.py`. One test changes only the key0 output at step 0, leaving the later inputs untouched. The predicted IDs stay the same, yet step 1 fails. Updating the affected slot in every later input restores cache consistency. The numerical error remains visible.

Identical values alone cannot establish which buffer a program actually used. Retain the runner source, call logs and original captures so a reviewer can distinguish reference replay from generation driven by previous predictions.

[Return to Level 2](level2.en.md)
