# Check all 4,096 prefill scores

[Home](../README.en.md) · [Level 2](level2.en.md) · [Previous · Prefill](prefill.en.md) · [Next · Decode](decode.en.md) · [中文](scores.md)

Generate the [prefill reference](prefill.en.md). Convert the other output to the same eight rows of 512 scores. Each row represents a position and each column a vocabulary ID. Use the runtime metadata to remove padding, restore the layout and dequantize as needed before saving the file.

```sh
python3 compare_story.py ../prefill8/logits.f32le result.f32le
```

Both files must be contiguous, little-endian and headerless. The first must be FP32. The second defaults to FP32 and accepts FP16 with `--dtype f16`. The default test checks whether all eight winning IDs match. Set `--atol` to also bound the maximum absolute error. Pick the tolerance before the experiment based on the precision and the intended use. Exit codes are 0 for a pass, 1 for a prediction or tolerance failure and 2 for invalid input.

Each row reports maximum absolute error, mean absolute error, root mean square error and the reference gap between the two highest scores. If the largest error is below half that gap, the winner must stay ahead even if its score falls while all other scores rise. In this case `stable_by_bound` is true. A false value leaves the ranking uncertain. Matching the eight winners alone says little about the other scores or the results on different prompts.

[Next · Feed the KV cache back into the graph](decode.en.md)
