# When does a different weight format change the story?

[Level 2](level2.en.md) · [中文](story-long.md) · [Results by prefix](../data/story/long.json)

This host experiment changes every projection and the shared embedding and output table of stories260K. It keeps the original normalization gains. FP64 activations and sums isolate rounding of the FP32 source weights. It does not test device arithmetic, native FP8 graphs or board speed.

Start with token 1 alone, then try 1 followed by 291, 338 or 385. Feed 512 positions even past an end token to exercise the cache limit. Forced runs use the original model’s greedy history. Excluding the three supplied second tokens leaves 2,045 predictions. Free runs use each model’s own choices. Positions start at 1 and include the supplied prefix.

|Weights|Same top choice on fixed histories|First free divergence by prefix|Lowest logit cosine on fixed histories|
|---|---:|---|---:|
|FP16|2044|none / none / none / 328|0.999999|
|BF16|2038|186 / 175 / none / 82|0.999949|
|FP8 E4M3FN|1927|28 / 6 / 2 / 6|0.988795|
|FP4 E2M1|1745|28 / 7 / 3 / 6|0.867158|

FP8 uses the nearest finite value. For FP4, divide each row into groups of 16 and pad the tail with zeros. Start with the positive E4M3FN scale nearest to the largest magnitude divided by six. Search five levels on either side and minimize squared error. The greedy_target_ppl metric scores the original model’s own choices. A corpus evaluation is still needed.

## Reproduction

From the project root, use NumPy, the original stories260K.bin and a fresh output directory. The second command independently checks each original top choice, key, value and logit with a scalar decoder.

```sh
python3 -m optional.story_long /path/to/stories260K.bin long-run
python3 -m optional.check_story_long /path/to/stories260K.bin long-run
```
