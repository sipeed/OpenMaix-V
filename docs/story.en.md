# Generate the first token with 260,032 parameters

[Home](../README.en.md) · [Level 2](level2.en.md) · [Previous · Transformer blocks](llm.en.md) · [Next · Prefill](prefill.en.md) · [中文](story.md)

The [operator lab](bench.en.md) tests one calculation at a time. Here you will start with a beginning-of-sequence marker and generate eight tokens with a trained model. You can inspect the token IDs, the decoded text and the number of rows in the cache.

## Get two data files

Download the two original files from the [author’s pinned release](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K) into a single directory outside the repository, such as `../stories260K`. You can now disconnect. The script checks file sizes and SHA-256 before parsing the data. An HTML page or a Git LFS pointer will fail the size check. You only need Python 3.10 or later.

|File|Bytes|SHA-256|
|---|---:|---|
|stories260K.bin|1056540|b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696|
|tok512.bin|6227|037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312|

## Generate a sentence opening

Run this from the repository root.

```sh
python3 story.py ../stories260K --steps 8
```

Expect `ids` to be `[403,407,261,378,432,383,286,261]`, `kv_rows` to be 8 and `text` to read “Once upon a time, there was a”. Increase the step count to 16. The first eight IDs should stay the same. These IDs come from our CPU run. Cross-check the text against the [author’s greedy sample](https://huggingface.co/karpathy/tinyllamas/blob/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K/readme.md).

## Follow one token through five layers

Open [story.py](../story.py) at `generate`. Starting at ID 1 lets us skip encoding a text prompt. Each call to `step` takes the current ID and position and returns the next ID.

1. **Look up an embedding.** Fetch 64 numbers from one of 512 rows. The first call reads row 1 and the second reads row 403.
2. **Form attention heads.** Apply RMSNorm and project to Q, K and V. The eight query heads each have eight dimensions. K and V each have four heads, so each pair of query heads shares one pair of key and value heads.
3. **Track position.** Rotate Q and K with RoPE. Append K and V to this layer’s cache. At the first position the only visible key has attention weight 1. At the second, softmax distributes the weight between two positions.
4. **Update the hidden state.** Join the eight heads, apply the output projection and add the residual. Normalize again. Expand two branches to width 172, apply SiLU to the gate, multiply the branches elementwise, project to 64 dimensions and add the residual. Each layer has its own weights and cache.
5. **Select a token.** After five layers, apply a final RMSNorm. Reuse the embedding table to compute 512 scores. Choose the highest scoring ID, concatenate vocabulary bytes and decode the text.

## Check the counts

**Why 260,032 parameters?** Input and output share a 512 × 64 table. Each layer has two normalization vectors, two square matrices for Q and the output, two narrow projections for K and V and three feed-forward matrices. The final normalization adds 64 scale factors.

```text
512×64 + 5×(2×64 + 2×64×64 + 2×32×64 + 3×172×64) + 64 = 260032
```

**How large is the cache after eight steps?** Each layer stores 32 key and 32 value components per step. Five layers and eight steps give 2,560 numbers, or 10,240 bytes in a contiguous FP32 buffer. Python lists and float objects need extra space.

This example supports one pinned release and 1–64 greedy steps from the beginning of a sequence. It reads FP32 weights and computes with Python floats. Matching text alone cannot establish bitwise agreement at every layer. For a device port, fix the token IDs and compare projections, caches and logits before timing the model.

[Next · Compare prefill with cached decoding](prefill.en.md)
