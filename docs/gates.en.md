# Three errors that shape checks miss

[Level 1](level1.en.md) · [中文](gates.md)

Run `python3 llm_ops.py` from the repository root. These hand-picked examples require no model download. The [Python file](../llm_ops.py) includes all inputs, formulas and expected values.

**Which coordinates does RoPE pair?** Split [3, 2, 4, 5] into two halves. Pair (3,4) and (2,5). Rotate the first pair counterclockwise through 90 degrees, leave the second unchanged and restore the original layout. The result is [−4, 2, 3, 5]. Negating the angles recovers the input. Adjacent pairing would start with (3,2). Both methods preserve length. Check the pairing against the weight layout.

**Can you swap the gate and up branches?** For gate projection g and up projection u, compute SiLU(g) × u before the down projection. With g = ln(3) and u = 2, sigmoid(g) = 3/4 and the result is about 1.6479. Swapping the two gives 1.9353. Shapes alone cannot distinguish these results. This example checks only the elementwise operation.

**How do 32 query heads share eight KV groups?** Use the head counts from the [Qwen3-4B configuration](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json) and inspect one value component per head. Make all visible scores equal. Fill the first three positions of value head j with 10j, 10j+2 and 10j+4. Position 1 can average only the first two. With four consecutive queries per group, expect four ones, four elevens and so on up to four copies of 71. Taking the head index modulo eight instead would make the second entry 11. Check head layout and causality separately.

Continue to the [timing lab](bench.en.md). These numerical checks measure no device performance.
