# Level 1 · The instruction set in detail

[Home](../README.en.md) · Previous: [Level 0 · Maix-V NPU architecture](level0.en.md) · **Current: Level 1 Index** · Next: [Level 2 · Start with stories260K](level2.en.md) · [中文](level1.md)

> **Board tests** cover 14 self-compiled unit graphs (12/14 byte-exact against the `OpenMaix-V` simulator; 2 RMSNorm graphs have known `sqrt`/`recip` ULP diffs) plus self-compiled board micro-benchmarks for head fusion, multi-engine overlap, multi-block bursts, and single-layer ablations. Host simulation covers 89 cases across 29 configurations in 15 categories, and all 21 published CRCs matched.

In Level 0 we met the units that move data, multiply matrices and coordinate cores on Maix-V. Now imagine writing an inference engine. Sometimes the model needs 32 matrix products. Other times it can pass the input straight to the next layer. You might write something like this.

```python
def choose(flag, x, w):
    if flag:
        for _ in range(32):
            x = x @ w
    return x
```

**When flag is zero, does the chip actually skip those 32 products?** Computing both paths and selecting the right answer would also pass a correctness check. We need to understand how a program chooses a path, then time both paths on the board.

A compiler turns these lines into actions the chip can perform. First we’ll follow a small loop through our own compiler to see how it becomes instructions. Then we’ll return to the matrix experiment on the board.

## 1. How does a unit know what to do?

The matrix unit from Level 0 needs a configuration. Think of a configuration write as a sentence. Write this value to this address on this unit. An instruction set architecture (ISA) specifies how to express that sentence in numbers. Our first example is LDI, a 64-bit instruction that writes an immediate value.

Run this from the project root to split the word into fields. Bit zero is the least significant bit.

```sh
python3 -m tools.control unpack 0x12345678001203a1
```

The low byte `0xa1` selects LDI. Bits 8–12 select unit 3, bits 16–23 select address 18, and the top 32 bits hold `0x12345678`. Change the address to 19. What changes in the word?

Address 19 gives `0x12345678001303a1`. Only bit 16 changes.

[Check all 16 encodings](opcodes.en.md) · [Assemble and trace a branch](flow.en.md) · [Read an execution timeline](prof.en.md)

## 2. How does a compiler change the path?

Configuration tells a unit what to do. A jump determines what runs next. BRANCH_Z goes to a target when a register holds zero. JUMP transfers control directly. A target earlier in the program can start another iteration.

To make both paths easy to check by hand, replace the matrix products with addition and reduce the loop to four iterations.

Open [counter.ctrl](../examples/counter.ctrl). What will `value` be at the end? Our compiler accepts a small subset of Python syntax. It reads the syntax tree without executing the source file. Run these commands from the repository root for assembly, little-endian words and local results.

```sh
python3 -m tools.controlc examples/counter.ctrl
python3 -m tools.controlc examples/counter.ctrl --emit hex
python3 -m tools.controlc examples/counter.ctrl --emit run
```

Start at 42 and add 3 four times to get **54**. Change `flag` to 0 and recompile. Each iteration adds 7 instead, giving **70**. Which BRANCH_Z ends the loop and which one picks the increment?

Replace `nop(16)` with `bypass(16)`. The programs have equal length and differ only in one jump target. One visits 16 NOPs each time, the other jumps past them. Four iterations give 64 visits versus zero, with the same final value.

```sh
python3 -m tools.loop_matrix > /tmp/loop_matrix.csv
cmp /tmp/loop_matrix.csv examples/loop_matrix.csv
```

The table covers four lengths, five trip counts and two paths. At 400 NOPs and 64 iterations, both programs contain 407 words. One visits 25,600 NOPs and the other visits none. The table counts local instructions. Timing on a board is a separate measurement.

The compiler accepts unsigned 32-bit assignments and copies, wrapping addition of a constant, nonzero tests, counted loops and the two built-ins above. Limits are 24 variables, six nesting levels, 4,096 words and a conservative bound of 100,000 steps. [controlc](../tools/controlc.py) emits assembly. [dispatch](../tools/dispatch.py) resolves labels and encodes words.

### How much does one jump change the file?

Take a single trip through the loop. One program uses `nop(100)`, the other uses `bypass(100)`. Will the second file be 800 bytes smaller?

Both files occupy **1,747 bytes**. All 100 no-ops stay in place. Only byte 761, counting from zero, changes from 1 to 101. The jump advances 101 words instead of one, crossing exactly 100 no-ops.

The compiler turns the loop into instructions. Our [packaging code](../optional/link_pair.py) puts the compute and I/O streams into a single file and records their offsets and lengths. The streams meet at a barrier before completion is signaled. The file declares an input and an output, but the program writes no numerical result.

Install `onnx==1.17.0` and `flatbuffers==25.2.10` on a computer. From the repository root, rebuild both files in memory, verify their full SHA-256 digests and locate the changed byte. Add `--out pair` to save them in a new directory.

```sh
python3 -m optional.link_pair
```

Each file completed one synchronous call on a MaixStation test board. We can now send our own compiled loop to the chip. To measure what skipping real work saves, return to the matrix products at the start of this chapter.

> Keep this exercise offline. A later check using a previously working graph timed out on the test board. The logs do not identify the cause. Rebuilding the files and comparing their hashes does not require a device.

## 3. Verifying conditional paths and sync offline with OpenMaix-V

With our own control-flow compiler ready, we can verify the opening conditional-branch and loop paths directly on OpenMaix-V's host simulator without any external compiler.

### Work out both answers by hand

Choose a weight matrix that rotates each row one place to the right. Start with `[1, 2, 3, 4]`. One product gives `[4, 1, 2, 3]`, two give `[3, 4, 1, 2]`. After 32 products those four numbers would return to where they started, so we widen the matrix so `flag=1` and `flag=0` always produce distinct outputs.

OpenMaix-V's self-contained compiler and local simulator check conditional branching, loops, and shift cases offline (**host simulation only**, not board timing; see [maix-bench](maix-bench.en.md) for all 15 classes / 29 configs):

```sh
python3 bin/maix-bench conditional --out /tmp/cond29
python3 bin/maix-sim graph-trace /tmp/cond29/loop0/model.axmodel --control 100
python3 bin/maix-bench shift branch_skip
```

The scheduler solves two problems. Branches and jumps (BRANCH_Z and JUMP) choose what this core does next. Synchronization and barriers (SYNC and BARRIER) determine when another core can proceed.

## 4. What if the work has to be done?

An inference engine computes projections, attention and normalization in every layer. We can distribute that work across cores, fuse repeated calls, and overlap data transfers with computation.

![Level 1 Core LLM Operators and Board Scaling Flow](assets/level1_flow.en.svg)

<!-- unit-timing -->
<a id="unit-time"></a>

### What do fewer trips to the chip buy us?

We can test the value of batching with independent attention heads. The original self-compiled graphs process a subset of heads per call. The new self-compiled graphs loop over the same heads on the chip. Each of the three operations has one fixed synthetic input. Both paths must produce the same bytes. Before each call, we fill the output buffer with the bitwise complement of the expected result and flush it. We time only the synchronous call. We then check the guards and compare every output byte after readback. A missed write now fails the check even if two consecutive calls should return the same result.

In one process, run three warm-up pairs and then 20 measured pairs, alternating which version runs first. For each operation, **sum the original calls** before comparing them with the single batched call. All times below are in microseconds.

| Work | Calls per pair (original / batched) | Original median / P95 | Batched median / P95 | Median paired saving |
|---|---:|---:|---:|---:|
| Rotation | 5 / 1 | 649.90 / 682.83 | 165.85 / 178.21 | 489.31 |
| Scores | 2 / 1 | 325.73 / 413.42 | 182.40 / 249.83 | 148.67 |
| Weighted values | 4 / 1 | 627.44 / 739.21 | 201.85 / 243.71 | 422.40 |

Subtract the two medians in the first row. Why does the result differ from 489.31? Pairing preserves the order of measurements within each round. Subtract within each pair first, then take the median to estimate the typical saving per round. The batched version was faster in all 20 pairs for each operation.

Sum the three differences by round and take the median. That gives 1,072.146 microseconds. Across 36 layers and 80 positions, the predicted saving is 3.088 seconds. In a separate test on the same board with one run per version of the same short prompt, these three operations took 4.792 and 1.691 seconds of synchronous time, a saving of 3.101 seconds. This estimate covers only those calls. End-to-end time also includes packing, cache maintenance, guard checks and readback.

Run this standard-library command from the project root to verify rounds, order, call counts and output sizes in the [paired measurements](../data/timing/head_pairs.txt) and recompute the differences.

```sh
python3 -m tools.pair_audit
```

### Separate weight transfers from matrix work

After batching, where does the time go? Consider the gate and up projections. Each of four cores processes 38 tiles in five passes along the input dimension. Each pass reads 37,376 bytes of weights, scales and zero biases, for a total of 28,405,760 bytes. Hold the shape and weight package fixed and change the work inside the graph.

- **Combined** computes the current tile while fetching more weights.
- **Transfer** keeps weight transfers and output stores and removes the matrix products. Checking the output catches store errors. It cannot confirm how many bytes crossed the external bus.
- **Compute** fetches the first weight tile and reuses it for the same 190 matrix passes per core. Each graph has its own expected output.

Rotate the order of the three graphs in one process. Record each first call, warm up twice more, then measure 30 rounds. Times are in microseconds.

| Four-core graph | First | Median | P95 |
|---|---:|---:|---:|
| Combined | 810.875 | 531.8125 | 600.916 |
| Transfer | 578.125 | 459.979 | 523.750 |
| Compute | 599.917 | 507.6875 | 549.167 |

How much longer does the combined graph take than the compute graph? All 30 paired differences are positive, with a median of 27.146 microseconds. Against the transfer graph, all 30 differences are positive too, with a median of 71.8545 microseconds. Adding the two control medians gives about 968 microseconds, well above the combined time. Computation and transfers can overlap. Both controls include launch, synchronization and output stores. These differences cannot isolate a fixed engine latency.

In a separate process, a four-core graph runs normalization, gate and up projections, SwiGLU, down projection and residual addition. We alternate the contents of shared scratch space before each call to catch dependencies on earlier results. The first call took 1,026.792 microseconds. After three warm-ups including that first call, 200 measurements gave a median of 673.8545 microseconds and a P95 of 689.792. Calling this graph once per layer for 36 serial layers would take about 24.26 milliseconds for this part alone. At 60 tokens per second we have 16.67 milliseconds per token. Combining layers changes the overhead and calls for another measurement.

Run `python3 -m tools.engine_audit` to verify order, counts, times and summaries for the [rotating tests](../data/timing/probe.txt) and the [feed-forward graph](../data/timing/mlp.txt).

### How can we time a short instruction?

A timer around a synchronous call may see more variation from the runtime than from a single addition. Repeat the same sequence once and 65 times, keeping the input, output and transfers fixed. Run an empty loop at the same two counts. Subtract the empty-loop difference from the difference between the long and short runs, then divide by 64. This estimates the incremental cost of one iteration on this board. For eight dependent additions per iteration, divide again by eight to estimate the mean cost per step of that chain. The time spent waiting also depends on the outstanding work.

Check the answers before timing. Of 98 self-compiled synthetic graphs, 80 matched the reference byte for byte on the first pass. Three groups of six needed attention. The layout reference assumed the wrong element width. For 1 and 4, reciprocal returned the FP32 value immediately below the ordinary division result. The six graphs taking 16 bytes per row failed execution checks and were excluded from timing. Check element positions for the first group, identify the reference source for the second and leave the third group without timings.

The corrected reference transposes a 16×16 tile of two-byte elements. All six layouts matched. A separate process checked reciprocal against the two exact board FP32 words. The board passed 86 regular graphs and six reciprocal graphs. One first call, two further warm-ups and 30 measured rounds per graph gave 3,036 calls. The starting point advances by one each round, so most neighbors stay the same. Both lengths of an operation run in the same process.

Each cell below is the long graph median minus the short graph median, divided by 64, in microseconds including loop overhead. Columns count FP32 elements. For the last three rows the byte count is four times the column heading. Each iteration reuses the input and waits for completion before issuing the next job.

| Operation | 128 | 512 | 4096 |
|---|---:|---:|---:|
| add | 0.429 | 0.479 | 0.911 |
| mul | 0.418 | 0.430 | 0.958 |
| fma | 0.439 | 0.496 | 1.131 |
| sqrt | 0.450 | 0.427 | 0.939 |
| recip | 0.433 | 0.434 | 0.924 |
| sum | 0.526 | 0.968 | 5.095 |
| squares | 0.548 | 0.967 | 5.097 |
| silu | 0.536 | 0.504 | 0.990 |
| sigmoid | 0.482 | 0.553 | 1.070 |
| exp2 | 0.465 | 0.548 | 1.048 |
| log2 | 0.476 | 0.471 | 1.072 |
| scale4 | 0.397 | 0.413 | 0.998 |
| scale128 | 0.447 | 0.420 | 0.967 |
| prefix | 0.445 | 0.388 | 0.938 |

For a paired estimate, subtract the empty-loop difference in the same round, divide by 64, then take the median over 30 rounds. At width 4096, sum and sum of squares cost 4.761 and 4.700 microseconds respectively. Every difference was positive. Reciprocal ran separately and has no paired control. The short empty graph had a median of 122.917 microseconds including a 544-byte read, a 512-byte write and barriers. It cannot stand in for a universal launch time.

### Why extend the branch test to 1025 iterations?

In the short experiment, eight dependent additions gave a median of −0.260 microseconds per iteration after subtracting the empty loop. To resolve small differences, we changed the two counts from 1 and 65 to 1 and 1025. Within each round, divide the long minus short time by 1024. Then subtract the matched control and divide by eight test units. The second column shows the median per iteration. The last column shows the adjusted median per unit with the third and 27th observations in sorted order (P10 and P90). They describe variation across the 30 rounds.

| Test | µs per iteration | Control | ns per unit [P10, P90] |
|---|---:|---|---:|
| empty | 0.427 | — | — |
| nop | 0.441 | empty | 1.69 [-1.73, 5.59] |
| add | 0.438 | empty | 1.00 [-0.76, 6.28] |
| independent | 0.451 | empty | 3.13 [-2.20, 6.57] |
| load | 0.499 | empty | 9.94 [2.17, 13.65] |
| store | 0.472 | empty | 5.77 [1.36, 9.56] |
| branch | 0.447 | nop | 1.09 [-3.21, 4.55] |
| taken | 3.909 | nop | 434.50 [428.64, 444.65] |
| jump | 3.951 | nop | 437.99 [428.19, 446.70] |
| dual | 0.472 | empty | 46.81 [15.46, 68.20] |
| barrier | 0.470 | dual | 0.32 [-3.20, 2.01] |
| local | 0.457 | dual | -2.20 [-4.55, 1.37] |

The branch tests also execute eight NOPs per iteration, so use nop as the control. The conditional branch falls through in branch and is taken in taken. Jump is unconditional. Each taken transfer costs about 435–438 ns in this test. Dual runs a loop on both lanes and counts a whole iteration as one unit. Barrier joins the lanes eight times. Local writes and waits for 1 in the same local slot eight times. Both ranges relative to dual cross zero. Load and store each access a fixed 32-bit word. Independent distributes eight additions across different registers. Here the short empty graph had a median of 155.8 microseconds, about 30 above several other short graphs. Rankings separated by a few nanoseconds are sensitive to the control.

### How much does one more read cost?

In the same run, read the same address once or 65 times and write back just once at the end. The median of the paired differences divided by 64 includes loop control, transfer issue and waiting.

| Bytes per read | 32 | 512 | 16384 | 65536 | 98304 |
|---|---:|---:|---:|---:|---:|
| Increment (µs) | 0.412 | 0.511 | 1.116 | 2.877 | 3.936 |

Repeated reads from one address cannot predict multicore streaming throughput. Measure the effect of extra engines directly. In a separate four-core experiment seven graphs rotated in one process for 30 measured rounds after three warm-ups including the first call. Each core started with one transfer and one compute engine. Gate and up used two of each in the new graph. QKV used two transfer and four compute engines. The shapes match, with different synthetic weights and a separate reference for each graph.

| Four-core task | Original median / P95 (µs) | More engines median / P95 (µs) | Median paired saving |
|---|---:|---:|---:|
| Gate and up | 551.77 / 572.54 | 517.46 / 539.50 | 6.51% |
| QKV | 310.69 / 331.75 | 272.08 / 297.21 | 12.82% |

Both improved in all 30 rounds. Three more graphs retain the main transfers or reuse the first weight tile. Median times were 405.44 µs for two transfer engines on gate and up, 378.04 µs for two compute engines there and 221.77 µs for four compute engines on QKV. Use the paired results above to choose between complete graphs. Multiplying the single-engine rate by the engine count ignores shared waits and contention.

Recompute from the [regular graphs](../data/timing/unit.txt), [reciprocal](../data/timing/recip.txt), [control and transfer](../data/timing/ctrl.txt) and [multi-engine](../data/timing/multi.txt) records with the following commands.

```sh
python3 -m tools.unit_audit
python3 -m tools.control_audit
python3 -m tools.engine_audit
```

Keep the samples, shape, core count and timing boundary with each result. If a difference is comparable to the variation in the samples, the experiment cannot resolve it. Clamping a negative estimate to zero hides that uncertainty.

### Does moving more tiles per transfer help?

Each of two transfer engines now fetches two tiles at a time, 373,760 bytes per engine. Four compute engines work in parallel and the inner loop takes fewer jumps. Put the two original graphs and six new graphs in one process. Use three warm-ups per graph and measure 30 rounds with rotating starts. Shapes match, synthetic weights differ, and each output is checked byte for byte against its own reference.

| Four-core task | Original median / P95 (µs) | New median / P95 (µs) | Median paired saving |
|---|---:|---:|---:|
| Gate and up | 534.5 / 657.1 | 330.6 / 422.3 | 38.42% |
| QKV | 299.3 / 362.6 | 222.0 / 271.7 | 26.10% |

Both improved in every round. Transfer size, engine count and branch frequency changed together, so the experiment cannot assign the full saving to any one change. To estimate the cost of 26 more tiles, subtract the smaller workload from the larger one in each round. Going from 12 to 38 tiles per core adds 19,435,520 bytes across four cores. The median difference fell from 236.67 to 105.90 microseconds. Two sizes cannot establish the same slope for larger matrices.

Measure coordination separately. Each core reads 128 bytes written by its neighbor in the last round, alternating between two buffers. After writing, each core publishes progress and waits for all four before moving on. Repeat four times per layer. In one process, the one-layer and 36-layer graphs took 128.40 and 248.44 microseconds at the median. Subtract within each round and divide by 35. Each additional layer took a median of 3.36 microseconds including reads, writes, publication, waits and the loop jump. All 66 calls returned the expected bytes. Data returns to its original position every four rounds, so reading identical bytes too early can go undetected.

Run `python3 -m tools.burst_audit` to recompute the [large transfers](../data/timing/zb8times.txt) and [four-core synchronization](../data/timing/sync8times.txt).

### Can we measure the extra cost of writing the same configuration address?

A single core takes the square root of 128 numbers. Before starting the operation, each loop iteration issues eight identical instructions. Try a no-op (NOP), an immediate write (LDI) and a register write (MV) to the same configuration address. Run each variant for one and 1,025 iterations. Three more graphs pad the command payload to 2, 8 and 16 KiB. Record each first call separately, warm up twice and rotate the starting graph over 30 rounds. All 297 calls passed the 512-byte output and guard checks.

In each round, subtract the short run from the long run and divide by 1,024. This gives the cost of one more iteration including loop control. Subtract the corresponding NOP result and divide by eight to obtain the difference per instruction. P10 and P90 are the third and 27th observations in ascending order.

| Operation | Median per iteration (µs) | Median difference per instruction vs. NOP (ns) | P10 to P90 (ns) | Positive rounds |
|---|---:|---:|---:|---:|
| NOP | 0.460 | baseline | — | — |
| LDI | 0.458 | −0.13 | −4.87 to 1.81 | 12/30 |
| MV | 0.454 | −0.65 | −4.95 to 3.24 | 10/30 |

Both ranges span zero. This test cannot resolve the extra cost of repeated writes to one address or estimate the total cost of writing different addresses in a complete graph. Padding the payload to 2, 8 and 16 KiB changed the paired median time by −0.10, 3.71 and 1.77 microseconds relative to the original one-iteration graph. All three ranges span zero as well. Run `python3 -m tools.setup_audit` to check the [individual rounds](../data/timing/cfg9.txt).

### How much time does parallel attention save across four heads?

Four query heads share one set of keys and values. Each group transposes the value matrix once before processing the four heads. One baseline processes the heads in sequence. Another does the same work after copying four sets of constants, matching the preparation in the parallel graph. The parallel graph assigns one head to each of four CONV engines. It combines four rows into a 512-element vector for elementwise work and splits some reductions and scaling across four TENG engines. All six single-core graphs share the same inputs with 14 valid positions.

Measure one group and nine groups for each variant. In each of 30 rounds, subtract the one-group time from the nine-group time and divide by eight. Times are in microseconds.

| Each additional group | P10 | Median | P90 |
|---|---:|---:|---:|
| Serial | 62.98 | 66.23 | 67.70 |
| Serial with constant copies | 64.42 | 66.37 | 68.81 |
| Parallel | 16.23 | 18.65 | 19.80 |

The parallel graph saved a median of 48.21 and 47.53 microseconds against the two serial baselines when paired within rounds. It was faster in all 30 rounds. Each call checked 1,024 bytes. Repetition overwrites the same locations, so a matching final output cannot verify every write. A full layer has two groups per core and overlaps some work with weight transfers. The single-core difference alone cannot predict the time for a full graph.

The same process rotated through three four-core single-layer graphs with synthetic weights at position 13. Median times for the original graph, larger transfers and added prefetch were 1,082.4, 835.1 and 795.4 microseconds. Prefetch saved a paired median of 40.13 microseconds relative to large transfers alone. Each call refilled scratch space and rewrote the same cache row with identical values. Only outputs and guard areas were checked. Run `python3 -m tools.group_audit` to check [297 calls across nine graphs](../data/timing/blocks9.txt).

### How much time can we save on computation and transfers?

Isolate rotation, activation and residual addition from the projections. Each single-core graph repeats a stage once or nine times. One repetition covers all work of that kind for one core in a layer. Subtract within each round and divide by eight. This includes the outer loop jump. Inner loops are unrolled. The parallel variants process four query pairs, two gate and up pairs or four residual tiles at once. Handle any tail separately. Calculate savings within each round before taking the median.

| Work per core | Serial (µs) | Parallel (µs) | Paired saving (µs) | Faster rounds |
|---|---:|---:|---:|---:|
| Normalize and rotate eight query and two key heads, convert two value heads | 23.12 | 10.81 | 12.50 | 30/30 |
| Gated activation for 19 pairs | 17.78 | 9.85 | 8.50 | 30/30 |
| Two residual additions of five tiles each | 4.48 | 2.03 | 2.79 | 28/30 |

Two RMS normalizations of width 2,560 together took a median of 11.30 microseconds. Each graph checks the final write only. Computation overlaps transfers in a full layer, so these times do not add up to a layer time.

Next, use two transfer engines on each of four cores to read synthetic weights without matrix operations. Each engine requests 373,760 bytes per transfer, with a half-size final transfer in the 38-tile graph. At 12, 38, 76 and 152 tiles per core, median synchronous call times were 192.9, 297.5, 462.8 and 771.4 microseconds. Dividing the increase in requested bytes by the paired median time difference gives 183.0, 172.5 and 184.3 GB/s for successive sizes. The largest graph requested 104,652,800 bytes more than the smallest. The median difference of 579.75 microseconds corresponds to 180.51 GB/s. Simulated addresses covered the entire weight range. The board output comes from a separate input and cannot establish actual memory traffic. Run `python3 -m tools.block_audit` to check [660 calls across 20 graphs](../data/timing/blocks20.txt), including two comparisons that also compute projections.

### Can two timings establish memory bandwidth?

Try a different schedule. Use two transfer engines per core across four cores with unrolled commands. One graph reads 23,920,640 bytes and another reads 95,682,560 bytes. Give each core a contiguous range, then try interleaving the ranges. The first two timing columns show medians over 30 rounds. For the last column, subtract within rounds before taking the median.

| Bytes per engine per transfer | Small (µs) | Large (µs) | Paired difference (µs) |
|---|---:|---:|---:|
| 373,760 | 344.9 | 576.9 | 233.67 |
| 747,520 | 264.3 | 565.0 | 298.21 |
| 747,520, interleaved | 247.5 | 561.0 | 317.06 |
| 1,495,040 | 245.3 | 559.8 | 315.42 |

The first row is slowest at both sizes and has the smallest difference. Dividing 71,761,920 bytes by 233.67 microseconds would give the highest apparent rate, 307 GB/s. Extra overhead on the small graph can also shrink this difference. Two points cannot separate the effects. Each engine checks only the first and last 32 bytes of its final block. Include input sizes, original timings and check coverage when reporting these results.

In the same process, four-core projection graphs read weights and compute once or twice with the same input. They write the output only at the end. The commands are unrolled, with four tiles in parallel and any tail handled separately. Subtracting one pass from two gave median differences of 149.56 microseconds for gate and up, 108.98 for down, 44.42 for the attention output and 50.90 for query, key and value. Separate graphs cannot establish where a full graph spends its time. The cache experiment writes four rows totaling 1,024 bytes per core at fixed offsets, then reads 128 KiB per core. Subtracting one repetition from nine and dividing by eight gave a median of 6.23 microseconds. Each call checks all 524,288 bytes returned across the four cores. Run `python3 -m tools.stream_audit` to recompute [594 calls across 18 graphs](../data/timing/blocks18.txt).

### Five output tiles per core. How many should go first?

Each of four cores has four convolution units. With a 4+1 split, only one unit works in the second group. A 2+3 split keeps several units busy in both groups and changes the time needed to fetch the second group of weights. Keep the input, weights and output order fixed. For each split, subtract the one-pass time from the two-pass time within each round, then compare splits.

| Projection | 4+1 (µs) | 2+3 (µs) | 3+2 (µs) | Rounds where 2+3 beat 4+1 |
|---|---:|---:|---:|---:|
| Down | 115.13 | 101.10 | 105.85 | 24/30 |
| Attention output | 49.96 | 38.58 | 44.94 | 23/30 |

The median savings for 2+3 were 18.21 and 16.62 µs. Subtracting the column medians gives different values because it loses the pairing. For Down, 4+1 also needs two batches of transfers for the first group, so this comparison includes a scheduling change. Adjacent computations can hide transfers in a full graph. Measure that graph separately.

To revisit read speed, repeat the same unrolled sequence one to three times over 47,841,280 bytes. At 373,760, 747,520 and 1,495,040 bytes per engine per transfer, the median extra time for pass two was 219.46, 208.81 and 204.77 µs respectively. For pass three it was 217.73, 212.83 and 212.96 µs. Halve the difference between three passes and one in each round. Dividing requested bytes by the median gives about 216, 226 and 227 GB/s. Check the first and last 32 bytes of the final transfer on both engines of each core, 512 bytes in total. Reusing addresses may hit a cache, so requested bytes cannot establish external memory traffic. Run `python3 -m tools.split_audit` to recompute [693 calls across 21 graphs](../data/timing/blocks21.txt).

### What does doubling the input width per pass save?

Keep four cores, five output tiles per core and a 2+3 split. Increase the input width per pass from 512 to 1,024. Down takes nine passes of 1,024 and a final pass of 512. The attention output projection takes exactly four passes. For each schedule, time one and two executions within the same round. Their difference estimates the cost of one more execution.

| Projection | Passes | Width 512 (µs) | Width 1,024 (µs) | Median paired saving (µs) | Faster rounds |
|---|---|---:|---:|---:|---:|
| Down | 19 → 10 | 97.81 | 90.10 | 8.39 | 21/30 |
| Attention output | 8 → 4 | 38.63 | 39.13 | 6.60 | 18/30 |

The two column medians for attention output suggest a slowdown of 0.5 µs, yet the wider version won most paired comparisons. To estimate combined savings, add the two savings within each round and take the median of the 30 sums. That gives **5.85 µs**. Only 16 rounds improved overall. P10 and P90 were −21.83 and 26.96 µs. Adding the two median savings in the table gives 14.99 µs and loses the pairing across projections.

Width also changes weight packing and accumulation order. Requested weight bytes per execution fell from 14,202,880 to 14,110,720 for Down and from 5,980,160 to 5,939,200 for attention output. In a separate synthetic example, a single pass of 1,024 differed from the sum of two passes of 512 in 89 of 128 values. Each width has its own expected output. The board test checked the full output against that reference and inspected the guard regions on every call. Run `python3 -m tools.width_audit` to recompute [264 calls across eight graphs](../data/timing/wide8.txt).

### How much work overlaps weight reads within a layer?

Run three synthetic workloads on four cores, with one and two layers for each. Keep 22 barriers per layer so that the two instruction streams on each core meet at the same points. Each layer requests 57,559,040 bytes of weights. The names, order and sizes of the weight reads between barriers match across workloads. Within each round, subtract the one-layer time from the two-layer time to reduce the impact of fixed call overhead. The table summarizes 30 paired differences in microseconds.

| Work retained per layer | P10 | Median | P90 |
|---|---:|---:|---:|
| Full layer including attention, normalization, activation and cache updates | 383.67 | 399.94 | 414.75 |
| Four projections with fixed input | 322.79 | 340.92 | 351.83 |
| Weight reads with barriers | 237.58 | 251.08 | 270.96 |

Compare these differences within each round. The four projections took 89.85 µs longer than reads alone. The full layer took 60.92 µs longer than the four projections and 149.77 µs longer than reads alone. These are medians. Computation can overlap reads, and removing a stage changes waits, control instructions and other transfers. The differences cannot isolate the cost of a single instruction. The read case reached 229.24 GB/s in requested bytes.

Each call checked 10,240 output bytes and the guard regions. The full layer rewrote the same cache row at position 13 without a separate cache comparison in this timing test. The projection case returned the final Down output. The read case sampled only the first 1,024 and last 1,536 bytes of the final three Down weight tiles on each core. Run `python3 -m tools.layer_audit` to recompute [198 calls across six graphs](../data/timing/layer6.txt).

### How much time does prefetching or reusing weights save?

Each experiment used four graphs with synthetic inputs. Within a round, subtract the one-layer time from the two-layer time for each schedule. Then subtract the new result from the baseline. Positive values mean savings. Times are microseconds per additional layer across 30 paired rounds.

| Change | Baseline median | New median | Median paired saving | P10 to P90 saving | Faster rounds |
|---|---:|---:|---:|---:|---:|
| Prefetch some weights earlier in a full layer | 396.73 | 393.06 | 6.17 | −21.54 to 26.92 | 17/30 |
| Reuse local weights for four projections | 343.63 | 247.75 | 101.52 | 76.58 to 118.75 | 29/30 |

Earlier reads saved a median of 12.67 µs for the one-layer graph and 16.40 µs for two layers within matched rounds. Savings for an extra layer varied too much to establish a consistent gain.

The second experiment fixed the projection inputs. Each core loaded three local buffers with the first 40, 57 and 40 packets of the same weight array. Each packet held 37,376 bytes. Computation began after the first barrier. Every layer kept the same compute order and 22 barriers while reusing these packets. This also removed transfer setup and wait instructions inside each layer. The experiment tests how reads interact with computation. Real layers require different weights.

Every call checked the expected output for its graph and the guard regions. Full-layer timing left the cache unchecked. Run `python3 -m tools.reuse_audit` to recompute timing statistics for 132 calls each for [prefetching](../data/timing/shift4.txt) and [reuse](../data/timing/calc4.txt).

### How can four compute units share five output tiles?

Each core computes five tiles of 128 rows for both the output and down projections. The baseline processes two tiles and then three. The final version computes four tiles together and splits the fifth along the input dimension. Each unit accumulates its own segment. The four partial sums combine as `(v0 + v1) + (v2 + v3)`. Each pass covers 512 inputs.

| Projection per core | Passes per unit for the fifth tile | Parallel passes in the original two batches | After splitting |
|---|---|---:|---:|
| Output | 2, 2, 2, 2 | 8 + 8 | 8 + 2 |
| Down | 5, 5, 5, 4 | 19 + 19 | 19 + 5 |

The first four down tiles run while the core reads some weights for the next layer. This keeps a large read out of the final five passes. Splitting changes the order of floating-point addition and requires a separate reference. In the synthetic single layer, 197 of 2,560 outputs differed from the baseline. A reduced case with identical outputs would miss that distinction.

| Four-core schedule | Median µs per extra layer | Median paired saving over baseline in µs | Faster rounds |
|---|---:|---:|---:|
| Baseline | 398.58 | — | — |
| Earlier reads, simultaneous port starts and partial loop unrolling | 368.62 | 32.40 | 30/30 |
| Also split the fifth tile and reschedule the last reads | 346.50 | 54.31 | 30/30 |

Within each round subtract the one-layer time from the two-layer time. The final version saved a median of 22.71 µs over the middle version and won 28 of 30 rounds. Every call checked its own 10,240 output bytes and guard regions. This run rewrote position 13 in the same cache slot without a separate cache check. Run `python3 -m tools.pack_audit` to recompute [198 calls across six graphs](../data/timing/pack6.txt).

### Does a faster small graph work at full scale?

Splitting the fifth tile was fastest on the synthetic inputs above. With real weights, both runs of the 36-layer graph stopped at the final hidden state check at position 1. The second run added row checks. All 576 BF16 key and value rows for that position matched the split reference. Of the 2,560 FP32 hidden values, 15 differed, with a maximum absolute difference of about 0.0000229. BF16 can hide smaller differences in earlier layers. The first affected layer is unknown. Neither run reached the continuous generation timer.

The next three schedules keep the original summation order. Within each round, subtract the one-layer time from the two-layer time, then compare schedules. Positive differences mean more time.

| Synthetic inputs on four cores | Median µs per extra layer | Median paired increase over A in µs | Rounds faster than A |
|---|---:|---:|---:|
| A Earlier reads, simultaneous port starts and some loop unrolling | 360.71 | — | — |
| B Different read timing, more parallel vector operations and less unrolling | 387.94 | 29.54 | 2/30 |
| C As B, with direct projection writes to the destination and some unrolling restored | 385.06 | 18.00 | 4/30 |

The medians of C and B differ by 2.88 µs. Taking differences within each round first gives a median saving of 5.83 µs for C over B, with C faster in 17 of 30 rounds. Several changes went into each schedule, so the data cannot isolate the effect of any one change. All six graphs checked outputs and guards on each call. This run rewrote position 13 in the same slot without a separate cache check. Run `python3 -m tools.shifts_audit` to recompute [198 calls](../data/timing/shifts6.txt).

### What happens when we change one scheduling choice at a time?

Keep A as the baseline and retain its loop unrolling for the down projection. Test three alternatives, each changing one scheduling choice. Run one and two layers per variant, rotating which of the eight graphs runs first. Within each round, compute the time for one additional layer and subtract the corresponding time for A. Positive numbers mean extra time in microseconds.

| Change from A | Median paired difference over 60 rounds | First 30 | Last 30 | Rounds faster than A |
|---|---:|---:|---:|---:|
| Write projection results directly to the destination | +12.73 | +11.90 | +15.06 | 15/60 |
| Parallel vector work for normalization and gated activation | +7.90 | +6.77 | +10.96 | 18/60 |
| Change only the timing of weight reads | +9.40 | +13.02 | +7.46 | 18/60 |

All three variants preserved the outputs. A remained the preferred schedule in this run. Direct writes removed copies while adding address updates and conditional branches. The first row therefore cannot establish the cost of a single address update. Every call checked the output and guard regions. The run rewrote position 13 in the same slot without a separate cache check. Run `python3 -m tools.ablation_audit` to recompute [504 calls](../data/timing/ablate8.txt). The script reports savings, so its differences have the opposite sign to this table.

## 5. Build an operator yourself

Start at 01b. Compute the two-token projection by hand and compare all four outputs with the program. Then follow steps 03 and 04 to export, compile and run the graph. To explore how a model could accidentally see a future token, begin at 01a.

| Step | Stage & Goal | Guide | Commands & Scope |
| :---: | :--- | :--- | :--- |
| **01a** | **Causal Attention & Future-Leak Anti-Example**: 16-line stdlib Python 2-token causal attention; mutate token 2's `V` to prove token 1 stays unchanged, then remove the mask to observe future leakage | [docs/causal.en.md](causal.en.md) | `python3 guide.py check examples/attention.json` |
| **01b** | **Minimal LLM Projection Slice (Q/K/V/FFN MatMul)**: 16-line stdlib Python projecting two 3-dim tokens to 2 dims and hand-checking `[[0,-2],[7,1]]` (bias included for teaching) | [docs/first.en.md](first.en.md) | `python3 guide.py check examples/linear.json`; `python3 guide.py check examples/wrong_layout.json` (expects exit `2`) |
| **01c** | **RoPE / SwiGLU / GQA Three Shape-Preserving Pitfalls**: Verify half-split vs. adjacent RoPE pairing, swapped gate/up branches, and contiguous vs. modulo 32Q/8KV grouping | [docs/gates.en.md](gates.en.md) | `python3 llm_ops.py` |
| **02** | **Verify 3 Core LLM Ops & CPU Baseline**: Verified CPU checks + nanosecond timing for Projection / RMSNorm / Causal Attention at `1/16/32 × 32` (CPU ref, not NPU speed) | [docs/bench.en.md](bench.en.md) | `python3 bench.py --warmup 5 --runs 30` |
| **03** | **Export ONNX Contract & SHA-256**: Export the projection slice as `Gemm` ONNX + `X.f32le`/`Y.f32le` + SHA-256 manifest (zero-device checkpoint) | [docs/onnx.en.md](onnx.en.md) | `python3 optional/export_linear.py linear_demo` (optional deps, new dir); `python3 optional/check_linear.py linear_demo` |
| **04** | **Self-Compile, Simulate & Board Bring-Up**: Walk the OpenMaix-V compiler, local simulator, client runner, and four-layer mismatch debugging checklist | [docs/run.en.md](run.en.md) | `python3 guide.py lookup compiler.control`; `python3 guide.py lookup sim.flow` |
| **05** | **Quantization Error & Honest Timing**: Inspect 4-bit outlier distortion and aggregate latency with warmup and failure counts preserved | [docs/lab.en.md](lab.en.md) | `python3 lab.py quantize examples/weights.json`; `python3 lab.py timing examples/timing.json` |
| **06** | **Isolate Bottlenecks from Timelines**: Decompose total span, union coverage, and exclusive DDR swap time (*synthetic trace*) | [docs/trace.en.md](trace.en.md) | `python3 trace_summary.py synthetic examples/trace.json` |
| **07** | **Double-Buffering & Overwrite Hazards**: Compare clean 2-slot overlap against a missing dependency that triggers hazard `A [6,8)` | [docs/schedule.en.md](schedule.en.md) | `python3 schedule.py examples/two_slots.json`; `python3 schedule.py examples/overwrite_hazard.json` |
| **08** | **Deep Dive · Maix-V Hardware & Splitting**: Per-core resources, OCM reuse, and output-channel vs. K-dimension splitting | [docs/map.en.md](map.en.md) | `python3 guide.py lookup schedule.overlap`; `python3 guide.py search "buffer A"` |
| **09** | **Deep Dive · Back to a Full Transformer Block**: Connect RMSNorm, QKV/O projections, causal attention, KV byte budgets, and speculative verification | [docs/llm.en.md](llm.en.md) | `python3 guide.py check examples/rmsnorm.json`; `python3 guide.py check examples/attention.json` |

> **OpenMaix-V Five-Tool Suite (`bin/maix-*`)**: Generate `model_cycle` step traces and tile schedules with [the assembler & simulator (`bin/maix-asm` / `bin/maix-sim`, docs/flow.en.md)](flow.en.md); run offline self-compiled checks across 15 categories / 29 configurations and benchmark your own graphs with [the benchmark suite (`bin/maix-bench`, docs/maix-bench.en.md)](maix-bench.en.md); drive MaixStation, PC stand-in, or local tile simulators through [the unified client (`bin/maix-client`, docs/client.en.md)](client.en.md); and analyze stalls, multi-core scaling, and regression diffs with [the profiler & SVG Gantt tool (`bin/maix-prof` / `prof.py`, docs/prof.en.md)](prof.en.md).

### Run the basic experiments with Python 3.10 or later

```sh
python3 guide.py check examples/attention.json
python3 guide.py check examples/linear.json
python3 llm_ops.py
python3 bench.py --warmup 5 --runs 30
python3 guide.py lookup "*"
python3 guide.py search RMSNorm
python3 lab.py quantize examples/weights.json
python3 lab.py timing examples/timing.json
python3 trace_summary.py synthetic examples/trace.json
python3 schedule.py examples/overwrite_hazard.json
```

The commands above use only the standard library. Run the next check separately. Each input has three values and each output has two, so the weights need two rows of three values. The example supplies three rows of two. Expect `weight must be [out,in]` and exit code `2`.

```sh
python3 guide.py check examples/wrong_layout.json
```

For the full test suite, install the [dependencies](../requirements.txt) in your active virtual environment first.

```sh
python3 -m pip install -r requirements.txt
python3 -B -m unittest discover -s tests -v
```

## Next, continue a story

You can now trace a branch, check an operator and measure when extra cores help. Put those operators together and the model can predict a token. When it predicts the next one, what can it reuse from the first pass? Find out in [Level 2 with stories260K](level2.en.md).

---

[Home](../README.en.md) · Previous: [Level 0 · Maix-V NPU architecture](level0.en.md) · **Current: Level 1 Index** · Next: [Level 2 · Start with stories260K](level2.en.md) · [中文](level1.md)
