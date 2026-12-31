# Level 0 · Maix-V NPU architecture

[Home](../README.en.md) · **Current: Level 0 · Maix-V NPU architecture** · Next: [Level 1 · The instruction set in detail](level1.en.md) · [中文](level0.md)

> Maix-V names the MaixStation platform generation. Neutron v7 is the NPU architecture. Usable memory depends on the board configuration and runtime. The control-word table combines independent experiments with published field descriptions. See the [opcode table](opcodes.en.md) for coverage.

---

## 1. Three-Layer Hardware View

![Maix-V (Neutron v7) Dual-Core Dataflow and Synchronization Overview](assets/cores.en.svg)

- **Off-Chip Memory & Precision**: Published platform specs list **LPDDR5/5X, 256-bit bus, up to 8533 Mbps, up to 128 GB** (`8533 Mbps` ceiling -> `273.056 GB/s` theoretical peak, `~3.93 ms` ideal sequential read per GiB; **actual MaixStation units may ship with `7500 Mbps` memory** due to supply constraints -> `240.000 GB/s` theoretical peak at 256-bit, `~4.47 ms` per GiB). Listed precision types: **INT4/8/16, FP4/8/16, BF16** and **256 equivalent TOPS**.
- **Multi-Core Modes & Per-Core Units**: Modes `NPU1` / `NPU2` / `NPU4` request 1, 2, or 4 cores (core count only, not physical core IDs). Each core has **4 × CONV, 4 × TENG, 2 × SDMA, 4 × DAU** (4-core arithmetic totals: `16 / 16 / 8 / 16`; unit counts are not issue widths).
- **On-Chip Storage & Coordination**: **Local OCM** serves intra-core reuse, **Shared OCM** serves cross-core exchange, and **SyncManager** coordinates explicit task dependencies.
- **Separating Core Count, Unit ID (`eu_id`), Opcodes & Descriptors**: (1) **Core count** (`NPU1/2/4`) requests a number of cores, not physical core IDs; (2) **Unit ID (`eu_id`)** routes a control word to a target unit (CONV/TENG/SDMA/DAU or special tags), still independent of physical core ID; (3) **Opcodes** group by low byte, and separate execution layers (such as chip-to-chip links) can reuse opcode values with different bitfield layouts—always check the execution layer; (4) **Descriptors** specify per-tile CONV weight formats, SDMA transfer modes, and TENG transforms, which remain toolchain- and model-format-specific.

---

## 2. Tracing One Projection Layer Across Three Execution Layers

Running an LLM projection slice `Y = X Wᵀ + b` (see [Level 1 · Step 01b](first.en.md)) on Maix-V spans three distinct layers:

1. **Operator Contract & Graph Layer (ONNX / OpenMaix-V Python Reference)**: Developers specify the mathematical op and tensor contract (`Gemm`, `[2,3] → [2,2]`), lock down expected outputs on the CPU reference, and hand the graph to the OpenMaix-V compiler and client tools (`bin/maix-asm` / `bin/maix-client`; see [Compile, Simulate & Run](run.en.md)).
2. **Compiler Tiling & EU Task-Stream Control Words (64-bit)**: The compiler tiles the op to fit OCM and emits **64-bit EU task-stream control words** (separate from upper-level dispatcher queue control words) to program unit registers and insert `SyncManager` dependencies.
3. **Heterogeneous Execution Units (CONV / TENG / SDMA / DAU)**: `SDMA` transfers tiles between off-chip DDR and OCM, `CONV` executes matrix/convolution workloads, `TENG` executes vector/tensor ops, and `DAU` serves its associated data path; channels overlap whenever dependencies permit (see [Double Buffering](schedule.en.md) and [Trace Profiling](trace.en.md)).

---

<!-- unit-timing -->
How much time do extra engines save on one chip? [The Level 1 experiments](level1.en.md#unit-time) separate weight transfers, matrix products and full calls.

## 3. Sixteen 64-bit task control words

Read the low byte first. For example, `0xa2` and `0x1a2` have the same low byte. The extra bit selects an update or a wait. This table lists 16 known operations in task streams. It excludes higher-level queue commands.

|Word|Low byte|Action|What to check|
|---|---|---|---|
|LDI|0xa1|Write a unit setting|Change the unit and address, then check the 32-bit value|
|SYNC|0xa2|Update or wait for a value|Compare the wait bit in 0xa2 and 0x1a2|
|WAIT|0xa3|Wait for idle units|Change the disable mask and check the encoded word|
|LDM|0xa7|Load on-chip data into registers|A count field of 1 in 0x1a7 selects two words|
|MV|0xa8|Transfer register settings|A count field of 1 in 0x20a8 selects two registers|
|ADD|0xab|Set or add values|Identify the immediate, target and source fields|
|NOP|0x00|Do nothing|Move EXIT and observe one or zero visits to two stored zero words|
|JUMP|0xa5|Jump|Change the target to obtain 42 or 99|
|BRANCH_Z|0xa6|Jump on zero|Set the condition to 0 or 1 to obtain 42 or 99|
|STM|0xac|Store register contents|Word offsets 4 and 5 select byte addresses 16 and 20|
|EXIT|0xad|Stop execution|An early exit preserves 42. Without it the result is 99|
|SLEEP|0xa4|Delay|Compare device cycle deltas|
|INTERRUPT|0xa9|Raise an interrupt|Verify event source and count|
|WAIT_AUTH|0xaa|Wait for a grant|Compare release time before and after grant|
|BARRIER|0xae|Wait for the group|Verify all participating cores arrive before continuing|
|SEMAPHORE|0xaf|Pass a permit|Track post and acquire on the same slot|

Our assembler generates 21 control words covering all 16 instructions in this table, matching every published sample bit for bit; six of them have also been checked against execution-unit task-stream samples. [Read about all 16 opcodes](opcodes.en.md).

Run `python3 -m tools.probes > pairs.json` for ten pairs of programs, encodings and traces. See the [experiments](flow.en.md) and [field references](opcodes.en.md).

---

## 4. Four Engineering Strengths for Local LLMs (With Boundaries)

1. **High Memory Ceiling (up to 128 GB LPDDR5/5X) + 256-bit Bus**: Enables local residency of 35B–95B+ sparse MoE models and long contexts (actual RAM, `7500 / 8533 Mbps` rate, and sustained bandwidth depend on board config).
2. **Multi-Precision Coverage (INT4/8/16, FP4/8/16, BF16)**: Balances low-bit weight compression against sensitive layers (check per-op dtype/scale support on target compiler).
3. **Explicit OCM + Independent SDMA Overlap**: Supports tiled reuse and double-buffering to hide off-chip DDR latency.
4. **Layered Verifiable Self-Built Toolchain**: Supports step-by-step error and timing isolation from Python CPU references, `bin/maix-asm` compilation, `bin/maix-sim` local step/device simulation, and Chrome Trace profiling to synchronous board calls via `client/npu_serve`.

## 5. Related Architecture, Verification Appendix & External Resources

- **[Dispatcher opcodes](opcodes.en.md)** · Operations, operand fields and examples for all 16 instructions
- **[Control-Word Encoding, Dual-Core Simulation & Step Traces (`bin/maix-asm` / `bin/maix-sim`, docs/flow.en.md)](flow.en.md)**
- **[Profiler & Standalone SVG Gantt Generator (`bin/maix-prof` / `prof.py`, docs/prof.en.md)](prof.en.md)**
- [Where a Matrix Multiply Travels: Per-Core Resources & Splitting](map.en.md)
- [Profiling Compiler Timelines to Isolate DDR Swaps & Idle Gaps](trace.en.md)
- [Double-Buffering Schedules & Avoiding Overwrite Hazards](schedule.en.md)
- [Public Resources](resources.en.md)

---

[Home](../README.en.md) · **Current: Level 0 · Maix-V NPU architecture** · Next: [Level 1 · The instruction set in detail](level1.en.md) · [中文](level0.md)
