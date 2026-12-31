# Where a Matrix Multiply Travels on Maix-V

[Home](../README.en.md) · [Level 1](level1.en.md) · Previous: [07 · Double Buffering](schedule.en.md) · **Current: 08 · Maix-V Hardware** · Next: [09 · Transformer Blocks](llm.en.md) · [中文](map.md)

Maix-V names the MaixStation platform generation. Neutron v7 is the NPU architecture. Usable memory depends on the board configuration and runtime.

![Maix-V (Neutron v7) Dual-Core Dataflow and Synchronization Overview](assets/cores.en.svg)

This diagram illustrates logical dataflow across two participating cores—not physical wires, port counts, or mandatory copies. Every compiled task runs only when inputs are ready, execution units are free, and output buffers are writable.

## Per-Core Resources

Multiplying per-core Neutron v7 unit counts by the active core mode yields arithmetic totals:

| Mode | Cores | CONV | TENG | SDMA | DAU |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `NPU1` | 1 | 4 | 4 | 2 | 4 |
| `NPU2` | 2 | 8 | 8 | 4 | 8 |
| `NPU4` | 4 | 16 | 16 | 8 | 16 |

`NPU2` requests two cores—not specific physical core IDs. Inspect compiler task traces before attributing work to specific units, and do not carry legacy vNPU numbering rules into Neutron v7 while the runtime mode table remains marked TBD.

## Two Splitting Options: Output Channels vs. K-Dimension

Using [examples/linear.json](../examples/linear.json) (`X[2,3]`, `W[2,3]`):
- **Split by output channel**: Core A reads `X` + `W[0]`; Core B reads `X` + `W[1]`. Inputs are reused and outputs require no cross-core reduction.
- **Split by reduction dimension `K`**: Each core computes partial dot products, requiring cross-core reduction (e.g., via Shared OCM) and adding bias exactly once. Frequently reused tiles fit Local OCM; overwriting a buffer still being read causes corruption (see [double-buffering lab](schedule.en.md)).

## Bandwidth & Capacity Orders of Magnitude

Published platform specs list LPDDR5/5X, 256-bit bus, up to `8533 Mbps`, up to `128 GB`: `8533 Mbps × 256 / 8 = 273.056 GB/s` theoretical peak (`~3.93 ms` per GiB sequential read). Actual MaixStation units may ship with `7500 Mbps` memory due to supply constraints, yielding `240.000 GB/s` theoretical at 256-bit (`~4.47 ms` per GiB). Both ignore refresh, conflicts, writebacks, reuse, and other masters.

`256 TOPS` is explicitly qualified as `equivalent`, and `INT4/8/16, FP4/8/16, BF16` list supported categories—verify concrete operator/dtype combinations directly in compiled graphs and tests.

---

[Home](../README.en.md) · [Level 1](level1.en.md) · Previous: [07 · Double Buffering](schedule.en.md) · **Current: 08 · Maix-V Hardware** · Next: [09 · Transformer Blocks](llm.en.md) · [中文](map.md)
