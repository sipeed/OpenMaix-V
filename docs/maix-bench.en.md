# NPU Microbenchmark Definitions, Offline Verification & Runner (`maix-bench`)

[Back to Level 1](level1.en.md) · [中文](maix-bench.md)

`maix-bench` defines **15 benchmark classes / 29 configurations** (cross-core collectives, runtime branching, loops, 4-bit matrices, and sparse MoE routing) along with a standard-library runner that checks every call against CPU reference answers and tracks latency and run-to-run byte stability separately.

## 1. Inspect the 15 Benchmark Classes & Collective Plans

```sh
python3 bin/maix-bench list
python3 bin/maix-bench plans
```

The 15 classes cover four areas:
- **Cross-core collectives (7)**: `echo`, `pairs`, `ring_pass`, `ring_gather`, `ring_sum`, `exchange`, `halving` (`plans.py` simulates rounds and transfer volume in pure Python).
- **Runtime control flow (4)**: `branch`, `branch_skip`, `loop`, `wait` (consecutive input sets alternate changing only `flag` or only `X` to isolate ignored flags vs. stale inputs).
- **4-bit matrices (2)**: `fp4_matmul`, `fp4_gate` (4-bit E2M1 codes with per-16 FP8 E4M3FN scales; `fp4.py` packs and unpacks).
- **Sparse MoE routing (2)**: `experts` (BF16), `experts_fp4` (FP4), comparing spread vs. concentrated expert selection.

## 2. Self-Compiled Offline Checks (All 15 Classes / 29 Configs · Host Simulator)

Without a board or any external compiler, `bin/maix-bench` and `bin/maix-asm` run OpenMaix-V's own compiler and local file simulator across all 15 classes / 29 configurations (**host simulation only, not board timings**):

```sh
# 1) List and run all 29 self-compiled functional paths offline (or single --case)
python3 bin/maix-bench native --list
python3 bin/maix-bench native --case loop

# 2) Run individual groups: 13 collective graphs / conditional & loop / shift / 4 full-shape matrix & expert cases
python3 bin/maix-bench collective --out /tmp/collect13
python3 bin/maix-bench conditional --out /tmp/cond29
python3 bin/maix-sim graph-trace /tmp/cond29/loop0/model.axmodel --control 100
python3 bin/maix-bench shift branch_skip
python3 bin/maix-bench tile-check fp4_matmul --cores 4

# 3) Emit multi-core / long-K streaming graphs and launch the native stand-in
python3 bin/maix-asm graph examples/flow/twin.omk /tmp/attend8.axmodel --cores 4
python3 bin/maix-asm stream g128 9728 /tmp/g128_19.axmodel
python3 bin/maix-client stand-in --native
```

- **Scope Boundary**: This provides host self-simulation result coverage across all 15 classes (29 configs), not hardware speed measurements; `collective` and `wait` model functional reduction order over shared inputs without physical inter-core links; `tile-check` simulates multiple self-compiled device tiles per call with host-managed tiling/routing/reduction rather than a single monolithic graph. For byte-exact `.axmodel` digests, pin `onnx==1.17.0` and `flatbuffers==25.2.10`.

## 3. Add and Run Your Own Self-Compiled Graphs

Any graph compiled by OpenMaix-V can be registered with `add` and verified on MaixStation (`client/npu_serve`) or on a PC with `client/stand_in.py --native`:

```sh
# 1) Register a graph and multi-set inputs (my_inputs/0/, 1/, ... with INPUT.bin and want_OUTPUT.bin)
python3 maix-bench/bench.py add out my_op 4 my_op.axmodel my_inputs --close 0.999

# 2) Run on MaixStation (start npu_serve per docs/client.en.md)
python3 maix-bench/bench.py run out my_op --times 200 --json timing

# 3) Verify on a PC against the native stand-in (times left blank; PC times say nothing about the NPU)
python3 client/stand_in.py --native &
python3 maix-bench/bench.py run out my_op --times 5 --warmup 0

# 4) Time-only check (zero inputs, no accuracy check; reports min / median / P95)
python3 maix-bench/bench.py time model.axmodel --runs 50
```

`add`, `run`, and `time` require only the Python standard library. Point to another host with `--server HOST:PORT` or `NPU_SERVER`.

## 4. Reading Results & Fault Detection

| Column | Meaning |
| :--- | :--- |
| `median ms`, `P95 ms` | Post-warmup median and 95th percentile latency (`-` against the PC stand-in) |
| `answer` | `every number equal` for exact matches, or lowest cosine similarity for quantized graphs |
| `unlike the first` | Count of repeated calls whose output bytes differed from the first call on the same input |

The runner catches stale outputs from the previous call, unrefreshed inputs, modified `.axmodel` files (CRC32 check), missing files, NaN outputs, and non-deterministic repeats (`unlike the first > 0`), returning exit code `1` on any failure.

## 5. Charts & Comparison

```sh
python3 prof.py board timing                         # summarize multi-core JSON timings in timing/
python3 prof.py inspect timing/my_op_npu4.json       # inspect per-call latency series
```

## 6. Checking the Suite

```sh
python3 maix-bench/test_bench.py     # 30 offline fault-injection & regression tests (<1s)
```

## Files

| File | Role |
| :--- | :--- |
| `bench.py` | Entrypoints: `list`, `add`, `run`, `time` |
| `cases.py` | Input generators and CPU reference answers for all 15 classes |
| `plans.py` | Cross-core collective schedules with pure-Python verification |
| `fp4.py` | 4-bit E2M1 + per-16 E4M3FN packing and unpacking |
| `test_bench.py` | 30 offline fault-injection unit tests |
