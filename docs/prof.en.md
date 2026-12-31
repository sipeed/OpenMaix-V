# Profiler & Standalone SVG Visualizer (`maix-prof` / `prof.py`)

[Home](../README.en.md) · [Level 0](level0.en.md) · [Level 1](level1.en.md) · [中文](prof.md)

`bin/maix-prof` (backed by `prof.py`) is `OpenMaix-V`'s zero-dependency profiler and chart generator (Python 3.10+ stdlib only; run from the repository root). It covers both live/offline NPU profiling and simulator timeline analysis while keeping origins and time units strictly separated.

## 1. NPU `top_detail` Profiling, ISA Mix & Correlation

1. **`maix-prof profile` (Parse & aggregate `/proc/ax_proc/npu/top_detail`)**:
   - Reads MaixStation `/proc/ax_proc/npu/top_detail` captures from a file path, stdin (`-`), or live procfs on-board when the path is omitted.
   - Parses `task_id / start / waiting / prepare_ns / running_ns / queue / name / status`, flags any `TIMEOUT / ERROR / CANCELED / FAIL` or non-positive duration rows separately in `anomalies`, and excludes them from completed latency quantiles.
   - Aggregates per-model and per-queue `running_us` and `prepare_us` (min, median, `ceil(0.95n)` P95, max, prepare share), with `--model <substr>`, `--format json|text`, and optional `--svg out.svg`.

```sh
python3 bin/maix-prof profile examples/top_detail_sample.txt --format text
cat examples/top_detail_sample.txt | python3 bin/maix-prof profile - --model line_demo
```

2. **`maix-prof isa` (Instruction-word & EU mix breakdown)**:
   - Offline decoder for `OpenMaix.line.1` (`.om`), bounded `.ctrl` sources (AST-only, never executed), dispatcher assembly, 64-bit hex word lists, and little-endian `.bin` word streams.
   - Reports per-lane and total opcode histograms, 5 functional categories, `LDI`/`MV` target EUs, `WAIT_AUTH` unit masks, and words with non-zero unassigned bits.

```sh
python3 bin/maix-asm line examples/flow/line.json /tmp/line.om
python3 bin/maix-prof isa /tmp/line.om --format text
python3 bin/maix-prof isa examples/counter.ctrl --format text
```

3. **`maix-prof correlate` (Correlate `top_detail` timings with ISA & `--bytes`)**:
   - Combines a `top_detail` profile with a compiled program's ISA summary to report derived `words/us` and `ns/word`. When `--bytes <N>` is supplied, reports derived effective bandwidth in decimal `GB/s` (`10^9 B/s`, explicitly labeled as derived from `--bytes / running_time`, not a raw DRAM counter).

```sh
python3 bin/maix-prof correlate examples/top_detail_sample.txt /tmp/line.om --model line_demo --bytes 32 --format text
```

4. **`maix-prof svg` (Standalone SVG breakdown from `top_detail`)**:
   - Renders stacked per-task `running` and `prepare` bars in microseconds (with anomaly highlighting, median/P95 reference lines, and verbatim `origin` footer).

```sh
python3 bin/maix-prof svg examples/top_detail_sample.txt /tmp/top_detail.svg --lang en
```

## 2. Simulator Timelines, Board Scaling & Regression Diffs

5. **`maix-prof trace` (Timeline Analysis & SVG Gantt Chart)**:
   - Accepts self-built simulator traces (`origin: "sim"`, `time_unit: "model_cycle"`), graph-level workload exports from self-compiled `.axmodel` files (`bin/maix-sim graph-trace`), and Chrome traces (`ph: "X"`).
   - Computes total `span`, all-event coverage (`event_coverage_pct`), non-stall work coverage (`work_union` / `work_coverage_pct`), stall metrics, per-lane shares, top idle gaps, exclusive DDR swap time, and optional buffer `slot` read/write hazards; pass `--svg out.svg` for a standalone Gantt chart.
   - Note: `bin/maix-sim graph-trace` converts per-core transfer bytes, MACs, vector elements, and loop iterations into analytical `model_cycle` durations (independent cores, serial within each core; excludes contention, overlap, barriers, IDMA, and runtime overhead; not calibrated to silicon latency).

```sh
python3 bin/maix-prof trace examples/trace.json --svg /tmp/trace_gantt.svg --lang en
python3 bin/maix-sim graph-trace /tmp/model.axmodel > /tmp/graph_trace.json
python3 bin/maix-prof trace /tmp/graph_trace.json --svg /tmp/graph_gantt.svg --lang en
```

6. **`maix-prof board` (Board Multi-Core Scaling & Chart)**:
   - Reads `<name>_npu{1,2,4}.json` files from a board timing directory (such as output from `maix-bench run --json timing`), recomputes `lab.py`-consistent medians and `ceil(0.95n)` P95 values, pairs `NPU1 / NPU2 / NPU4` speedups, and optionally renders a comparison SVG.

```sh
python3 bin/maix-prof board <timing_dir> --svg /tmp/board_scaling.svg --lang en
```

7. **`maix-prof inspect` (Per-Call Latency Series & Warmup/Outlier Plot)**:
   - Audits one timing JSON's warmup count, failures, median, and P95, and optionally plots the per-call latency series with median and P95 reference lines.

```sh
python3 bin/maix-prof inspect examples/timing.json --svg /tmp/timing_series.svg --lang en
```

8. **`maix-prof diff` (Before/After Optimization Diff & CI Regression Gate)**:
   - Compares two same-origin, same-unit traces or board timing logs, reporting median/P95 deltas, speedup, exclusive DDR swap delta, and hazard counts. Pass `--max-regress-pct` to fail CI (exit `3`) on regressions; cross-origin or cross-unit diffs are rejected (exit `2`).

```sh
python3 bin/maix-prof diff <before_npu1.json> <after_npu4.json>
```

## Error Contract & Origin Separation

- Malformed JSON, empty/unparseable `top_detail`, missing fields, non-positive durations, unknown origins, or inputs exceeding 8 MiB / 100,000 records emit a JSON error to stderr and exit with code `2`.
- `examples/top_detail_sample.txt` is explicitly tagged `origin: example_procfs` for offline CLI walkthroughs and is never presented as a board benchmark; unlabeled live captures default to `board_procfs`.
- `sim` (`model_cycle`), `synthetic`, `compiler_estimate`, `board` (`sync_call` ms), and `board_procfs` (`top_detail` us) remain strictly separated and are never converted into one another.

---

[Home](../README.en.md) · [Level 1](level1.en.md) · [中文](prof.md)
