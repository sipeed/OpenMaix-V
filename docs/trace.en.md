# Isolating Bottlenecks from Task Timelines

[Home](../README.en.md) · [Level 1](level1.en.md) · Previous: [05 · Quantization & Timing](lab.en.md) · **Current: 06 · Trace Profiling** · Next: [07 · Double Buffering](schedule.en.md) · [中文](trace.md)

OpenMaix-V's [timeline profiler](prof.en.md) (`trace_summary.py` and `bin/maix-prof trace`) reads Chrome Trace (`ph: "X"`) and `bin/maix-sim graph-trace` streams to isolate compute gaps and off-chip DDR swaps. One graph operator may split into many slices, so slice counts do not equal operator counts.

## How to Read a Timeline

1. Pick one subgraph and batch, recording compiler version and core mode. Inspect compute, input loads, weight loads, DDR swap-out/swap-in, and writebacks separately.
2. Inspect the longest compute gap and trace upstream dependencies—an idle channel may be waiting on sync rather than memory bandwidth.
3. In that general guide, `CONV` handles convolutions, `TENG` vector/tensor ops, and `SDMA` off-chip/on-chip moves (the guide also mentions `CV`; do not equate `CV` with Neutron v7's `DAU` or infer microarchitecture from names alone).
4. If DDR swaps recur, check intermediate reuse across adjacent ops. Change one knob at a time (e.g., tile size), verify accuracy first, compare trace overlap, then re-time on identical board inputs.

## Worked Example: Why Five Tasks Sum Beyond Total Span

```sh
python3 trace_summary.py synthetic examples/trace.json
```

| Interval | Role in Synthetic Example |
| :--- | :--- |
| `[0, 3)` | Load weights |
| `[3, 8)` | Unclassified task |
| `[5, 9)` | Swap out to DDR |
| `[9, 11)` | Swap in from DDR |
| `[12, 15)` | Write output |

The 5 intervals sum to `17`, total span is `15`, union active time is `14`, and `1` tick has no recorded activity. Swaps cover `6` ticks (`3` overlapped, `3` exclusive)—and even exclusive swap ticks cannot automatically be converted into guaranteed speedup.

## Accepted Input Rules

Accepts JSON arrays or objects with `traceEvents` (`<= 8 MiB`, `<= 100,000` events, single timeline unit). Counts complete events (`ph == "X"`) with numeric `ts` and positive `dur`; other phases count as `ignored`, unknown `args.cname` as `unclassified`. Invalid timestamps exit `2`. Keep real raw traces internal if they contain project paths or tensor names.

---

[Home](../README.en.md) · [Level 1](level1.en.md) · Previous: [05 · Quantization & Timing](lab.en.md) · **Current: 06 · Trace Profiling** · Next: [07 · Double Buffering](schedule.en.md) · [中文](trace.md)
