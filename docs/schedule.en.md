# Why DMA and Compute Sometimes Fail to Overlap

[Home](../README.en.md) · [Level 1](level1.en.md) · Previous: [06 · Trace Profiling](trace.en.md) · **Current: 07 · Double Buffering** · Next: [08 · Maix-V Hardware](map.en.md) · [中文](schedule.md)

Run `python3 schedule.py examples/two_slots.json`. The scheduler queues each channel in input order, starting each task at `max(dependency_end, channel_free)` with one active task per channel at a time (in abstract ticks):

| Tile | DMA | Compute | Buffer Slot |
| :---: | :---: | :---: | :---: |
| `0` | `0–3` | `3–8` | `A` |
| `1` | `3–6` | `8–13` | `B` |
| `2` | `8–11` | `13–18` | `A` |

Serial execution takes `24` ticks; double-buffering cuts it to `18`. Although DMA is free at tick `6`, slot `A` is still read by `compute0` until tick `8`. Removing `read2`'s dependency on `compute0` keeps total span at `18` while silently corrupting slot `A` during `[6, 8)`. Run `python3 schedule.py examples/overwrite_hazard.json` to see `hazards` flag `A [6, 8)`. The checker verifies declared `reads`/`writes` intervals on matching buffer names without aliasing or numerical simulation.

Try single-buffering (`read1` waits on `compute0`, `read2` waits on `compute1`) -> `24` ticks; adding a forward dependency (`read0` on `compute2`) is rejected. Always keep simulator cycle estimates ([trace profiling](trace.en.md)), hand schedules, and real board timings in separate columns.

---

[Home](../README.en.md) · [Level 1](level1.en.md) · Previous: [06 · Trace Profiling](trace.en.md) · **Current: 07 · Double Buffering** · Next: [08 · Maix-V Hardware](map.en.md) · [中文](schedule.md)
