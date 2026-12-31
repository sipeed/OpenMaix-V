# Comparing two FP4 weight formats

[中文](four.md) · [Level 2](level2.en.md)

The table compares two weight layouts on the same graph. FP4 uses one scale per 16 columns. MX stores one per 32 columns and expands it at load time.

## Board throughput on stories260K

One start token, 512 positions, FP4 first. Free generation fed each model its own choices. Only 27 input positions matched between those two runs. The forced pair shared all 512 inputs. Rates divide position count by total step time, excluding startup and trace writes.

|Mode|FP4 seconds|MX seconds|FP4 positions/s|MX positions/s|
|---|---:|---:|---:|---:|
|Free|2.803701|2.770285|182.62|184.82|
|Forced|2.850196|2.814560|179.64|181.91|

Repacked MX used about 1.2% less total time. FP4 had a shorter forced P95 step at 7.124 ms versus 7.729 ms. Both use five graphs and 21 calls per position. The board CPU computes the normalization scalar, rotation and attention, manages the cache and selects tokens. Dashed lines include synchronous API overhead. Most growth with sequence length happened outside the calls.

![Mean step and synchronization times per 32 positions](assets/step512.en.svg)

[Per-position timings](../data/story/times512.json) use microseconds. The board version uses a different scale search from the [FP64 host experiment](story-long.en.md). Keep their quality measurements separate.

## Board results for four prefixes

The chart and per-step timing file above cover only the first six-run batch for prefix `[1]`. The table summarizes all 32 board runs across four prefixes. Each run compared token choices and 1,048,576 bytes of logits over 512 positions. The formats were FP4, expanded MXFP4, INT4 g128 and BF16.

| Prefix | Runs | Immediate byte matches | Coverage |
|---|---:|---:|---|
| `[1]` | 8 | 8 | Forced inputs and free generation for all four formats (g128 and BF16 free generation ran in a separate follow-up batch on another board) |
| `[1,291]` | 8 | 8 | Forced inputs and free generation for all four formats |
| `[1,338]` | 8 | 7 | Initial g128 free run differed by 1 ULP on one logit; follow-up board run after fixing the simulator matched byte for byte |
| `[1,385]` | 8 | 8 | Forced inputs and free generation for all four formats |

The two follow-up free-generation runs for prefix `[1]` (g128 and BF16) ran once each on another board (21,504 generation calls plus three control calls) and are not merged into the original 64,537-call batch or the speed table above. For `[1,338]`, the initial batch stopped at the mismatch, and the BF16 runs were performed separately; after checking the board mismatch, rounding the host simulator accumulator to FP32 before scaling reproduced the archived board digest for the logits. A single follow-up run of that g128 free-generation case on another board against the corrected simulator expectation (10,752 generation calls plus two control calls) matched all 512 token choices and all 1,048,576 bytes of logits byte for byte (same digest as the archived board record), and is likewise not merged into the original 64,537-call batch or the speed table above. The board CPU handled scalar normalization, rotation, attention, caching and token selection during long runs.
