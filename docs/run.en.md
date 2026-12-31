# From Operator Contract to Self-Compilation and Board Execution

[Home](../README.en.md) · [Level 1](level1.en.md) · Previous: [03 · Export ONNX](onnx.en.md) · **Current: 04 · Self-Compile & Run** · Next: [05 · Quantization & Timing](lab.en.md) · [中文](run.md)

After locking down the CPU reference and ONNX contract, use OpenMaix-V's own toolchain to walk through **compile → local simulate → run on MaixStation**. This repository distributes no closed SDKs, weights, or device logs.

## 1. Self-compile and simulate locally on a PC

No board is required to verify control-flow compilation, device-graph emission, and local loopback simulation (see [Flow & Tile Simulation](flow.en.md) for full details):

```sh
# 1) Check control-flow compilation and local execution
python3 -m tools.controlc examples/counter.ctrl --emit run
python3 bin/maix-asm line examples/flow/line.json /tmp/line.om

# 2) Drive the unified client against OpenMaix-V's local simulator (spawns and closes an ephemeral port automatically)
python3 client/test_maix_sim.py
```

Verify in order: freeze the CPU reference and exact tensor byte lengths first, then check byte-for-byte agreement in the local simulator before moving to hardware.

## 2. Run on MaixStation via the client runner

On a MaixStation board, build and start `client/npu_serve` following [Calling the NPU](client.en.md) (linking against the device's built-in runtime library), then use the exact same Python or C++ client to inspect I/O contracts, check answers, and collect timings:

| Stage | Action | What to Verify |
| :--- | :--- | :--- |
| Prepare inputs | Save raw little-endian bytes and `want_OUTPUT.bin` | Check every tensor name, dtype, shape, and exact byte length |
| Load & inspect | `python3 client/client.py info model.axmodel` | Confirm the device I/O contract matches your local reference |
| Cache & guards | `flush` before run, `inval` before read, keep guard bytes | Prevent stale reads or silent missed writes (`make pc` catches both offline) |
| Warmup & time | `python3 client/client.py run model.axmodel in out 200` | Separate cold load, warmup, timed runs, and end-to-end latency; list failures |
| Per-call check | Compare each call to the first call and the reference | Stop immediately if `unlike the first` is nonzero or errors exceed budget |

## 3. Four-Layer Mismatch Checklist

| Symptom | First Evidence to Compare | Next Step |
| :--- | :--- | :--- |
| Reference vs. exported graph differ | Exact input arrays, shapes, dtypes, and outputs | Check layout/transpose assumptions (see `examples/wrong_layout.json`) |
| Local simulator vs. reference differ | Intermediate tensors and rounding rules | Freeze inputs and inspect per-channel max error / ULP diffs |
| Board vs. local simulator differ | Raw input bytes, buffer sizes, alignment, cache ops | Check copy lengths, alignment, `flush`/`inval`, and guard bytes |
| Scores close but argmax differs | Top-2 logits and margin | Check post-processing, scalar precision, and tie breaking |
| More cores do not speed up | Stage timings and DMA/compute overlap | Check serial bottlenecks, DDR traffic, and sync waits rather than peak specs |

### Local Evidence Cards

Run `python3 guide.py lookup compiler.control` and `python3 guide.py lookup sim.flow` to inspect the matching local evidence cards and verification commands (see [data/snapshot.json](../data/snapshot.json)).

---

[Home](../README.en.md) · [Level 1](level1.en.md) · Previous: [03 · Export ONNX](onnx.en.md) · **Current: 04 · Self-Compile & Run** · Next: [05 · Quantization & Timing](lab.en.md) · [中文](run.md)
