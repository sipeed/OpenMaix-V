# Calling the NPU: one program, on the board or on a PC first

[Back to Level 1](level1.en.md) · [中文](client.md)

A compiled graph has to be loaded into the NPU, given inputs, and read back. `client/` does this through the public engine interface, in three ways:

| You want to | Use | Runs on |
| :--- | :--- | :--- |
| call the NPU from Python | `client.py` with `npu_serve` | Python on the board or a PC, the NPU in MaixStation |
| call the NPU from C++ | `npu.h`, `run_op.cpp` | MaixStation |
| check a program without a board | the same Python or C++ with `stand_in.py` | a PC |

## 1. On MaixStation

`g++` and `make` are already installed. Point `SDK` at the device's built-in runtime library directory when building the board binaries (this repository does not bundle external headers or shared libraries).

```sh
cd client
make SDK=/path/to/device/runtime
./npu_serve &                                  # listens on 127.0.0.1:8861 only
python3 client.py info model.axmodel           # names, types and shapes
python3 client.py run  model.axmodel in out 200  # in/ holds INPUT.bin; 200 calls
```

If `in/` also holds `want_OUTPUT.bin`, the largest difference and the cosine are printed. With several calls, the program counts how many results differ from the first.

In your own program:

```python
from client import Device

with Device() as npu:
    g = npu.load("model.axmodel")
    y = g.run({"X": x})["Y"]        # x: a numpy array, or an array from the standard library
    print(y[0, 5], g.us)            # a number; the microseconds of this NPU call
```

`client.py` needs only the standard library, so there is nothing to install on the board.

From a PC, open an encrypted channel first, then use the same commands:

```sh
ssh -N -L 8861:127.0.0.1:8861 root@<board address>
```

`npu_serve` has no password. Do not open it to a public network. It serves one client at a time; the next one waits until the first disconnects.

## 2. On a PC

You need `g++`, `numpy` and `onnx`.

```sh
cd client
python3 stand_in.py &               # takes the place of a board
python3 client.py run model.onnx in out
```

- An `.onnx` file is computed by the reference code of onnx: is the **program and the graph** right?
- For a format of your own, `--with FILE.py` connects your simulator; the file defines `load(data)`.
- For programs from our own compiler, pass `--native` or `--with client/maix_sim.py` to run them on OpenMaix-V's own simulator.

```sh
python3 bin/maix-asm line examples/flow/line.json line.om    # our own compiler
python3 client/stand_in.py --with client/maix_sim.py &
python3 client/client.py run line.om in out                  # in/X.bin holds 4 bytes the program does not use; out/Y.bin has 8 FP32 numbers
```

This entire path runs purely on OpenMaix-V's own compiler and local simulator. `python3 client/test_maix_sim.py` checks with two sets of parameters that the 32 bytes fetched through the client equal what the simulator gives when called directly.

C++ programs also build and run on the PC, without changing a line:

```sh
make pc
pc/run_op model.onnx in out
```

The microseconds shown on a PC are the time of the PC. **They are not the speed of the NPU.**

## 3. Two graphs in a row, without moving data

In a large model each layer can be one graph, and the output of a layer is the input of the next. `join` lets two graphs share that memory, `series` runs the whole row on the board in one go:

```python
b.join("A", a, "Y")                 # input A of b reads output Y of a
a.run({"X": x}, calls=0)            # store the input, do not run
us = npu.series([a, b])             # run a, then b; returns the time of each
y = b.run(calls=0)["B"]             # fetch the result
```

## 4. The easiest mistake: the cache

What the CPU writes goes into its cache first, and the NPU does not see the cache. So:

- after writing an input, `flush` pushes the cache to memory;
- before reading an output, `inval` drops the old cache.

Forget one, and there is no error message, only an old result, and only sometimes. Programs built with `make pc` make this mistake show **every time**: the tests delete one `flush` and one `inval`, and both are caught.

## 5. Checking the tools

Run in an environment with `g++`, `numpy`, and `onnx` installed (no board and no device runtime library required):

```sh
# 1. From client/, run all 22 client/server tests (~10 seconds)
python3 test_client.py

# 2. From the repository root, test the self-built tiles simulator backend (local simulator only, not hardware)
python3 client/test_tile_link.py
```

The same tests run against `stand_in.py` and against the PC build of `npu_serve`: values, repeats, inputs that are kept, joined graphs, series, and whether the connection survives a wrong name, size or type.

## What it does not do

- Queue work in the background: one call ends before the next is taken. Use `series` for many graphs in a row.
- Serve several programs at once: `npu_serve` takes one client at a time.
- Change shapes: the sizes of inputs and outputs are fixed in each graph.
