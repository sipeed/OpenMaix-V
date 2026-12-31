# Compiling and simulating control programs

[Level 1](level1.en.md) · [中文](flow.md)

A compiler turns a program into instructions. A simulator takes those instructions as input and follows their effects on registers, memory and outputs. We start with one word, coordinate two programs, then compile an eight-number example and check the actual bytes it produces. Run the examples from the project root with Python 3.10 or later. Only the optional packaging step needs additional libraries.

## Check one control word

```sh
python3 -m tools.control unpack 0x12345678001203a1
python3 -m tools.control pack '{"op":"LDI","values":{"eu":3,"address":18,"value":305419896}}'
python3 -m tools.control layout SYNC
```

The first command identifies LDI. The second rebuilds the word. The third reports the starting bit and width of each field. The low byte identifies the name in this table. Unassigned bits survive in other. Both 0x100 and zero decode as NOP, but the former has other equal to 256. Decoding alone cannot establish that a word executed. Do not submit these words to a device.

## Run two programs

```sh
python3 -m tools.flowasm examples/flow/send.flow -o send.mvf
python3 -m tools.flowasm --disassemble send.mvf
python3 -m tools.flowsim send.mvf examples/flow/receive.flow > flow.json
```

MVF1 is a teaching format for studying execution order. It shares operation names and numbers with the field table above. This exercise defines its own operands, synchronization rules and costs. A .mvf file cannot run on a board. Each core has sixteen 32-bit registers. The cores share 65536 word addresses. Reading an uninitialized word fails.

The sender adds 20 and 22, stores the sum at address 8, then sends an interrupt, a signal and a permit. After all three arrive the receiver reads word 8 and copies it to r3. Both cores must reach the same barrier before exiting. Check memory key 8 and the fourth register of the second core. Both should be 42. Execution takes 20 model cycles. Loads and stores cost three cycles by default. SLEEP takes its stated duration and other operations default to one cycle.

Change WAIT 1, 9 to WAIT 1, 8 in the receiver to trigger a deadlock. Change 22 to -20 in the sender to take the branch to zero and set r3 to 4294967295. In events, pc identifies the executed instruction. The ts and dur fields use model cycles. Use --limit to bound the run.

## Change one number and follow the branch

The [source](../examples/flow/branch.ctrl) uses the 64-bit field table above and runs separately from MVF1. Print little-endian bytes, a listing with named operands and a trace.

```sh
python3 -m tools.dispatch assemble examples/flow/branch.ctrl
python3 -m tools.dispatch listing examples/flow/branch.ctrl
python3 -m tools.dispatch simulate examples/flow/branch.ctrl > branch.json
```

Missing fields default to zero. Use offset=@label for an offset measured in words from the current instruction. Supply multiple input files in link order. Undefined labels, out-of-range values and duplicate fields cause errors.

- Add 20 and 22. STM stores 42 at byte address 16 and LDM reads it back. BRANCH_Z falls through. MV writes 42 to register 12 of TENG0. JUMP skips LDI. The run takes 13 instructions and 17 model cycles.
- Replace immediate=22 with immediate=0xffffffec. The 32-bit sum wraps to zero. The branch now reaches zero and LDI writes 99. The run takes 12 instructions and 16 model cycles.
- Both programs contain two zero words. Only the one before EXIT appears in the trace. Compare counts with events to distinguish stored words from executed instructions.

This single-core experiment supports a subset of fields for 11 operations. Memory is word aligned. LDM and STM perform plain transfers. MV requires a full mask and the low 32 registers, where five- and six-bit readings of its starting register agree. SYNC accepts local immediate values and waits until the stored value reaches the target. WAIT accepts a zero disable mask because writes retire in order. Descriptor snapshots record register writes without starting a compute engine. ADD mode 3, unsupported combinations, uninitialized reads and loops exceeding the cycle limit cause errors. STM behavior and cycle costs are modeling assumptions. SLEEP, INTERRUPT, WAIT_AUTH, BARRIER and SEMAPHORE support field checks only in this profile. Neither software experiment establishes silicon behavior.

## Ten paired experiments

Run `python3 -m tools.probes > pairs.json`. Each pair contains two sources, hexadecimal words, traces and observations. The local assembler creates every input. The experiment submits no words to a device.

|Operation|Change|Software observation A / B|
|---|---|---|
|NOP|Move EXIT from the second word to the first|1 / 0 NOPs reached with two zero words in each program|
|JUMP|Move the target to the write of 99|Register 1 holds 42 / 99|
|BRANCH_Z|Condition 0 / 1|Register 1 holds 42 / 99|
|STM|Word offset 4 / 5|Store at byte address 16 / 20|
|EXIT|Replace the early exit with a no-op|Register 1 holds 42 / 99|
|SLEEP|Delay field 0 / 7|EXIT issues at tick 1 / 8|
|INTERRUPT|Raise an event / no-op|Model counts 1 / 0 events|
|WAIT_AUTH|Request mask 2 / 4 with grant 2|Exit / limit|
|BARRIER|Second core joins / skips|Exit / limit|
|SEMAPHORE|Matching / different slots|Exit / limit|

The first five pairs use the single-core host simulator. The last five use synchronization and timing rules defined in our host simulator (tagged `model="hypothesis"` in JSON output; not silicon specifications): delay equals one plus the field value, grants must cover every requested bit, all participating cores must reach the barrier together, semaphore mode 0 posts a permit for the next tick while mode 1 consumes one, and interrupts increment a counter. A 64-cycle bound stops intentionally blocked software counterexamples. Silicon behavior requires independent execution traces, timestamps, readback, or event records; keep intentionally unpaired counterexamples off devices.

## Compile and run one line of data

The [readback experiment](opcodes.en.md) ends with eight numbers. How do they reach the output? We use two instruction streams on a single core. One stream generates the numbers. The other configures the transfer. They meet at a barrier before the transfer starts.

Open [line.json](../examples/flow/line.json). Start at 1, increase the binary exponent by 1 per word, then copy word 0 over the last word. The file also selects transfer unit SDMA0 and leaves out an optional NOP.

```sh
python3 bin/maix-asm line examples/flow/line.json line.om
python3 bin/maix-sim line line.om
```

Use a new output filename each time. The intermediate file contains two lists of 64-bit instruction words. It contains neither the original parameters nor the answer. The simulator decodes the words, reconstructs three queues for the source, transfer and destination, checks the requested unit and produces the 32 output bytes. The output is `1 2 4 8 16 32 64 1`.

Change `read` to 1 and set `nop` to true. Recompile and expect 2 at the end. Try `power_step` equal to −1 for successive halves. The simulator checks the mask against the selected unit locally. This is a consistency check, not a model of authorization latency.

### Optional packaging

Install `onnx==1.17.0` and `flatbuffers==25.2.10`. The first command rebuilds four files in memory and compares their digests with the board records. The second saves one file locally. Neither command accesses a device.

```sh
python3 bin/maix-asm link-line --verify
python3 bin/maix-asm link-line --source examples/flow/line.json --out line.axmodel
```

The four board cases cover the default, an extra NOP, a changed read index with that NOP and the SDMA1 variant. Other parameter combinations are software experiments. This kernel writes one line and leaves its single input unused.

## Split a projection across cores

The [projection configuration](../examples/flow/projection.tile) splits rows and output channels into tiles of size one. Use the inputs from the first projection experiment to inspect the descriptors and run the numerical model.

```sh
python3 -m tools.tiles examples/flow/projection.tile examples/linear.json --plan
python3 -m tools.tiles examples/flow/projection.tile examples/linear.json > tile.json
python3 prof.py trace tile.json --svg tile.svg
```

Expect [[0, -2], [7, 1]]. Four tiles alternate between two cores with two slots each. Each slot holds three BF16 inputs (6 bytes), three signed four-bit weights (2 bytes after row padding), one BF16 bias (2 bytes) and one FP32 output (4 bytes). The total is 14 bytes. Set ocm to 27 instead of 64 and two slots no longer fit. The s4 option accepts only integers from −8 to 7 and puts even indices in the low nibble. Try weights=bf16 as well.

Each tile goes through load, projection, bias addition and store. A unit serves one tile at a time. A slot becomes available only after the store completes. Each operation costs one startup cycle plus the rounded-up time at 32 bytes, 32 multiply-accumulates or eight bias additions per cycle. The model ignores contention on shared buses. Its JSON scheduling descriptors and assumed costs serve this exercise only.

|Cores|Model cycles with one slot per core|Model cycles with two slots per core|
|---|---|---|
|1|32|18|
|2|16|10|
|4|8|8|

With four cores, each core processes a single tile. There is no next tile to preload, so adding a second slot saves no time.

## Cross-check batch field processing

This optional experiment needs a C++17 compiler. Build the program in a clean repository copy. The verifier runs the file you supply. Use only the binary you compiled from the included source.

```sh
c++ -std=c++17 -O3 native/wordbatch.cpp -o wordbatch
python3 -m tools.verify_native ./wordbatch --repeats 50000
```

First compare individual fields and unassigned bits for 2,976 synthetic words across 16 operations. Empty input, a truncated record and an unknown opcode must all fail. Next check reassembly, counts and weighted field sums over a repeated sequence of six synthetic words. With 50,000 repeats the test covers 300,000 words. The native program streams 32 KiB blocks and its time includes process startup and pipe transfer. Python constructs dictionaries per word. This comparison measures the two specific implementations on a fixed input. It does not predict model compilation time.
