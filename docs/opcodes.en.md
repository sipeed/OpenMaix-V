# Dispatcher opcodes

[Architecture and execution](level0.en.md) · [中文](opcodes.md)

**An opcode is the part of an instruction that specifies the operation.** It tells the dispatcher whether to add, jump or perform another action. Other bits supply operands such as the destination register and the number to add.

## All 16 opcodes

The first column gives the low eight bits of each 64-bit instruction. The mnemonic is the name used in assembly. The detailed entries below follow the same order.

|Opcode|Mnemonic|Purpose|Effect|
|---|---|---|---|
|`0x00`|`NOP`|No operation|Advance to the next instruction|
|`0xa1`|`LDI`|Write an immediate|Constant → unit configuration|
|`0xa2`|`SYNC`|Update or wait for progress|Update progress or wait for a threshold|
|`0xa3`|`WAIT`|Wait for idle|Wait for selected hardware to finish|
|`0xa4`|`SLEEP`|Delay|Delay for a specified interval|
|`0xa5`|`JUMP`|Jump|Continue at a chosen target|
|`0xa6`|`BRANCH_Z`|Branch on zero|Branch if a register holds zero|
|`0xa7`|`LDM`|Load from on-chip memory|On-chip memory → registers|
|`0xa8`|`MV`|Move a register into configuration|Registers → unit configuration|
|`0xa9`|`INTERRUPT`|Signal an interrupt|Notify a recipient of an event|
|`0xaa`|`WAIT_AUTH`|Wait for authorization|Wait for permission to use selected units|
|`0xab`|`ADD`|Register addition|Set a register or add to it|
|`0xac`|`STM`|Store to on-chip memory|Registers → on-chip memory|
|`0xad`|`EXIT`|Exit|Stop the current stream|
|`0xae`|`BARRIER`|Barrier|Resume when all participants arrive|
|`0xaf`|`SEMAPHORE`|Semaphore|Post or wait for a signal|

## Read an opcode from an instruction word

In hexadecimal, look at the two digits on the right.

```text
0x12345678001203a1
                ^^
```

Opcode `0xa1` selects LDI, which writes a value supplied in the instruction to a configuration location. Decode the word from the repository root.

```sh
python3 -m tools.control unpack 0x12345678001203a1
```

|Bits|Value|Meaning|
|---|---|---|
|0–7|`0xa1`|Opcode for LDI|
|8–12|3|Execution unit 3|
|16–23|18|Configuration address 18|
|32–63|`0x12345678`|Value to write|

Change address 18 to 19 and the word becomes `0x12345678001303a1`. The final byte stays `a1`. Only the destination changed. A different opcode can change the interpretation of other bits, so read the opcode first and then use the matching operand format.

## Opcode reference

Each example encodes one instruction in isolation. Register values are illustrative. Bit ranges include both endpoints.

### 0x00 · NOP · No operation

Leave data unchanged and continue to the next word. A zero word may also be padding. It counts as an executed NOP only if the path reaches it.

```text
NOP
0x0000000000000000
```

Operand bits　`No additional fields`

Local test　Moving the exit changed visits to a zero word from one to zero

### 0xa1 · LDI · Write an immediate

Write a constant carried by the instruction to a configuration location. Here unit 3 gets 0x12345678 at address 18. The constant is called an immediate.

```text
LDI eu=3 address=18 value=0x12345678
0x12345678001203a1
```

Operand bits　`eu:8-12  ·  address:16-23  ·  value:32-63`

Local test　Address 85 received zero, the high bit alone and all ones

### 0xa2 · SYNC · Update or wait for progress

Two tasks can share a numbered progress slot. A wait bit of 0 updates it and 1 waits. Here the local model waits until slot 3 reaches at least 7.

```text
SYNC wait=1 index=3 value=7
0x00070003000001a2
```

Operand bits　`wait:8  ·  source:15-20  ·  upper:21  ·  indirect:22  ·  base:24-29  ·  index:32-40  ·  shared:41  ·  value:48-63`

Local test　At threshold 7, value 6 blocked while 7 and 8 passed

### 0xa3 · WAIT · Wait for idle

The disable mask selects conditions to ignore. The public compiler uses 1 to wait for internal transfers and 2 to wait for execution units to become idle. An execution unit is a hardware block that computes or transfers data.

```text
WAIT disable=2
0x00000000000002a3
```

Operand bits　`disable:8-15`

Local test　Zero mask accepted, four nonzero masks explicitly rejected

### 0xa4 · SLEEP · Delay

Pause for a specified interval. The field stores the delay minus one, so 7 gives eight local time units. Currently verified only in the local simplified simulator; device cycle behavior remains to be tested on silicon.

```text
SLEEP delay_minus_one=7
0x00000007000000a4
```

Operand bits　`delay_minus_one:32-63`

Local test　Local time advanced by the selected delay

### 0xa5 · JUMP · Jump

Change the next instruction position. With register 0 cleared, advancing three words from word 10 lands at word 13. A backward jump can return to the loop head.

```text
JUMP forward=1 reg=0 offset=3
0x00000003000001a5
```

Operand bits　`forward:8  ·  mode:9  ·  reg:15-20  ·  offset:32-63`

Local test　Changing the target yielded 42 or 99

### 0xa6 · BRANCH_Z · Branch on zero

Test register 1. From word 10, a zero takes execution to word 13. Any other value continues to word 11. This implements a conditional branch.

```text
BRANCH_Z reg=1 offset=3
0x00000003000080a6
```

Operand bits　`reg:15-20  ·  offset:32-63`

Local test　Register values 0 and 1 yielded 42 and 99

### 0xa7 · LDM · Load from on-chip memory

Load one or more 32-bit words into registers. With a base of 64 in register 1, four words of offset give byte address 80. The value goes into register 2.

```text
LDM base=1 reg=2 offset_words=4
0x00000004020080a7
```

Operand bits　`count_minus_one:8-13  ·  base:15-20  ·  start:23  ·  reg:24-29  ·  selector:30-31  ·  offset_words:32-63`

Local test　Word offsets 0 and 1 read (17,18) and (18,19)

### 0xa8 · MV · Move a register into configuration

Copy register 2 to unit 3 at configuration address 18. An all-ones mask selects the full word. Unlike an LDI constant, the value can be calculated at runtime.

```text
MV eu=3 reg=2 address=18 mask=0xffffffff
0xffffffff084803a8
```

Operand bits　`eu:8-12  ·  count_minus_one:13-17  ·  address:18-25  ·  reg:26-31  ·  mask:32-63`

Local test　Changing source register 0 to 1 changed the value from 51 to 34

### 0xa9 · INTERRUPT · Signal an interrupt

Notify a recipient of an event. Our minimal program signals after its two streams meet and then executes EXIT. A successful return alone cannot count device interrupts.

```text
INTERRUPT
0x00000000000000a9
```

Operand bits　`No additional fields`

Local test　One event entered the local list

### 0xaa · WAIT_AUTH · Wait for authorization

A mask selects units whose authorization is required. Zero selects no units. This checks the empty-mask path and leaves contention untested.

```text
WAIT_AUTH units=0
0x00000000000000aa
```

Operand bits　`units:8-23`

Local test　Matching grants allowed progress. Missing grants hit the local step limit.

### 0xab · ADD · Register addition

Mode 1 adds the immediate to the current destination value. Register 2 goes from 42 to 45 here. Only the low 32 bits survive. Mode 0 can assign a constant.

```text
ADD mode=1 target=2 immediate=3
0x00000003020001ab
```

Operand bits　`mode:8-9  ·  source:15-20  ·  target:24-29  ·  immediate:32-63`

Local test　Adding 0, 1 and 2 to all ones gave all ones, 0 and 1

### 0xac · STM · Store to on-chip memory

Using the LDM example, base 64 plus four words gives byte address 80. STM writes register 2 there. A count_minus_one of zero selects a single word.

```text
STM base=1 reg=2 offset_words=4
0x00000004020080ac
```

Operand bits　`count_minus_one:8-13  ·  base:15-20  ·  reg:24-29  ·  offset_words:32-63`

Local test　Word offsets 4 and 5 wrote to byte addresses 16 and 20. A two-word write preserved its neighbors.

### 0xad · EXIT · Exit

End the current instruction stream. Execution does not fall through to the next word. An early exit skips the remaining work.

```text
EXIT
0x00000000000000ad
```

Operand bits　`No additional fields`

Local test　Early exit preserved 42. Continuing yielded 99.

### 0xae · BARRIER · Barrier

Rendezvous participating streams. The first to arrive waits for the other. Both can then proceed. Release depends on arrivals rather than a fixed delay.

```text
BARRIER
0x00000000000000ae
```

Operand bits　`No additional fields`

Local test　Both parties arrived and continued. With one missing the test hit its step limit.

### 0xaf · SEMAPHORE · Semaphore

Use a slot to pair a post with a wait. The public encoding uses mode 0 to post and 1 to wait. This example posts to slot 16. Currently verified only in the local simplified simulator; device behavior remains open.

```text
SEMAPHORE mode=0 index=16
0x00000010000000af
```

Operand bits　`mode:8  ·  base:24-29  ·  index:32-40  ·  shared:41`

Local test　Mode 0 posted and 1 waited. Matching slots passed. Mismatched slots hit the local step limit.

## Follow a word from a register to memory and back

ADD, STM and LDM work together in this [32-byte example](../tools/readback.py). Start with the bit pattern `0x3f800000`, which represents 1.0 in FP32. Each integer addition of `0x00800000` increments the exponent by one in this range. Interpreted as FP32, the value doubles.

STM writes eight words in sequence, ending with 128. LDM reads one word back and STM overwrites the last word with it. Which value will you see at the end if you read word 1, counting from zero?

```sh
python3 -m tools.readback
```

|Word read|Eight values after the final store|
|---|---|
|0|1, 2, 4, 8, 16, 32, 64, **1**|
|1|1, 2, 4, 8, 16, 32, 64, **2**|
|7|1, 2, 4, 8, 16, 32, 64, **128**|

All three rows run in the local simulator. Its memory starts at zero. For the first row, a separate program uses private on-chip storage and copies the result into an output tensor. The board returned the same 32 bytes as the first row, matching the local reference byte for byte. LDI and MV supplied the transfer configuration. The input remained unchanged. Both before and after the test, a separate reference graph matched all 64 expected bytes.

On the board, inserting one NOP before the first store left all 32 bytes unchanged. Keeping the NOP and changing only the LDM read position from 0 to 1 changed the last number from 1 to 2. This checks the data effect without assigning a cycle cost to NOP.

## Verification

The assembler matched 21 published examples across 16 opcodes. We also checked 15 custom vectors for six opcodes. Local tests above use separate simulation models.

### What the board tests establish

|Observation|Opcodes|Scope|
|---|---|---|
|Behavior observed on the board|JUMP, BRANCH_Z, SYNC, BARRIER, EXIT|Path selection, synchronization and completion in working programs|
|Board output matched|ADD, STM, LDM, LDI, MV, NOP|The inserted NOP preserved the output. Register arithmetic, on-chip store and load, transfer setup and output as a group|
|Interrupt counter on the board|INTERRUPT|Load and release only, +0. Run once, +1. Reference graph, +1.|
|Ordering observed on the board|WAIT|Changing the last word before starting the transfer gave 8. Changing it after WAIT left the transferred value at 1.|
|Board call returned|WAIT_AUTH|Writing the word just before or just after requesting authorization gave 8 in both cases.|
|Verified in local simulator only (pending silicon check)|SLEEP, SEMAPHORE|Encoding and flow verified in OpenMaix-V's local simplified simulator; on-board behavior remains to be tested.|

The small local simulator currently accepts WAIT mask 0. All four 32-byte results matched. The WAIT comparison changed the order of the write relative to the transfer. It does not measure stall time or predict behavior with WAIT removed. Neither WAIT_AUTH case introduced contention. The interrupt counter rose from 8 to 9 during the transfer test. A separate control gave 15, 15, 16 and 17. This is consistent with a completion notification. No board test removed INTERRUPT to isolate its effect. An earlier reference check timed out for an undetermined reason. After a normal reboot the reference output matched again.

### Checking the WAIT_AUTH mask

A unit numbered *n* uses bit *n − 1*. The mask for unit 9 is 1 shifted left by 8, or 256. In the second program we changed the requested bit and the target of the ten configuration writes together. The transferred data, destination and completion wait stayed the same.

|Unit|Mask|Encoded WAIT_AUTH word|Output|
|---|---:|---|---|
|SDMA0 (9)|256|`0x00000000000100aa`|32 bytes matched|
|SDMA1 (10)|512|`0x00000000000200aa`|32 bytes matched|

Both matching configurations ran on the board. Both could also succeed if the request were ignored. Neither run exposes how the chip handles contention or a denied request.

## Verification command

Run `python3 -B -m unittest tests/test_opcode_docs.py tests/test_dispatch.py -v` to verify all 16 opcode assemblies, field layouts, and bilingual parity.

---

[Architecture and execution](level0.en.md) · [中文](opcodes.md) · [Continue to Level 1](level1.en.md)
