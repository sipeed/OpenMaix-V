"""Run a 32-byte register and storage example in the local simulator."""
import struct
from .dispatch import assemble, simulate


def source(read_index=0):
    if type(read_index) is not int or not 0 <= read_index < 8:
        raise ValueError("expected a word index from 0 to 7")
    ops = ["ADD target=0 immediate=0", "ADD target=12 immediate=0x3f800000"]
    for index in range(8):
        ops.append(f"STM base=0 reg=12 offset_words={index}")
        ops.append("ADD mode=1 target=12 immediate=0x00800000")
    ops.extend([f"LDM base=0 reg=13 offset_words={read_index}",
                "STM base=0 reg=13 offset_words=7", "EXIT"])
    return "\n".join(ops)


def run(read_index=0):
    result = simulate(assemble(source(read_index)))
    memory = result["memory"]
    data = struct.pack("<8I", *(memory[i * 4] for i in range(8)))
    return data


if __name__ == "__main__":
    for index in (0, 1, 7):
        data = run(index)
        print("read", index, "->", *("%g" % f for f in struct.unpack("<8f", data)))
