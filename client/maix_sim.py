"""Lets the stand-in run programs made by our own compiler in our own simulator.

  python3 client/stand_in.py --with client/maix_sim.py &
  python3 client/client.py run line.om in out          line.om comes from "bin/maix-asm line SPEC.json line.om"

A file is taken if it is an OpenMaix.line.1 image. It has one input X (one FP32 number, not used by the program)
and one output Y (8 FP32 numbers). Other files are left to the stand-in. No file is executed as Python.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
FLOAT32 = 3                                                 # the type number of the messages


class Line:
    inputs = [("X", FLOAT32, [1])]
    outputs = [("Y", FLOAT32, [8])]

    def __init__(self, lanes):
        self.lanes = lanes

    def run(self, feed):
        from tools import linesim
        result = bytes.fromhex(linesim.simulate(self.lanes)["bytes"])
        if len(result) != 32:
            raise ValueError(f"the simulator gave {len(result)} bytes, not 32")
        return {"Y": result}


def load(data):
    """A Line for an image of our compiler, None for anything else. An image with a fault raises ValueError."""
    if not data.lstrip()[:1] == b"{" or b'"OpenMaix.line.1"' not in data[:4096]:
        return None
    from tools import linesim
    return Line(linesim.load(data.decode("utf8")))
