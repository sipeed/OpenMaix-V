"""python3 client/test_maix_sim.py     needs numpy and onnx (for stand_in.py). No NPU required.

A program goes from our compiler through the client and the stand-in to our simulator, and the 32 bytes that come
back are compared with what the simulator gives when it is called directly.
"""
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT)]
from client import Device, NpuError                         # noqa: E402
from tools import linec, linesim                            # noqa: E402

SPECS = dict(default=dict(sdma=0, start=1, power_step=1, read=0, nop=False),
             other=dict(sdma=1, start=3, power_step=2, read=2, nop=True))


class ThroughTheClient(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.server = subprocess.Popen([sys.executable, str(HERE / "stand_in.py"), "--port", "0", "--with", str(HERE / "maix_sim.py")],
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd=cls.tmp.name)
        line = cls.server.stdout.readline()
        assert line.startswith("ready on "), line
        cls.address = line.split()[-1]

    @classmethod
    def tearDownClass(cls):
        cls.server.terminate()
        cls.server.wait()
        cls.server.stdout.close()
        cls.tmp.cleanup()

    def image(self, name, spec):
        spec_file, image = Path(self.tmp.name) / f"{name}.json", Path(self.tmp.name) / f"{name}.om"
        spec_file.write_text(json.dumps(spec))
        done = subprocess.run([sys.executable, str(ROOT / "bin/maix-asm"), "line", str(spec_file), str(image)], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        return image

    def direct(self, image):
        return bytes.fromhex(linesim.simulate(linesim.load(image.read_text()))["bytes"])

    def test_same_bytes_as_the_simulator(self):
        seen = {}
        with Device(self.address) as npu:
            for name, spec in SPECS.items():
                image = self.image(name, spec)
                g = npu.load(image)
                self.assertEqual([(t.name, t.kind, t.shape) for t in g.inputs.values()], [("X", "float32", (1,))])
                self.assertEqual([(t.name, t.kind, t.shape) for t in g.outputs.values()], [("Y", "float32", (8,))])
                y = bytes(memoryview(g.run({"X": struct.pack("<f", 0)})["Y"]).cast("B"))
                self.assertEqual(y, self.direct(image), name)
                again = bytes(memoryview(g.run()["Y"]).cast("B"))      # X is kept on the other side
                self.assertEqual(again, y)
                seen[name] = struct.unpack("<8f", y)
                g.drop()
        self.assertEqual(seen["default"], (1, 2, 4, 8, 16, 32, 64, 1))
        self.assertNotEqual(seen["other"], seen["default"])

    def test_a_wrong_image_is_refused_and_the_connection_stays(self):
        image = self.image("again", SPECS["default"])            # the compiler does not write over a file
        broken = Path(self.tmp.name) / "broken.om"
        doc = json.loads(image.read_text())
        doc["lanes"][0][0] = "zz"
        broken.write_text(json.dumps(doc))
        with Device(self.address) as npu:
            with self.assertRaises(NpuError):
                npu.load(broken)
            g = npu.load(image)
            with self.assertRaises(NpuError):
                g.run({"X": b"\0" * 8})                        # wrong size
            self.assertEqual(len(bytes(memoryview(g.run({"X": b"\0" * 4})["Y"]).cast("B"))), 32)

    def test_other_files_are_not_taken(self):
        sys.path.insert(0, str(HERE))
        import maix_sim
        self.assertIsNone(maix_sim.load(b"\x08\x0a not ours"))
        self.assertIsNone(maix_sim.load(b'{"format": "something else"}'))


if __name__ == "__main__":
    unittest.main()
