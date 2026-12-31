"""python3 test_client.py      needs g++, make, numpy, onnx. No NPU, no SDK."""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from array import array

import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper, save

from client import Device, NpuError

HERE = os.path.dirname(os.path.abspath(__file__))


def start(*command, env=None):
    p = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env={**os.environ, **(env or {})})
    line = p.stdout.readline()
    assert line.startswith("ready on "), line
    return p, line.split()[-1]


def free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def graph(path, nodes, inputs, outputs, constants=()):
    info = lambda table: [h.make_tensor_value_info(n, t, s) for n, t, s in table]
    save(h.make_model(h.make_graph(nodes, "g", info(inputs), info(outputs), [numpy_helper.from_array(a, n) for n, a in constants]),
                      opset_imports=[h.make_opsetid("", 18)], ir_version=8), path)


class Both:
    """The same program against both servers."""

    def setUp(self):
        self.npu = Device(self.address, 60)
        self.addCleanup(self.npu.close)

    def test_values(self):
        g = self.npu.load(f"{TMP}/linear.onnx")
        self.assertEqual(str(g.inputs["X"]), "X float32 [2, 3]")
        x = np.arange(6, dtype="<f4").reshape(2, 3)
        y = g.run({"X": x})["Y"]
        np.testing.assert_array_equal(np.asarray(y), x @ W)
        self.assertEqual(y[1, 3], (x @ W)[1, 3])
        self.assertGreater(g.us, 0)
        np.testing.assert_array_equal(np.asarray(g.run({"X": array("f", range(6))})["Y"]), x @ W)
        np.testing.assert_array_equal(np.asarray(g.run({"X": x[::-1, ::-1]})["Y"]), x[::-1, ::-1] @ W)

    def test_repeat(self):
        g = self.npu.load("linear.onnx", there=True)
        g.run({"X": np.ones((2, 3), "<f4")}, calls=7)
        self.assertEqual((len(g.us), g.differ), (7, 0))

    def test_input_is_kept(self):
        g = self.npu.load(f"{TMP}/pick.onnx")
        t = np.arange(12, dtype="<f4").reshape(4, 3)
        g.run({"T": t, "I": array("i", [0, 1])}, want=[])
        self.assertEqual(np.asarray(g.run({"I": array("i", [3, 2])})["Y"]).tolist(), [t[3].tolist(), t[2].tolist()])

    def test_join(self):
        a, b = self.npu.load(f"{TMP}/linear.onnx"), self.npu.load(f"{TMP}/double.onnx")
        b.join("A", a, "Y")
        for k in 1, 5:
            x = np.full((2, 3), k, "<f4")
            self.assertEqual(a.run({"X": x}, want=[]), {})
            np.testing.assert_array_equal(np.asarray(b.run()["B"]), x @ W * 2)
        for bad in (lambda: b.join("A", a, "Y"), lambda: a.join("X", b, "B"), a.drop, lambda: b.run({"A": bytes(32)})):
            self.assertRaises(NpuError, bad)
        b.drop()
        a.drop()
        self.assertRaisesRegex(NpuError, "no graph", a.run, {"X": bytes(24)})

    def test_condition(self):
        g = self.npu.load(f"{TMP}/choose.onnx")
        for c in 1, 0, 0, 1:                                         # a number without dimensions, true or false
            self.assertEqual(g.run({"C": bytes([c]), "P": array("f", [42]), "Q": array("f", [99])})["Y"].tolist(), [42.0 if c else 99.0])

    def test_series(self):
        a, b = self.npu.load(f"{TMP}/linear.onnx"), self.npu.load(f"{TMP}/double.onnx")
        self.assertRaisesRegex(NpuError, "never given: X", self.npu.series, [a, b])
        b.join("A", a, "Y")
        x = np.full((2, 3), 3, "<f4")
        self.assertEqual((a.run({"X": x}, calls=0, want=[]), a.us), ({}, []))
        us = self.npu.series([a, b], 5)
        self.assertEqual([len(u) for u in us], [2] * 5)
        self.assertGreater(min(map(min, us)), 0)
        np.testing.assert_array_equal(np.asarray(b.run(calls=0)["B"]), x @ W * 2)
        for bad in (([], 1), ([a], 0), ([a] * 5000, 1000)):
            self.assertRaisesRegex(NpuError, "rounds of", self.npu.series, *bad)

    def test_mistakes_do_not_end_the_connection(self):
        g = self.npu.load(f"{TMP}/linear.onnx")
        for feed, reason in (({}, "never given"), ({"Z": bytes(24)}, "no input Z"), ({"X": bytes(20)}, "24 bytes"), ({"X": np.zeros(6, "<i4")}, "float32")):
            self.assertRaisesRegex(NpuError, reason, g.run, feed)
        self.assertRaisesRegex(NpuError, "Q", g.run, {"X": bytes(24)}, want=["Q"])
        g.inputs["X"].bytes = 20                                     # get past the check of the client
        self.assertRaisesRegex(NpuError, "24 bytes", g.run, {"X": bytes(20)})
        g.inputs["X"].bytes = 24
        for name in "../x", "/etc/passwd", "missing.onnx":
            self.assertRaises(NpuError, self.npu.load, name, True)
        self.assertRaises(NpuError, self.npu.load, __file__)
        self.assertRaisesRegex(NpuError, "unknown request", self.npu.ask, 99, b"abc")
        self.assertEqual(np.asarray(g.run({"X": bytes(24)})["Y"]).tolist(), [[0] * 4] * 2)

    def test_run_op(self):
        self.npu.close()                                             # one client at a time
        out = tempfile.mkdtemp(dir=TMP) + "/out"
        r = subprocess.run([f"{HERE}/pc/run_op", f"{TMP}/linear.onnx", f"{TMP}/in", out, "1", "5"], capture_output=True, text=True, env={**os.environ, "NPU_SERVER": self.address})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("Y: largest difference from the CPU 0 ", r.stdout)
        np.testing.assert_array_equal(np.fromfile(out + "/Y.bin", "<f4").reshape(2, 4), X @ W)
        self.assertEqual(len(open(out + "/calls.csv").readlines()), 7)

    def test_command_line(self):
        self.npu.close()
        out = tempfile.mkdtemp(dir=TMP) + "/out"
        run = lambda *a: subprocess.run([sys.executable, f"{HERE}/client.py", *a], capture_output=True, text=True, env={**os.environ, "NPU_SERVER": self.address})
        r = run("run", f"{TMP}/linear.onnx", f"{TMP}/in", out, "3")
        self.assertIn("largest difference 0 ", r.stdout, r.stderr)
        self.assertIn("X float32 [2, 3] 24 bytes", run("info", f"{TMP}/linear.onnx").stdout)
        self.assertEqual(run("run", f"{TMP}/linear.onnx", f"{TMP}/in", out).returncode, 1)          # OUTDIR exists


class StandIn(Both, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.address = STAND_IN


class OtherSources(unittest.TestCase):
    """Compiled graphs require --native or --with a local simulator; custom files go to --with."""

    def serve(self, *more, env=None):
        p, address = start(sys.executable, HERE + "/stand_in.py", "--port", "0", *more, env=env)
        npu = Device(address, 60)
        for f in p.stdout.close, p.wait, p.kill, npu.close:
            self.addCleanup(f)
        return npu

    def test_compiled_graph_requires_local_simulator(self):
        with tempfile.TemporaryDirectory() as d:
            graph(d + "/c.axmodel", [h.make_node("neu mode", ["X"], ["Y"])], [("X", T.UINT8, [4])], [("Y", T.UINT8, [4])])
            g = self.serve()
            self.assertRaisesRegex(NpuError, "require --native or --with", g.load, d + "/c.axmodel")

    def test_own_simulator(self):
        with tempfile.TemporaryDirectory() as d:
            with open(d + "/mine.py", "w") as f:
                f.write("class Add:\n inputs = [('X', 6, [2])]\n outputs = [('Y', 6, [2])]\n"
                        " def __init__(self, k): self.k = k\n"
                        " def run(self, feed): return {'Y': bytes(b + self.k for b in feed['X'])}\n"
                        "def load(data): return Add(int(data[3:])) if data[:3] == b'add' else None\n")
            with open(d + "/a.txt", "w") as f:
                f.write("add 7")
            npu = self.serve("--with", d + "/mine.py")
            self.assertEqual(npu.load(d + "/a.txt").run({"X": bytes(8)})["Y"].tolist(), [0x07070707] * 2)
            self.assertEqual(npu.load(TMP + "/double.onnx").run({"A": bytes(32)})["B"].tolist(), [[0] * 4] * 2)


class BoardServer(Both, unittest.TestCase):
    """npu_serve itself, built for the PC: its NPU is the stand-in."""

    @classmethod
    def setUpClass(cls):
        p, cls.address = start(f"{HERE}/pc/npu_serve", str(free_port()), "127.0.0.1", TMP, env={"NPU_SERVER": STAND_IN})
        cls.addClassCleanup(p.stdout.close)
        cls.addClassCleanup(p.wait)
        cls.addClassCleanup(p.kill)

    def test_second_client_waits(self):
        with self.assertRaises(TimeoutError):
            Device(self.address, 0.5).about()
        self.assertIn("NPU of this MaixStation", self.npu.about())


class ForgottenCache(unittest.TestCase):
    def test_a_missing_flush_or_invalidate_is_seen(self):
        for line in r"x\.flush\(\);", r"x\.inval\(\);":
            with tempfile.TemporaryDirectory() as d:
                shutil.copytree(HERE, d + "/c", ignore=shutil.ignore_patterns("npu_serve", "gen*", "__pycache__"))
                code = open(d + "/c/run_op.cpp").read()
                broken, n = re.subn(line, ";", code)
                self.assertEqual(n, 1)
                with open(d + "/c/run_op.cpp", "w") as f:
                    f.write(broken)
                subprocess.run(["make", "-B", "-C", d + "/c", "pc/run_op"], check=True, stdout=subprocess.DEVNULL)
                r = subprocess.run([d + "/c/pc/run_op", f"{TMP}/linear.onnx", f"{TMP}/in", d + "/out", "0", "1"], capture_output=True, text=True, env={**os.environ, "NPU_SERVER": STAND_IN})
                self.assertNotIn("largest difference from the CPU 0 ", r.stdout)


if __name__ == "__main__":
    subprocess.run(["make", "-C", HERE, "pc"], check=True, stdout=subprocess.DEVNULL)
    W, X = np.arange(12, dtype="<f4").reshape(3, 4) - 5, np.arange(6, dtype="<f4").reshape(2, 3) - 2
    with tempfile.TemporaryDirectory() as TMP:
        graph(TMP + "/linear.onnx", [h.make_node("MatMul", ["X", "W"], ["Y"])], [("X", T.FLOAT, [2, 3])], [("Y", T.FLOAT, [2, 4])], [("W", W)])
        graph(TMP + "/double.onnx", [h.make_node("Add", ["A", "A"], ["B"])], [("A", T.FLOAT, [2, 4])], [("B", T.FLOAT, [2, 4])])
        graph(TMP + "/pick.onnx", [h.make_node("Gather", ["T", "I"], ["Y"], axis=0)], [("T", T.FLOAT, [4, 3]), ("I", T.INT32, [2])], [("Y", T.FLOAT, [2, 3])])
        graph(TMP + "/choose.onnx", [h.make_node("Where", ["C", "P", "Q"], ["Y"])], [("C", T.BOOL, []), ("P", T.FLOAT, [1]), ("Q", T.FLOAT, [1])], [("Y", T.FLOAT, [1])])
        os.mkdir(TMP + "/in")
        X.tofile(TMP + "/in/X.bin")
        (X @ W).tofile(TMP + "/in/want_Y.bin")
        server, STAND_IN = start(sys.executable, HERE + "/stand_in.py", "--port", "0", "--folder", TMP)
        try:
            ok = unittest.main(exit=False, warnings="ignore").result.wasSuccessful()
        finally:
            server.kill()
            server.wait()
            server.stdout.close()
    sys.exit(not ok)
