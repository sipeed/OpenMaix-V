"""python3 client/test_guard.py     needs g++, make, numpy, onnx. No NPU, no SDK.

Two protections of npu.h, tried on a PC:
  - guard bytes behind every tensor: a write behind its end is noticed after the call;
  - NPU_SIGNAL_GRACE_MS: a stop request during a call waits for the call, but not longer than the given time.
"""
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
from onnx import TensorProto as T, helper as h, save

HERE = Path(__file__).resolve().parent
SLOW = '''
import time
class Slow:
    inputs = [("X", 3, [4])]
    outputs = [("Y", 3, [4])]
    def run(self, feed):
        time.sleep(1.5)
        return {"Y": feed["X"]}
def load(data):
    return Slow() if data.startswith(b"slow") else None
'''


class Guard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        done = subprocess.run(["make", "-C", str(HERE), "pc"], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        (t / "slow.py").write_text(SLOW)
        (t / "slow.bin").write_bytes(b"slow graph")
        graph = h.make_graph([h.make_node("Add", ["X", "X"], ["Y"])], "g", [h.make_tensor_value_info("X", T.FLOAT, [4])],
                             [h.make_tensor_value_info("Y", T.FLOAT, [4])])
        save(h.make_model(graph, opset_imports=[h.make_opsetid("", 13)], ir_version=8), str(t / "add.onnx"))
        (t / "in").mkdir()
        np.arange(4, dtype="<f4").tofile(t / "in/X.bin")
        cls.server = subprocess.Popen([sys.executable, str(HERE / "stand_in.py"), "--port", "0", "--with", str(t / "slow.py")],
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd=t)
        line = cls.server.stdout.readline()
        assert line.startswith("ready on "), line
        cls.env = {**os.environ, "NPU_SERVER": line.split()[-1]}
        cls.dir = t

    @classmethod
    def tearDownClass(cls):
        cls.server.terminate(), cls.server.wait(), cls.server.stdout.close()
        cls.tmp.cleanup()

    def run_op(self, graph, name, env=None, wait=True):
        p = subprocess.Popen([str(HERE / "pc/run_op"), str(self.dir / graph), str(self.dir / "in"), str(self.dir / name), "0", "1"],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env={**self.env, **(env or {})})
        return (p.wait(), p.stderr.read(), p.stdout.close(), p.stderr.close())[:2] if wait else p

    def test_a_right_graph_passes(self):
        code, err = self.run_op("add.onnx", "ok")
        self.assertEqual(code, 0, err)
        self.assertEqual(np.fromfile(self.dir / "ok/Y.bin", "<f4").tolist(), [0, 2, 4, 6])

    def test_a_write_behind_a_tensor_is_noticed(self):
        code, err = self.run_op("add.onnx", "over", {"NPU_PC_OVERRUN": "1"})
        self.assertNotEqual(code, 0)
        self.assertIn("wrote after the end of Y", err)

    def stopped_after(self, name, env):
        """Seconds between SIGTERM and the end of a program that is in a call of 1.5 s, and how it ended."""
        p = self.run_op("slow.bin", name, env, wait=False)
        time.sleep(0.5)                                    # the call has started
        sent = time.monotonic()
        p.send_signal(signal.SIGTERM)
        code = p.wait(10)
        p.stdout.close(), p.stderr.close()
        return time.monotonic() - sent, code

    def test_without_the_variable_a_stop_is_immediate(self):
        seconds, code = self.stopped_after("s0", {})
        self.assertEqual(code, -signal.SIGTERM)
        self.assertLess(seconds, 0.3)

    def test_a_stop_waits_for_the_call(self):
        seconds, code = self.stopped_after("s1", {"NPU_SIGNAL_GRACE_MS": "8000"})
        self.assertEqual(code, -signal.SIGTERM)             # it still ends as a stopped program
        self.assertGreater(seconds, 0.7)                   # the call had about 1 s left
        self.assertLess(seconds, 2.5)

    def test_a_stop_does_not_wait_longer_than_allowed(self):
        seconds, code = self.stopped_after("s2", {"NPU_SIGNAL_GRACE_MS": "300"})
        self.assertEqual(code, -signal.SIGTERM)
        self.assertGreater(seconds, 0.25)
        self.assertLess(seconds, 0.7)

    def test_kill_is_never_held_back(self):
        p = self.run_op("slow.bin", "s3", {"NPU_SIGNAL_GRACE_MS": "8000"}, wait=False)
        time.sleep(0.5)
        sent = time.monotonic()
        p.kill()
        code = p.wait(10)
        p.stdout.close(), p.stderr.close()
        self.assertEqual(code, -signal.SIGKILL)
        self.assertLess(time.monotonic() - sent, 0.3)


if __name__ == "__main__":
    unittest.main()
