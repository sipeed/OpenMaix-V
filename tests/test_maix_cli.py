"""Tests for OpenMaix unified bin/maix-* CLI entrypoints."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"


class TestMaixCli(unittest.TestCase):
    def _run(self, name, *args):
        return subprocess.run(
            [sys.executable, "-B", str(BIN / name), *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )

    def test_help_all_five_tools(self):
        for tool in ("maix-asm", "maix-sim", "maix-bench", "maix-client", "maix-prof"):
            r = self._run(tool, "--help")
            self.assertEqual(r.returncode, 0, msg=f"{tool}: {r.stderr}")
            self.assertIn("usage:", r.stdout.lower())
        r_asm = self._run("maix-asm", "--help")
        self.assertIn("graph", r_asm.stdout)
        self.assertIn("stream", r_asm.stdout)
        self.assertIn("g128-pack", r_asm.stdout)
        r_sim = self._run("maix-sim", "--help")
        self.assertIn("graph", r_sim.stdout)
        self.assertIn("graph-trace", r_sim.stdout)

    def test_maix_asm_unpack_and_compile(self):
        r1 = self._run("maix-asm", "unpack", "0x12345678001203a1")
        self.assertEqual(r1.returncode, 0, r1.stderr)
        data = json.loads(r1.stdout)
        self.assertEqual(data["op"], "LDI")
        self.assertEqual(data["values"]["eu"], 3)
        r2 = self._run("maix-asm", "compile", "examples/counter.ctrl", "--emit", "run")
        self.assertEqual(r2.returncode, 0, r2.stderr)
        self.assertIn("'value': 54", r2.stdout)

    def test_maix_sim_probes_and_tiles(self):
        r = self._run("maix-sim", "tiles", "examples/flow/projection.tile", "examples/linear.json")
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout)
        self.assertEqual(out["output"], [[0.0, -2.0], [7.0, 1.0]])

    def test_maix_prof_inspect(self):
        r = self._run("maix-prof", "inspect", "examples/timing.json")
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout)
        self.assertEqual(out["origin"], "synthetic")
        rp = self._run("maix-prof", "profile", "examples/top_detail_sample.txt")
        self.assertEqual(rp.returncode, 0, rp.stderr)
        self.assertEqual(json.loads(rp.stdout)["completed_count"], 8)
        ri = self._run("maix-prof", "isa", "examples/counter.ctrl")
        self.assertEqual(ri.returncode, 0, ri.stderr)
        self.assertEqual(json.loads(ri.stdout)["input_kind"], "controlc_source")

    def test_maix_bench_timing_and_scaling(self):
        r0 = self._run("maix-bench", "list")
        self.assertEqual(r0.returncode, 0, r0.stderr)
        self.assertIn("branch_skip", r0.stdout)
        self.assertIn("wait", r0.stdout)
        rh = self._run("maix-bench", "--help")
        self.assertIn("collective", rh.stdout)
        self.assertIn("tile-check", rh.stdout)
        self.assertIn("conditional", rh.stdout)
        self.assertIn("shift", rh.stdout)
        self.assertIn("native", rh.stdout)
        rt = self._run("maix-bench", "time", "--help")
        self.assertEqual(rt.returncode, 0, rt.stderr)
        rc = self._run("maix-client", "--help")
        self.assertEqual(rc.returncode, 0, rc.stderr)
        self.assertIn("info, run", rc.stdout)
        r1 = self._run("maix-bench", "timing", "examples/timing.json")
        self.assertEqual(r1.returncode, 0, r1.stderr)
        with tempfile.TemporaryDirectory() as td:
            base = {"origin": "board", "board": "test", "sdk": "OpenMaix", "runtime": "test",
                    "region": "sync_call", "shape": "s", "dtype": "BF16", "warmup": 3}
            for c, m in ((1, 3.109), (2, 1.608375), (4, 1.023022)):
                (Path(td) / f"demo_npu{c}.json").write_text(
                    json.dumps({**base, "mode": f"NPU{c}, one synchronous caller", "samples_ms": [m] * 203}),
                    encoding="utf-8",
                )
            r2 = self._run("maix-bench", "scaling", "demo", "--dir", td)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            out = json.loads(r2.stdout)
            self.assertEqual(out["operator"], "demo")
            self.assertAlmostEqual(out["medians_ms"][1], 1.608375, places=6)

    def test_unknown_subcommand_exits_2(self):
        for tool in ("maix-asm", "maix-sim", "maix-bench", "maix-client"):
            r = self._run(tool, "nonexistent-subcmd")
            self.assertEqual(r.returncode, 2)


if __name__ == "__main__":
    unittest.main()
