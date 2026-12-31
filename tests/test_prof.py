import json
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestProf(unittest.TestCase):
    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-B", str(ROOT / "prof.py"), *args],
            capture_output=True,
            text=True,
            cwd=str(ROOT),
        )

    def test_synthetic_trace_and_svg(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_svg = Path(td) / "gantt.svg"
            res = self._run("trace", "examples/trace.json", "--svg", str(out_svg), "--lang", "en")
            self.assertEqual(res.returncode, 0, res.stderr)
            data = json.loads(res.stdout)
            self.assertEqual(data["origin"], "synthetic")
            self.assertEqual(data["span"], 15.0)
            self.assertEqual(data["active_union"], 14.0)
            self.assertEqual(data["idle_total"], 1.0)
            self.assertEqual(data["swap_summary"]["ddr_swap_union"], 6.0)
            self.assertEqual(data["swap_summary"]["ddr_swap_overlapped"], 3.0)
            self.assertEqual(data["swap_summary"]["ddr_swap_exclusive"], 3.0)
            self.assertTrue(out_svg.is_file())
            ET.fromstring(out_svg.read_text(encoding="utf-8"))

    def test_sim_trace_model_cycle_and_hazard(self) -> None:
        sim_trace = {
            "origin": "sim",
            "time_unit": "model_cycle",
            "events": [
                {"name": "sdma_load0", "unit": "SDMA0", "core": 0, "ts": 0, "dur": 4, "cname": "SDMA", "slot": "A", "rw": "write", "pc": 0},
                {"name": "conv0", "unit": "CONV0", "core": 0, "ts": 4, "dur": 6, "cname": "CONV", "slot": "A", "rw": "read", "pc": 1},
                {"name": "sdma_load2", "unit": "SDMA0", "core": 0, "ts": 8, "dur": 4, "cname": "SDMA", "slot": "A", "rw": "write", "pc": 2},
                {"name": "sync0", "unit": "SYNC", "core": 0, "ts": 12, "dur": 1, "cname": "SYNC", "slot": None, "pc": 3},
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            tf = Path(td) / "sim_trace.json"
            svg = Path(td) / "sim.svg"
            tf.write_text(json.dumps(sim_trace), encoding="utf-8")
            res = self._run("trace", str(tf), "--svg", str(svg))
            self.assertEqual(res.returncode, 0, res.stderr)
            data = json.loads(res.stdout)
            self.assertEqual(data["origin"], "sim")
            self.assertEqual(data["time_unit"], "model_cycle")
            self.assertEqual(data["span"], 13.0)
            self.assertEqual(len(data["hazards"]), 1)
            self.assertEqual(data["hazards"][0]["slot"], "A")
            self.assertEqual(data["hazards"][0]["interval"], [8.0, 10.0])
            svg_txt = svg.read_text(encoding="utf-8")
            self.assertIn("model_cycle", svg_txt)
            ET.fromstring(svg_txt)

    def _make_board_timing_dir(self, td: Path) -> Path:
        base = {
            "origin": "board",
            "board": "MaixStation-test",
            "sdk": "OpenMaix-self-test",
            "runtime": "local-test",
            "region": "sync_call",
            "shape": "test_shape",
            "dtype": "BF16 graph, float32 I/O",
            "warmup": 3,
        }
        for name, meds in (("swiglu", (3.109, 1.608375, 1.023022)), ("big", (0.917, 0.596, 0.467))):
            for c, m in zip((1, 2, 4), meds):
                doc = {**base, "mode": f"NPU{c}, one synchronous caller", "samples_ms": [m * 1.2, m * 1.05, m * 1.02] + [m] * 200}
                (td / f"{name}_npu{c}.json").write_text(json.dumps(doc), encoding="utf-8")
        return td

    def test_board_timings_and_svg(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td) / "timing_in"
            tdir.mkdir()
            self._make_board_timing_dir(tdir)
            out_svg = Path(td) / "scaling.svg"
            res = self._run("board", str(tdir), "--svg", str(out_svg), "--lang", "zh")
            self.assertEqual(res.returncode, 0, res.stderr)
            data = json.loads(res.stdout)
            self.assertEqual(data["file_count"], 6)
            by_name = {row["workload"]: row for row in data["scaling"]}
            self.assertAlmostEqual(by_name["swiglu"]["npu4_speedup"], 3.04, places=2)
            self.assertAlmostEqual(by_name["big"]["npu4_speedup"], 1.96, places=2)
            self.assertTrue(out_svg.is_file())
            ET.fromstring(out_svg.read_text(encoding="utf-8"))

    def test_inspect_single_timing_and_svg(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_svg = Path(td) / "series.svg"
            res = self._run("inspect", "examples/timing.json", "--svg", str(out_svg), "--lang", "en")
            self.assertEqual(res.returncode, 0, res.stderr)
            data = json.loads(res.stdout)
            self.assertEqual(data["success"], 5)
            self.assertAlmostEqual(data["median_ms"], 4.0, places=5)
            ET.fromstring(out_svg.read_text(encoding="utf-8"))

    def test_diff_board_timings_and_regression_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            self._make_board_timing_dir(tdir)
            res = self._run("diff", str(tdir / "swiglu_npu1.json"), str(tdir / "swiglu_npu4.json"))
            self.assertEqual(res.returncode, 0, res.stderr)
            data = json.loads(res.stdout)
            self.assertEqual(data["kind"], "board_timing_diff")
            self.assertAlmostEqual(data["speedup_x"], 3.039, places=2)
            # Reversed diff should trip regression gate (exit code 3)
            reg = self._run("diff", str(tdir / "swiglu_npu4.json"), str(tdir / "swiglu_npu1.json"), "--max-regress-pct", "5.0")
            self.assertEqual(reg.returncode, 3)

    def test_diff_traces_rejects_mismatched_unit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            a = Path(td) / "a.json"
            b = Path(td) / "b.json"
            a.write_text(json.dumps({"origin": "sim", "time_unit": "model_cycle", "events": [{"name": "x", "ts": 0, "dur": 10}]}), encoding="utf-8")
            b.write_text(json.dumps({"origin": "sim", "time_unit": "us", "events": [{"name": "x", "ts": 0, "dur": 5}]}), encoding="utf-8")
            res = self._run("diff", str(a), str(b))
            self.assertEqual(res.returncode, 2)

    def test_flowsim_end_to_end_to_gantt(self) -> None:
        sim = subprocess.run(
            [sys.executable, "-B", "-m", "tools.flowsim", "examples/flow/send.flow", "examples/flow/receive.flow"],
            capture_output=True,
            text=True,
            cwd=str(ROOT),
        )
        self.assertEqual(sim.returncode, 0, sim.stderr)
        with tempfile.TemporaryDirectory() as td:
            tf = Path(td) / "flow.json"
            svg = Path(td) / "flow_gantt.svg"
            tf.write_text(sim.stdout, encoding="utf-8")
            res = self._run("trace", str(tf), "--svg", str(svg), "--lang", "en")
            self.assertEqual(res.returncode, 0, res.stderr)
            data = json.loads(res.stdout)
            self.assertEqual(data["origin"], "sim")
            self.assertEqual(data["time_unit"], "model_cycle")
            self.assertEqual(data["span"], 20.0)
            self.assertGreater(data["stall_union"], 0.0)
            self.assertLessEqual(data["work_union"], data["active_union"])
            svg_txt = svg.read_text(encoding="utf-8")
            self.assertIn("sim", svg_txt)
            self.assertIn("model_cycle", svg_txt)
            ET.fromstring(svg_txt)

    def test_tiles_end_to_end_to_gantt(self) -> None:
        sim = subprocess.run(
            [sys.executable, "-B", "-m", "tools.tiles", "examples/flow/projection.tile", "examples/linear.json"],
            capture_output=True,
            text=True,
            cwd=str(ROOT),
        )
        self.assertEqual(sim.returncode, 0, sim.stderr)
        with tempfile.TemporaryDirectory() as td:
            tf = Path(td) / "tiles.json"
            svg = Path(td) / "tiles_gantt.svg"
            tf.write_text(sim.stdout, encoding="utf-8")
            res = self._run("trace", str(tf), "--svg", str(svg), "--lang", "en")
            self.assertEqual(res.returncode, 0, res.stderr)
            data = json.loads(res.stdout)
            self.assertEqual(data["origin"], "sim")
            self.assertEqual(data["span"], 10.0)
            self.assertEqual(data["hazards"], [])
            ET.fromstring(svg.read_text(encoding="utf-8"))

    def test_diff_missing_file_exits_2_json(self) -> None:
        res = self._run("diff", "/nonexistent/before.json", "/nonexistent/after.json")
        self.assertEqual(res.returncode, 2)
        err = json.loads(res.stderr)
        self.assertIn("error", err)

    def test_rejects_bad_dur_with_exit_2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.json"
            bad.write_text(json.dumps({"origin": "sim", "events": [{"name": "x", "ts": 0, "dur": -1}]}), encoding="utf-8")
            res = self._run("trace", str(bad))
            self.assertEqual(res.returncode, 2)
            err = json.loads(res.stderr)
            self.assertIn("error", err)

    def test_profile_top_detail_sample_and_stdin(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_svg = Path(td) / "top.svg"
            res = self._run("profile", "examples/top_detail_sample.txt", "--svg", str(out_svg), "--lang", "en")
            self.assertEqual(res.returncode, 0, res.stderr)
            data = json.loads(res.stdout)
            self.assertEqual(data["kind"], "top_detail_profile")
            self.assertEqual(data["origin"], "example_procfs")
            self.assertEqual(data["record_count"], 8)
            self.assertEqual(data["completed_count"], 8)
            self.assertEqual(data["error_count"], 0)
            self.assertEqual(len(data["per_model"]), 2)
            self.assertEqual(len(data["per_queue"]), 2)
            by_m = {m["name"]: m for m in data["per_model"]}
            self.assertAlmostEqual(by_m["line_demo.axmodel/0"]["running_us"]["median"], 284.1, places=2)
            self.assertAlmostEqual(by_m["proj_demo.axmodel/0"]["running_us"]["median"], 840.9, places=2)
            svg_txt = out_svg.read_text(encoding="utf-8")
            self.assertIn("example_procfs", svg_txt)
            ET.fromstring(svg_txt)

            # Stdin '-' + --model filter + text format
            sample_text = (ROOT / "examples/top_detail_sample.txt").read_text(encoding="utf-8")
            stdin_res = subprocess.run(
                [sys.executable, "-B", str(ROOT / "prof.py"), "profile", "-", "--model", "line_demo", "--format", "text"],
                input=sample_text,
                capture_output=True,
                text=True,
                cwd=str(ROOT),
            )
            self.assertEqual(stdin_res.returncode, 0, stdin_res.stderr)
            self.assertIn("line_demo.axmodel/0", stdin_res.stdout)
            self.assertNotIn("proj_demo.axmodel/0", stdin_res.stdout)

    def test_profile_detects_board_procfs_and_anomalies(self) -> None:
        raw = "\n".join(
            [
                "35544065  10390481644  67  73625  285666  0  hc.axmodel/0    COMPLETED  51542  215002.875",
                "35544066  10390482100  21  23166  284792  0  hc.axmodel/0    COMPLETED  51542  210284.082",
                "35544067  10390482600  19  24000      -1  0  bad.axmodel/0   TIMEOUT    51542       0.000",
            ]
        )
        with tempfile.TemporaryDirectory() as td:
            tf = Path(td) / "top.txt"
            tf.write_text(raw, encoding="utf-8")
            res = self._run("profile", str(tf))
            self.assertEqual(res.returncode, 0, res.stderr)
            data = json.loads(res.stdout)
            self.assertEqual(data["origin"], "board_procfs")
            self.assertEqual(data["record_count"], 3)
            self.assertEqual(data["completed_count"], 2)
            self.assertEqual(data["error_count"], 1)
            self.assertEqual(data["anomalies"][0]["status"], "TIMEOUT")
            self.assertEqual(data["anomalies"][0]["running_ns"], -1)
            self.assertAlmostEqual(data["running_us"]["median"], 285.229, places=3)

    def test_isa_line_om_ctrl_hex_and_bin(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            om = Path(td) / "line.om"
            c = subprocess.run(
                [sys.executable, "-B", str(ROOT / "bin" / "maix-asm"), "line", "examples/flow/line.json", str(om)],
                capture_output=True,
                text=True,
                cwd=str(ROOT),
            )
            self.assertEqual(c.returncode, 0, c.stderr)
            r_om = self._run("isa", str(om))
            self.assertEqual(r_om.returncode, 0, r_om.stderr)
            d_om = json.loads(r_om.stdout)
            self.assertEqual(d_om["input_kind"], "OpenMaix.line.1")
            self.assertEqual(d_om["lane_count"], 2)
            self.assertGreater(d_om["word_count"], 40)
            self.assertEqual(d_om["unassigned_bit_words"], 0)
            self.assertEqual(d_om["wait_auth_units"].get("SDMA0"), 1)
            self.assertIn("SDMA0", d_om["eu_targets"])

            # .ctrl input
            r_ctrl = self._run("isa", "examples/counter.ctrl", "--format", "text")
            self.assertEqual(r_ctrl.returncode, 0, r_ctrl.stderr)
            self.assertIn("controlc_source", r_ctrl.stdout)
            self.assertIn("BRANCH_Z=", r_ctrl.stdout)

            # raw hex word with an unassigned bit set
            hex_f = Path(td) / "words.hex"
            hex_f.write_text("# sample\n0x12345678001203a1\n0x0000000000000100\n", encoding="utf-8")
            r_hex = self._run("isa", str(hex_f))
            self.assertEqual(r_hex.returncode, 0, r_hex.stderr)
            d_hex = json.loads(r_hex.stdout)
            self.assertEqual(d_hex["input_kind"], "hex_words")
            self.assertEqual(d_hex["word_count"], 2)
            self.assertEqual(d_hex["unassigned_bit_words"], 1)

            # binary .bin
            bin_f = Path(td) / "words.bin"
            bin_f.write_bytes((0x12345678001203A1).to_bytes(8, "little"))
            r_bin = self._run("isa", str(bin_f))
            self.assertEqual(r_bin.returncode, 0, r_bin.stderr)
            self.assertEqual(json.loads(r_bin.stdout)["input_kind"], "binary_u64_le")

    def test_correlate_and_svg_subcommands(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            om = Path(td) / "line.om"
            svg = Path(td) / "top_standalone.svg"
            subprocess.run(
                [sys.executable, "-B", str(ROOT / "bin" / "maix-asm"), "line", "examples/flow/line.json", str(om)],
                check=True,
                cwd=str(ROOT),
            )
            r_corr = self._run(
                "correlate",
                "examples/top_detail_sample.txt",
                str(om),
                "--model",
                "line_demo",
                "--bytes",
                "284100",
            )
            self.assertEqual(r_corr.returncode, 0, r_corr.stderr)
            data = json.loads(r_corr.stdout)
            self.assertEqual(data["kind"], "profile_isa_correlation")
            self.assertEqual(data["origin"], "example_procfs")
            self.assertEqual(data["derived"]["bytes"], 284100)
            # 284100 B / (284.1 us * 1000) == 1.0 GB/s
            self.assertAlmostEqual(data["derived"]["effective_gb_s_median"], 1.0, places=3)

            r_svg = self._run("svg", "examples/top_detail_sample.txt", str(svg), "--title", "Sample Top")
            self.assertEqual(r_svg.returncode, 0, r_svg.stderr)
            self.assertTrue(svg.is_file())
            txt = svg.read_text(encoding="utf-8")
            self.assertIn("Sample Top", txt)
            ET.fromstring(txt)

    def test_profile_and_correlate_errors_exit_2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            empty = Path(td) / "empty.txt"
            empty.write_text("# only comments\n", encoding="utf-8")
            r1 = self._run("profile", str(empty))
            self.assertEqual(r1.returncode, 2)
            self.assertIn("error", json.loads(r1.stderr))

            r2 = self._run("correlate", "examples/top_detail_sample.txt", "examples/counter.ctrl", "--bytes", "0")
            self.assertEqual(r2.returncode, 2)
            self.assertIn("error", json.loads(r2.stderr))

            bad_bin = Path(td) / "bad.bin"
            bad_bin.write_bytes(b"\x01\x02\x03")
            r3 = self._run("isa", str(bad_bin))
            self.assertEqual(r3.returncode, 2)
            self.assertIn("error", json.loads(r3.stderr))


if __name__ == "__main__":
    unittest.main()
