"""Tests of bench.py that need neither the compiler nor an NPU: python3 test_bench.py

A made-up device stands in for the NPU. It keeps the inputs it was given, as the real one does, and can be told to make
the mistakes the benchmark has to notice. If prof.py lies one folder up, the files written here are also given to it.
"""
import array
import contextlib
import importlib.util
import io
import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench                                               # noqa: E402  (puts ../client on the path)
import client                                              # noqa: E402
import plans                                               # noqa: E402

N = 8
TURNS = (1, 0), (0, 0), (0, 1), (1, 1)                     # (flag, which X), as in cases.py
MODEL = b"made-up graph: Y = X - D if flag else X + D\n"
REAL, STAND_IN = "made-up NPU", "made-up stand-in on a PC, not an NPU"


def floats(values):
    return array.array("f", values).tobytes()


def feed(n):
    flag, which = TURNS[n % 4]
    return dict(flag=struct.pack("<i", flag), X=floats(range(10 * which, 10 * which + N)), D=floats([3] * N))


def answer(f):
    x, d, flag = array.array("f", f["X"]), array.array("f", f["D"]), struct.unpack("<i", f["flag"])[0]
    return floats(a - b if flag else a + b for a, b in zip(x, d))


class Device(client.Device):
    """Answers the messages of client.py without a network. fault names the mistake to make."""
    loads = []

    def __init__(self, about=REAL, fault=None):
        self.text, self.fault, self.held, self.sent, self.calls, self.last = about, fault, {}, [], 0, None

    def close(self):
        pass

    def ask(self, kind, *parts):
        r = client.Reader(b"".join(bytes(memoryview(p).cast("B")) for p in parts))
        if kind == 1:
            return client.Reader(client.text(self.text))
        if kind == 2:
            Device.loads.append(bytes(r.data))
            self.held, self.calls, self.last = {}, 0, None
            tensor = lambda name, kind, n: client.text(name) + struct.pack("<IIqQ", kind, 1, n, 4 * n)
            return client.Reader(struct.pack("<II", 1, 3) + tensor("flag", 6, 1) + tensor("X", 3, N) + tensor("D", 3, N)
                                 + struct.pack("<I", 1) + tensor("Y", 3, N))
        if kind == 6:
            return client.Reader(b"")
        assert kind == 4
        r.num("I"), r.num("I")
        new = {}
        for _ in range(r.num("I")):
            name = r.text()
            new[name] = bytes(r.take(r.num("Q")))
        self.sent.append(sorted(new))
        if self.fault == "keeps the first flag":
            new.pop("flag", None) if "flag" in self.held else None
        if self.fault == "keeps the first X":
            new.pop("X", None) if "X" in self.held else None
        self.held.update(new)
        y = answer(self.held)
        self.calls += 1
        if self.fault == "result of the call before" and self.last:
            y, self.last = self.last, y
        else:
            self.last = y
        if self.fault == "not a number" and self.calls == 3:
            y = floats([math.nan] * N)
        if self.fault == "a little off" and self.calls == 3:
            y = floats([array.array("f", y)[0] + 4, *array.array("f", y)[1:]])
        if self.fault == "last digit" and self.calls > 4:
            y = floats(v * (1 + 2 ** -22) for v in array.array("f", y))
        return client.Reader(struct.pack("<IdII", 1, 100.0 + self.calls, 0, 1) + client.text("Y") + struct.pack("<Q", len(y)) + y)


class Folder(unittest.TestCase):
    """Every test gets OUT with one or more cases, built with "bench.py add" from input sets written here."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.out = self.root / "out"
        Device.loads = []
        (self.root / "graph.axmodel").write_bytes(MODEL)
        for n in range(4):
            d = self.root / "in" / str(n)
            d.mkdir(parents=True)
            f = feed(n)
            for name, data in f.items():
                if n == 0 or name != "D":                  # D is a weight: stored once
                    (d / f"{name}.bin").write_bytes(data)
            (d / "want_Y.bin").write_bytes(answer(f))
        self.add("one")

    def tearDown(self):
        self.tmp.cleanup()

    def add(self, name, *more):
        self.call("add", self.out, name, 1, self.root / "graph.axmodel", self.root / "in", *(more or ("--close", 1)))

    def call(self, *words):
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            code = bench.main([str(w) for w in words])
        return code, text.getvalue()

    def run_with(self, device, *more):
        made, client.Device = client.Device, lambda address=None: device
        try:
            return self.call("run", self.out, "--times", 12, "--warmup", 2, *more)
        finally:
            client.Device = made


class Right(Folder):
    def test_passes_and_sends_one_thing_at_a_time(self):
        d = Device()
        code, text = self.run_with(d)
        self.assertEqual(code, 0, text)
        self.assertIn("ok   one_1", text)
        self.assertIn("every number equal", text)
        self.assertIn("0 of   14", text)
        self.assertEqual(d.sent[:5], [["D", "X", "flag"], ["flag"], ["X"], ["flag"], ["X"]])
        self.assertEqual(len(d.sent), 14)
        self.assertTrue(all(len(s) == 1 for s in d.sent[1:]))

    def test_time_only(self):
        d = Device()
        made, client.Device = client.Device, lambda address=None: d
        try:
            code, text = self.call("time", self.root / "graph.axmodel", "--runs", 6, "--warmup", 2)
        finally:
            client.Device = made
        self.assertEqual(code, 0, text)
        self.assertEqual(d.sent, [["D", "X", "flag"]] + [[]] * 7)          # zeros once, then nothing is sent
        self.assertEqual(d.held["X"], bytes(4 * N))
        self.assertIn("6 calls after 2, inputs zero, results not checked: min 0.103  median 0.105  P95 0.108 ms", text)
        with self.assertRaises(SystemExit):
            self.call("time", self.root / "graph.axmodel", "--runs", 0)

    def test_stand_in_gives_no_times(self):
        code, text = self.run_with(Device(STAND_IN), "--json", self.root / "json")
        self.assertEqual(code, 0, text)
        self.assertIn("the times say nothing about the NPU", text)
        self.assertFalse((self.root / "json").exists())
        row = [line for line in text.splitlines() if line.startswith("one ")][0].split()
        self.assertEqual(row[2:4], ["-", "-"])

    def test_last_digit_is_counted_not_failed(self):
        self.out = self.root / "loose"
        self.add("loose", "--close", "0.999")
        code, text = self.run_with(Device(fault="last digit"))
        self.assertEqual(code, 0, text)
        self.assertRegex(text, r"cosine 0\.9999999 +10 of +14")

    def simulator(self, sets, change=lambda data: data):
        for n in sets:
            d = self.out / "one_1/sets" / str(n)
            (d / "sim_Y.bin").write_bytes(change((d / "want_Y.bin").read_bytes()))

    def last_column(self, device=None):
        code, text = self.run_with(device or Device())
        self.assertEqual(code, 0, text)
        return [line for line in text.splitlines() if line.startswith("one ")][0].split()[-1]

    def test_same_bytes_as_the_simulator(self):
        self.assertEqual(self.last_column(), "-")          # no simulator results at all
        self.simulator(range(3))
        self.assertEqual(self.last_column(), "-")          # one set has none: no "yes" for a part
        self.simulator(range(4))
        self.assertEqual(self.last_column(), "yes")
        self.simulator([3], lambda data: data[:-1] + bytes([data[-1] ^ 1]))
        self.assertEqual(self.last_column(), "no")

    def test_one_late_call_unlike_the_simulator(self):
        self.out = self.root / "loose"
        self.add("one", "--close", "0.999")
        self.simulator(range(4))
        self.assertEqual(self.last_column(Device(fault="last digit")), "no")

    def test_hidden_folder_is_left_alone(self):
        (self.out / "one_1").rename(self.out / ".one_1")
        with self.assertRaises(SystemExit) as e:
            self.run_with(Device())
        self.assertEqual(str(e.exception), "nothing to run")

    def test_add_refuses(self):
        with self.assertRaises(SystemExit):
            self.add("one")                                # exists already
        (self.root / "in/2/want_Y.bin").unlink()
        with self.assertRaises(SystemExit):
            self.add("two")                                # a set without the right answer


class Caught(Folder):
    def failed(self, device, reason, *more):
        code, text = self.run_with(device, *more)
        self.assertEqual(code, 1, text)
        self.assertRegex(text, "FAIL one_1: " + reason)
        self.assertNotIn("ok   one_1", text)
        return text

    def test_changed_right_answer(self):
        want = self.out / "one_1/sets/2/want_Y.bin"
        want.write_bytes(floats(v + 1 for v in array.array("f", want.read_bytes())))
        self.failed(Device(), "wrong result at call 3, input set 2, Y")

    def test_changed_model_file(self):
        with open(self.out / "one_1/compiled.axmodel", "ab") as f:
            f.write(b" ")
        self.failed(Device(), "compiled.axmodel is not the file that was made")
        self.assertEqual(Device.loads, [])                 # it was not even sent

    def test_missing_input(self):
        (self.out / "one_1/sets/0/D.bin").unlink()
        self.failed(Device(), "inputs or right answers are missing")

    def test_input_missing_in_one_set(self):
        (self.out / "one_1/sets/2/X.bin").unlink()
        self.failed(Device(), "an input is given in some sets only")

    def test_missing_right_answer(self):
        (self.out / "one_1/sets/3/want_Y.bin").unlink()
        self.failed(Device(), "inputs or right answers are missing")

    def test_result_of_the_call_before(self):
        self.failed(Device(fault="result of the call before"), "wrong result at call 2, input set 1")

    def test_flag_not_followed(self):
        self.failed(Device(fault="keeps the first flag"), "wrong result at call 2, input set 1")

    def test_input_not_loaded_again(self):
        self.failed(Device(fault="keeps the first X"), "wrong result at call 3, input set 2")

    def test_not_a_number(self):
        self.failed(Device(fault="not a number"), "the result has values that are not numbers")

    def test_a_little_off(self):
        self.failed(Device(fault="a little off"), "wrong result at call 3")

    def test_a_little_off_fails_a_loose_case_too(self):
        self.out = self.root / "loose"
        self.add("one", "--close", "0.9999")
        self.failed(Device(fault="a little off"), "wrong result at call 3, input set 2, Y: cosine 0.99")

    def test_wrong_result_on_hardware_stops_the_run(self):
        self.add("two")
        text = self.failed(Device(fault="a little off"), "wrong result")
        self.assertNotIn("two_1", text)
        self.assertEqual(len(Device.loads), 1)

    def test_stand_in_goes_on_after_a_wrong_result(self):
        self.add("two")
        text = self.failed(Device(STAND_IN, fault="not a number"), "the result has")
        self.assertIn("FAIL two_1", text)
        self.assertEqual(len(Device.loads), 2)


def prof():
    """prof.py of the repository, if this folder lies in it."""
    path = HERE.parent / "prof.py"
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location("prof", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["prof"] = module
    spec.loader.exec_module(module)
    return module


class ForProf(Folder):
    def test_json_has_what_prof_reads(self):
        code, text = self.run_with(Device(), "--json", self.root / "json", "--board", "a board")
        self.assertEqual(code, 0, text)
        files = sorted((self.root / "json").iterdir())
        self.assertEqual([f.name for f in files], ["one_npu1.json"])       # prof.py pairs NAME_npu1, _npu2, _npu4
        doc = json.loads(files[0].read_text())
        for key in ("origin", "region", "board", "mode", "shape", "runtime", "model_digest", "correctness"):
            self.assertIsInstance(doc[key], str, key)
        self.assertEqual((doc["origin"], doc["region"], doc["board"], doc["warmup"]), ("board", "sync_call", "a board", 2))
        self.assertIs(type(doc["warmup"]), int)
        self.assertEqual(len(doc["samples_ms"]), 14)
        self.assertTrue(all(type(v) is float and math.isfinite(v) and v > 0 for v in doc["samples_ms"]))
        timed = sorted(doc["samples_ms"][2:])
        row = [line for line in text.splitlines() if line.startswith("one ")][0].split()
        self.assertEqual(float(row[2]), round((timed[5] + timed[6]) / 2, 3))
        self.assertEqual(float(row[3]), round(timed[math.ceil(0.95 * 12) - 1], 3))
        p = prof()
        if p:
            stats = p._compute_timing_stats(doc, files[0])
            self.assertEqual((stats["attempts"], stats["success"], stats["errors"]), (12, 12, 0))
            self.assertAlmostEqual(stats["median_ms"], (timed[5] + timed[6]) / 2, places=5)
            self.assertAlmostEqual(stats["p95_ms"], timed[math.ceil(0.95 * 12) - 1], places=5)
            self.assertEqual(p.analyze_board_timings([self.root / "json"])["scaling"][0]["workload"], "one")

    def test_trace_keeps_six_fields(self):
        raw = dict(traceEvents=[
            dict(name="MATMUL", ph="X", pid="CORE0_npu-Compute", tid="CONV0.CORE", ts=0.5, dur=2.0, args=dict(config="not for the public")),
            dict(name="thread_name", ph="M", pid="CORE0_npu-Compute", tid="CONV0.CORE", args=dict(name="x")),
            dict(name="EMPTY", ph="X", pid="CORE0_npu-IO", tid="IDMA", ts=1.0, dur=0),
            dict(name="LOAD", ph="X", pid="CORE0_npu-IO", tid="IDMA", ts=0.0, dur=0.5, extra=1)])
        for given in raw, raw["traceEvents"]:
            trace = bench.public_trace(given)
            self.assertEqual((trace["origin"], trace["time_unit"]), ("sim", "us"))
            self.assertEqual([e["name"] for e in trace["traceEvents"]], ["MATMUL", "LOAD"])
            self.assertTrue(all(sorted(e) == sorted(bench.UNIT) for e in trace["traceEvents"]))
        p = prof()
        if p:
            path = self.root / "trace.json"
            path.write_text(json.dumps(trace))
            origin, unit, events, ignored = p.load_trace(path)
            self.assertEqual((origin, unit, len(events), ignored), ("sim", "us", 2, 0))
            self.assertEqual(p.analyze_trace(origin, unit, events, ignored)["span"], 2.5)


class Plans(unittest.TestCase):
    """The plans the message cases are compiled from, played in plain Python."""

    def start(self, cores):
        return [[100 * c + i for i in range(8)] for c in range(cores)]

    def test_sums(self):
        for name in ("exchange", "halving", "ring_sum"):
            for cores in (2, 4, 8):
                v = self.start(cores)
                total = [sum(column) for column in zip(*v)]
                self.assertEqual(plans.play(plans.PLANS[name](cores, 8), v), [total] * cores, (name, cores))

    def test_copies(self):
        for cores in (2, 4):
            v = self.start(cores)
            self.assertEqual(plans.play(plans.pairs(cores, 8), v), [v[c ^ 1] for c in range(cores)])
            self.assertEqual(plans.play(plans.ring_pass(cores, 8), v), [v[0]] * cores)
            mixed = [x for c, (a, b) in enumerate(plans.cut(8, cores)) for x in v[c][a:b]]
            self.assertEqual(plans.play(plans.ring_gather(cores, 8), v), [mixed] * cores)
        v = self.start(2)
        self.assertEqual(plans.play(plans.echo(2, 8), v), [v[0], v[0]])

    def test_refused(self):
        for make, cores in (plans.exchange, 3), (plans.halving, 6), (plans.pairs, 3), (plans.echo, 1):
            with self.assertRaises(ValueError):
                make(cores, 8)

    def test_cut(self):
        self.assertEqual(plans.cut(10, 4), [(0, 3), (3, 6), (6, 8), (8, 10)])


try:
    import numpy
except ImportError:
    numpy = None


@unittest.skipUnless(numpy, "needs numpy")
class Cases(unittest.TestCase):
    def test_one_thing_changes_between_calls(self):
        import cases
        self.assertEqual(cases.TURNS, TURNS)
        for name in ("branch", "branch_skip", "wait"):
            case = cases.CASES[name]
            sets = case.feeds(case.cores[0], 2)
            self.assertEqual(len(sets), 4, name)
            answers = [case.answer(f, case.cores[0])["Y"] for f in sets]
            for n in range(4):
                a, b = sets[n], sets[(n + 1) % 4]
                changed = [k for k in a if not numpy.array_equal(a[k], b[k])]
                self.assertEqual(changed, [["flag"], ["X"]][n % 2], (name, n))
                self.assertFalse(numpy.array_equal(answers[n], answers[(n + 1) % 4]), (name, n))

    def test_every_case_has_another_answer_for_the_next_set(self):
        import cases
        for name, case in cases.CASES.items():
            if name.startswith(("fp4", "experts")):
                continue                                   # large; make checks them
            sets = case.feeds(case.cores[-1], 3)
            answers = [case.answer(f, case.cores[-1])["Y"] for f in sets]
            for n in range(len(sets)):
                self.assertFalse(numpy.array_equal(answers[n], answers[(n + 1) % len(sets)]), (name, n))

    def test_four_bit_round_trip(self):
        import fp4
        rng = numpy.random.default_rng(1)
        w = rng.normal(size=(8, 64)).astype("f4")
        codes, scale, scale2 = fp4.pack(w)
        self.assertEqual((codes.shape, scale.shape), ((8, 32), (8, 4)))
        back = fp4.unpack(codes, scale, scale2)
        self.assertGreater(float((w * back).sum() / math.sqrt((w * w).sum() * (back * back).sum())), 0.99)
        again = fp4.pack(back)
        self.assertTrue(numpy.array_equal(fp4.unpack(*again), back))       # what is already four-bit stays as it is
        with self.assertRaises(ValueError):
            fp4.pack(numpy.ones((2, 10), "f4"))


if __name__ == "__main__":
    unittest.main()
