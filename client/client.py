"""Run graphs on the NPU of a MaixStation, or on a stand-in on your PC, with the same program. Python standard library only.

    from client import Device
    npu = Device("127.0.0.1:8861")                 # npu_serve on MaixStation, or stand_in.py on a PC
    graph = npu.load("swiglu.axmodel")             # sends the file; load("name", there=True) uses a file on the other side
    y = graph.run({"X": x})["Y"]                   # x: anything with a buffer, for example a numpy array or array.array
    y[0, 5], graph.us                              # a float, and the time of the NPU call in microseconds

    python3 client.py info  GRAPH
    python3 client.py run   GRAPH INDIR OUTDIR [N]       NAME.bin in, NAME.bin out; checks want_NAME.bin if there is one

NPU_SERVER chooses another address than 127.0.0.1:8861.

Messages: 16 bytes "NPU1", kind (u32), length (u64), then that many bytes, all little endian. A text is its length (u32)
and UTF-8. An answer has kind 0, or kind 1 with the reason as plain text; the connection stays usable after an error.
  1 what are you    -                                                            -> text
  2 load            the file                                                     -> graph u32, inputs, outputs
  3 load by name    text                                                         -> the same
                      inputs, outputs: count u32, then name, type u32, dimensions u32, each i64, bytes u64
  4 run             graph u32, calls u32, count u32, (input, bytes u64, data)..., count u32, output...
                                                                                 -> calls u32, microseconds f64 each,
                      calls with another result than the first u32, count u32, (output, bytes u64, data)...
                      an input that is not sent keeps its last contents
  5 join            graph u32, input, other graph u32, output                    -> -     no copy between the two
                      0 calls: only store the inputs and fetch the outputs
  6 drop            graph u32                                                    -> -
  7 series          rounds u32, count u32, graph u32...                          -> count u32, microseconds f64 each
                      runs the graphs in this order, all of them once per round; no message in between
"""
import math
import os
import socket
import struct
import sys

TYPES = {1: ("uint8", "B"), 2: ("uint16", "H"), 3: ("float32", "f"), 4: ("int16", "h"), 5: ("int8", "b"), 6: ("int32", "i"), 7: ("uint32", "I"), 8: ("float64", "d"), 9: ("bfloat16", None),
         10: ("float16", None), 11: ("fp8 e4m3", None), 15: ("fp4 e2m1", None)}         # None: raw bytes; fp4 packs two numbers in a byte, the first one low


class NpuError(RuntimeError):
    pass


def text(s):
    b = s.encode()
    return struct.pack("<I", len(b)) + b


class Reader:
    """Takes numbers, texts and data from a received message, in order."""

    def __init__(self, data):
        self.data, self.at = memoryview(data), 0

    def take(self, n):
        if self.at + n > len(self.data):
            raise NpuError("the message is too short")
        self.at += n
        return self.data[self.at - n:self.at]

    def num(self, code):
        return struct.unpack("<" + code, self.take(struct.calcsize("<" + code)))[0]

    def text(self):
        return bytes(self.take(self.num("I"))).decode()


def receive(sock, n):
    data = bytearray(n)
    view = memoryview(data)
    while view:
        k = sock.recv_into(view)
        if not k:
            raise ConnectionError("the other side closed the connection")
        view = view[k:]
    return data


def send(sock, kind, *parts):
    parts = [memoryview(p).cast("B") for p in parts]
    sock.sendall(b"NPU1" + struct.pack("<IQ", kind, sum(map(len, parts))))
    for p in parts:
        sock.sendall(p)


class Tensor:
    def __init__(self, r):
        self.name, self.type = r.text(), r.num("I")
        self.shape = tuple(r.num("q") for _ in range(r.num("I")))
        self.bytes = r.num("Q")
        self.kind, self.code = TYPES.get(self.type, (f"type {self.type}", None))

    def __repr__(self):
        return f"{self.name} {self.kind} {list(self.shape)}"

    def check(self, value):
        v = memoryview(value)
        if self.code and v.format not in ("B", self.code) and v.itemsize > 1:
            raise NpuError(f"{self.name} is {self.kind}, the given data is '{v.format}'")
        if v.nbytes != self.bytes:
            raise NpuError(f"{self.name} needs {self.bytes} bytes {list(self.shape)}, got {v.nbytes}")
        return v if v.c_contiguous else memoryview(v.tobytes())

    def view(self, data):
        n = struct.calcsize(self.code) if self.code else 0
        return data.cast(self.code, self.shape) if n and self.shape and n * math.prod(self.shape) == len(data) else data


class Graph:
    def __init__(self, device, answer):
        self.device, self.id = device, answer.num("I")
        self.inputs = {t.name: t for t in (Tensor(answer) for _ in range(answer.num("I")))}
        self.outputs = {t.name: t for t in (Tensor(answer) for _ in range(answer.num("I")))}
        self.us, self.differ = 0.0, 0
        self.fed = set()                                      # inputs that have contents

    def run(self, feed=None, want=None, calls=1):
        """Outputs by name. want: names of the outputs to fetch (all by default). calls: repeat, self.us is then a list and
        self.differ the number of calls with another result than the first; 0 only stores inputs and fetches outputs."""
        feed, want = feed or {}, list(self.outputs) if want is None else list(want)
        for n in feed:
            if n not in self.inputs:
                raise NpuError(f"no input {n}; the graph has {', '.join(self.inputs)}")
        missing = set(self.inputs) - self.fed - set(feed)
        if missing and calls:
            raise NpuError(f"never given: {', '.join(sorted(missing))}")
        parts = [struct.pack("<III", self.id, calls, len(feed))]
        for n, v in feed.items():
            v = self.inputs[n].check(v)
            parts += [text(n) + struct.pack("<Q", v.nbytes), v]
        parts.append(struct.pack("<I", len(want)) + b"".join(map(text, want)))
        a = self.device.ask(4, *parts)
        us = [a.num("d") for _ in range(a.num("I"))]
        self.us, self.differ = us[0] if calls == 1 else us, a.num("I")
        self.fed |= set(feed)
        result = {}
        for _ in range(a.num("I")):
            n = a.text()
            result[n] = self.outputs[n].view(a.take(a.num("Q")))
        return result

    def join(self, name, other, output):
        """Read this input straight from the output of another graph, without a copy."""
        self.device.ask(5, struct.pack("<I", self.id), text(name), struct.pack("<I", other.id), text(output))
        self.fed.add(name)

    def drop(self):
        self.device.ask(6, struct.pack("<I", self.id))


class Device:
    def __init__(self, address=None, timeout=600):
        host, port = (address or os.environ.get("NPU_SERVER", "127.0.0.1:8861")).rsplit(":", 1)
        self.sock = socket.create_connection((host, int(port)), timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def ask(self, kind, *parts):
        send(self.sock, kind, *parts)
        head = receive(self.sock, 16)
        if head[:4] != b"NPU1":
            raise ConnectionError("the other side does not speak this protocol")
        kind, n = struct.unpack("<IQ", head[4:])
        data = receive(self.sock, n)
        if kind:
            raise NpuError(data.decode(errors="replace"))
        return Reader(data)

    def about(self):
        return self.ask(1).text()

    def load(self, path, there=False):
        if there:
            return Graph(self, self.ask(3, text(path)))
        with open(path, "rb") as f:
            return Graph(self, self.ask(2, f.read()))

    def series(self, graphs, rounds=1):
        """Run joined graphs one after the other on the other side, without a message in between, for example the layers
        of a model. Give the inputs before and fetch the outputs after with run(calls=0). Returns microseconds[round][graph]."""
        for g in graphs:
            if set(g.inputs) - g.fed:
                raise NpuError(f"never given: {', '.join(sorted(set(g.inputs) - g.fed))}")
        a = self.ask(7, struct.pack(f"<II{len(graphs)}I", rounds, len(graphs), *(g.id for g in graphs)))
        us = [a.num("d") for _ in range(a.num("I"))]
        return [us[i:i + len(graphs)] for i in range(0, len(us), len(graphs))]

    def close(self):
        self.sock.close()

    __enter__ = lambda self: self
    __exit__ = lambda self, *_: self.close()


def compare(got, want):
    """Largest difference, largest wanted value, cosine."""
    if not all(map(math.isfinite, got)):
        raise NpuError("the result has values that are not numbers")
    dot, gg, ww = (math.fsum(map(lambda a, b: a * b, a, b)) for a, b in ((got, want), (got, got), (want, want)))
    return max(abs(a - b) for a, b in zip(got, want)), max(map(abs, want)), dot / math.sqrt(gg * ww) if gg and ww else float(gg == ww)


def main(argv):
    if len(argv) < 3 or argv[1] not in ("info", "run") or argv[1] == "run" and len(argv) not in (5, 6):
        raise SystemExit(__doc__)
    with Device() as npu:
        g = npu.load(argv[2])
        if argv[1] == "info":
            print(npu.about())
            for word, ts in ("in ", g.inputs), ("out", g.outputs):
                for t in ts.values():
                    print(word, t, t.bytes, "bytes")
            return
        source, target, n = argv[3], argv[4], int(argv[5]) if len(argv) > 5 else 1
        os.mkdir(target)
        read = lambda name: open(f"{source}/{name}.bin", "rb").read()
        out = g.run({name: read(name) for name in g.inputs}, calls=n)
        us = sorted(g.us if n > 1 else [g.us])
        print(f"{n} calls: min {us[0] / 1e3:.3f}  median {(us[(n - 1) // 2] + us[n // 2]) / 2e3:.3f}  P95 {us[(95 * n + 99) // 100 - 1] / 1e3:.3f} ms; unlike the first: {g.differ}")
        for name, value in out.items():
            with open(f"{target}/{name}.bin", "wb") as f:
                f.write(value)
            if os.path.exists(f"{source}/want_{name}.bin") and g.outputs[name].code == "f":
                want = memoryview(g.outputs[name].check(read("want_" + name))).cast("f")
                print("%s: largest difference %.6g (largest value %.6g), cosine %.6f" % (name, *compare(memoryview(value).cast("B").cast("f"), want)))


if __name__ == "__main__":
    try:
        main(sys.argv)
    except (NpuError, OSError) as e:
        raise SystemExit(f"FAIL {e}")
