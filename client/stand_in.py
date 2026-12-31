"""Stand-in for the NPU on a PC: speaks the same messages as npu_serve, computes with other means.

  python3 stand_in.py [--port 8861] [--folder .]

  graph.onnx         computed by the reference code of the onnx package in 32-bit numbers: is the program right?
  --native           use OpenMaix's own local line and device-graph simulators
  --with FILE.py     your own simulator: FILE.py defines load(data) -> object with .inputs, .outputs (lists of
                     (name, type number, shape)) and .run({name: bytes}) -> {name: bytes}; load returns None for files it does not know

The microseconds in the answers are the time of this PC. They say nothing about the NPU.
Needs numpy and onnx.
"""
import argparse
import importlib.util
import io
import socket
import socketserver
import struct
import time

import numpy as np
import onnx

from client import NpuError, Reader, receive, send, text

# number in the messages, number in onnx files
TYPE = {onnx.TensorProto.UINT8: 1, onnx.TensorProto.UINT16: 2, onnx.TensorProto.FLOAT: 3, onnx.TensorProto.INT16: 4,
        onnx.TensorProto.INT8: 5, onnx.TensorProto.INT32: 6, onnx.TensorProto.UINT32: 7, onnx.TensorProto.DOUBLE: 8,
        onnx.TensorProto.BOOL: 1,                          # one byte, 0 or 1
        16: 9, 10: 10, 17: 11, 23: 15}                     # BFLOAT16, FLOAT16, FLOAT8E4M3FN, FLOAT4E2M1: custom/native simulators
NUMPY = {1: "<u1", 2: "<u2", 3: "<f4", 4: "<i2", 5: "<i1", 6: "<i4", 7: "<u4", 8: "<f8"}
BITS = {9: 16, 10: 16, 11: 8, 15: 4}


def size(t, shape):
    n = int(np.prod(shape, dtype=int))
    return (n * BITS[t] + 7) // 8 if t in BITS else n * np.dtype(NUMPY[t]).itemsize


def declared(values):
    out = []
    for v in values:
        t = v.type.tensor_type
        if t.elem_type not in TYPE:
            raise NpuError(f"{v.name} has a type that is not supported here")
        if not all(d.dim_value for d in t.shape.dim):
            raise NpuError(f"{v.name} has a size that is not fixed")
        out.append((v.name, TYPE[t.elem_type], [d.dim_value for d in t.shape.dim]))
    return out


class OnnxGraph:
    def __init__(self, model):
        from onnx.reference import ReferenceEvaluator
        constant = {t.name for t in model.graph.initializer}
        self.inputs = declared([v for v in model.graph.input if v.name not in constant])
        self.outputs = declared(model.graph.output)
        if any(t not in NUMPY for _, t, _ in [*self.inputs, *self.outputs]):
            raise NpuError("short number formats need a compiled graph here")
        self.code = ReferenceEvaluator(model)
        self.truth = {v.name for v in model.graph.input if v.type.tensor_type.elem_type == onnx.TensorProto.BOOL}

    def run(self, feed):
        feed = {n: np.frombuffer(feed[n], "?" if n in self.truth else NUMPY[t]).reshape(s) for n, t, s in self.inputs}
        out = self.code.run([n for n, _, _ in self.outputs], feed)
        for (n, _, s), a in zip(self.outputs, out):
            if list(a.shape) != s:
                raise NpuError(f"{n} came out as {list(a.shape)}, the file says {s}")
        return {n: np.ascontiguousarray(a, NUMPY[t]).tobytes() for (n, t, _), a in zip(self.outputs, out)}


class Loaded:
    def __init__(self, code):
        self.code = code
        self.size = {n: size(t, s) for n, t, s in [*code.inputs, *code.outputs]}
        self.data = {n: bytes(self.size[n]) for n, _, _ in code.inputs}
        self.out = {n: bytes(self.size[n]) for n, _, _ in code.outputs}
        self.joined = {}                                  # input -> (graph number, output)


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        self.graphs, self.next = {}, 1
        self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)   # an answer goes out in several pieces
        try:
            while True:
                head = receive(self.request, 16)
                kind, n = struct.unpack("<IQ", head[4:])
                if head[:4] != b"NPU1":
                    return
                data = receive(self.request, n)
                try:
                    if not 1 <= kind <= 7:
                        raise NpuError(f"unknown request {kind}")
                    answer = [self.about, self.load, self.load_there, self.run, self.join, self.drop, self.series][kind - 1](Reader(data))
                except Exception as e:                    # any fault of one request goes to the client; the connection stays
                    print(f"request {kind}: {e}", flush=True)
                    send(self.request, 1, str(e).encode())
                else:
                    send(self.request, 0, *answer)
        except ConnectionError:
            pass

    def at(self, number):
        if number not in self.graphs:
            raise NpuError(f"no graph {number}")
        return self.graphs[number]

    def named(self, table, name):
        if name not in table:
            raise NpuError(f"no tensor {name}")
        return table[name]

    def about(self, r):
        return [text("stand-in on a PC, not an NPU")]

    def load(self, r):
        return self.add(bytes(r.data))

    def load_there(self, r):
        name = r.text()
        if name.startswith("/") or ".." in name:
            raise NpuError(f"{name} is outside the folder")
        with open(f"{self.server.folder}/{name}", "rb") as f:
            return self.add(f.read())

    def add(self, data):
        code = self.server.extra(data) if self.server.extra else None
        if code is None:
            try:
                model = onnx.load(io.BytesIO(data))
                assert model.graph.node
            except Exception:
                raise NpuError("not a graph file") from None
            compiled = any(n.domain not in ("", "ai.onnx") or not onnx.defs.has(n.op_type) for n in model.graph.node)
            if compiled:
                raise NpuError("compiled graphs require --native or --with a local simulator")
            code = OnnxGraph(model)
        self.graphs[self.next] = Loaded(code)
        answer = [struct.pack("<I", self.next)]
        self.next += 1
        for table in code.inputs, code.outputs:
            answer.append(struct.pack("<I", len(table)))
            for n, t, s in table:
                answer.append(text(n) + struct.pack(f"<II{len(s)}qQ", t, len(s), *s, self.graphs[self.next - 1].size[n]))
        return answer

    def run(self, r):
        g, calls = self.at(r.num("I")), r.num("I")
        if not calls <= 1000000:
            raise NpuError(f"{calls} calls")
        for _ in range(r.num("I")):
            n = r.text()
            self.named(g.data, n)
            if n in g.joined:
                raise NpuError(f"{n} is joined to another graph")
            b = bytes(r.take(r.num("Q")))
            if len(b) != g.size[n]:
                raise NpuError(f"{n} needs {g.size[n]} bytes, got {len(b)}")
            g.data[n] = b
        want = [r.text() for _ in range(r.num("I"))]
        for n in want:
            self.named(g.out, n)
        if r.at != len(r.data):
            raise NpuError("bytes too many")
        us, differ, first = [], 0, None
        for i in range(calls):
            us.append(self.call(g))
            first = first or g.out
            differ += g.out != first
        answer = [struct.pack(f"<I{calls}dII", calls, *us, differ, len(want))]
        for n in want:
            answer += [text(n) + struct.pack("<Q", g.size[n]), g.out[n]]
        return answer

    def call(self, g):
        feed = {n: self.graphs[g.joined[n][0]].out[g.joined[n][1]] if n in g.joined else b for n, b in g.data.items()}
        t = time.perf_counter()
        out = g.code.run(feed)
        t = (time.perf_counter() - t) * 1e6
        for n in g.out:
            if len(out[n]) != g.size[n]:
                raise NpuError(f"{n} came out with {len(out[n])} bytes, not {g.size[n]}")
        g.out = {n: bytes(out[n]) for n in g.out}
        return t

    def series(self, r):
        rounds, n = r.num("I"), r.num("I")
        if not n or not rounds or rounds * n > 1000000:
            raise NpuError(f"{rounds} rounds of {n} graphs")
        graphs = [self.at(r.num("I")) for _ in range(n)]
        us = [self.call(g) for _ in range(rounds) for g in graphs]
        return [struct.pack(f"<I{len(us)}d", len(us), *us)]

    def join(self, r):
        a, x, number, y = self.at(r.num("I")), r.text(), r.num("I"), r.text()
        b = self.at(number)
        self.named(a.data, x), self.named(b.out, y)
        if a is b:
            raise NpuError("a graph cannot feed itself")
        if x in a.joined:
            raise NpuError(f"{x} is joined already")
        kind = lambda table, n: next(t for m, t, _ in table if m == n)
        if a.size[x] != b.size[y] or kind(a.code.inputs, x) != kind(b.code.outputs, y):
            raise NpuError(f"{y} and {x} have different types or sizes")
        a.joined[x] = number, y
        return []

    def drop(self, r):
        number = r.num("I")
        self.at(number)
        for i, g in self.graphs.items():
            if any(j == number for j, _ in g.joined.values()):
                raise NpuError(f"graph {i} still reads from graph {number}")
        del self.graphs[number]
        return []


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = daemon_threads = True
    extra, folder = None, "."


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8861)
    p.add_argument("--folder", default=".")
    options = p.add_mutually_exclusive_group()
    options.add_argument("--native", action="store_true",help="Only use OpenMaix simulators")
    options.add_argument("--with", dest="extra", help="FILE.py with your own simulator")
    args = p.parse_args()
    with Server(("127.0.0.1", args.port), Handler) as s:
        s.folder = args.folder
        if args.native:
            import maix_sim
            from optional import device_backend
            def native_load(data):
                code = maix_sim.load(data)
                if code is None:
                    code = device_backend.load(data)
                if code is None:
                    raise NpuError("not a supported OpenMaix image")
                return code
            s.extra = native_load
        if args.extra:
            spec = importlib.util.spec_from_file_location("extra", args.extra)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            s.extra = module.load
        print(f"ready on 127.0.0.1:{s.server_address[1]}", flush=True)
        s.serve_forever()


if __name__ == "__main__":
    main()
