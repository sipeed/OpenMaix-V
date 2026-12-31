"""Speed and correctness of small NPU programs: messages between cores, a decision taken while running, four-bit matrices,
experts, and any graph you compiled yourself.

  python3 bench.py list                                    what there is
  python3 bench.py add OUT NAME CORES MODEL.axmodel INPUTS a graph of your own; INPUTS/0, INPUTS/1 ... hold NAME.bin, want_NAME.bin
  python3 bench.py run OUT [CASE ...] [--times 200]        on MaixStation (client/npu_serve) or on a PC (client/stand_in.py --native)
  python3 bench.py time MODEL [--runs 50]                  only the time of any graph, all inputs zero, nothing is checked

add writes OUT/CASE_CORES/: compiled.axmodel, sets/N/ with input sets and reference answers, case.json.
run gives every call another input set, so a result left over from the call before is noticed, compares every answer with the
one worked out on the CPU, and counts calls whose bytes differ from the first call with the same inputs (the bytes
themselves are compared, call by call, also with any stored simulator result). An input is sent
only when its bytes differ from what the graph already holds. Only the standard library is needed for run. With --json DIR
the times of every call are written to DIR/CASE_npuCORES.json in the form prof.py reads.
"""
import argparse
import json
import math
import os
import shutil
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "client")]
UNIT = ("name", "ph", "pid", "tid", "ts", "dur")


def public_trace(trace):
    """Of the simulator's record only what ran where and when: name, unit, start and duration."""
    events = trace["traceEvents"] if isinstance(trace, dict) else trace
    events = [{k: e[k] for k in UNIT} for e in events if e.get("ph") == "X" and e.get("dur", 0) > 0]
    return dict(origin="sim", time_unit="us", traceEvents=events)


def cosine(a, b):
    a, b = a.ravel().astype("f8"), b.ravel().astype("f8")
    return float(a @ b / math.sqrt((a @ a) * (b @ b))) if a.any() and b.any() else 0.0


def write_case(place, name, cores, about, close, cycles):
    (place / "case.json").write_text(json.dumps(dict(name=name, cores=cores, about=about, close=close, simulated_cycles=cycles,
                                                     model_crc32=f"{zlib.crc32((place / 'compiled.axmodel').read_bytes()):08x}"), indent=1) + "\n")


def add(args):
    place = args.out / f"{args.name}_{args.cores}"
    if place.exists():
        raise SystemExit(f"{place} exists")
    sets = sorted((d for d in args.inputs.iterdir() if d.name.isdigit()), key=lambda d: int(d.name))
    if not sets or not all(list(d.glob("want_*.bin")) for d in sets):
        raise SystemExit(f"{args.inputs} needs folders 0, 1, ... each with inputs and want_NAME.bin")
    (place / "sets").mkdir(parents=True)
    shutil.copy(args.model, place / "compiled.axmodel")
    for n, d in enumerate(sets):
        shutil.copytree(d, place / "sets" / str(n))
    write_case(place, args.name, args.cores, args.about, args.close, [])
    print(f"{place}: {len(sets)} input set{'s' if len(sets) > 1 else ''}")


def measure(npu, place, times, warmup):
    """Calls the graph warmup + times times, each time with the next input set."""
    from client import NpuError, compare
    case = json.loads((place / "case.json").read_text())
    model = (place / "compiled.axmodel").read_bytes()
    if f"{zlib.crc32(model):08x}" != case["model_crc32"]:
        raise NpuError("compiled.axmodel is not the file that was made")
    g = npu.load(place / "compiled.axmodel")
    folders = sorted((d for d in (place / "sets").iterdir()), key=lambda d: int(d.name))
    feeds = [{n: (d / f"{n}.bin").read_bytes() for n in g.inputs if (d / f"{n}.bin").exists()} for d in folders]
    wants = [{n: (d / f"want_{n}.bin").read_bytes() for n in g.outputs if (d / f"want_{n}.bin").exists()} for d in folders]
    simulated = [{n: (d / f"sim_{n}.bin").read_bytes() for n in g.outputs if (d / f"sim_{n}.bin").exists()} for d in folders]
    if not all(set(w) == set(g.outputs) for w in wants) or set(feeds[0]) != set(g.inputs):
        raise NpuError("inputs or right answers are missing")
    changed = set().union(*feeds[1:])                      # the rest is given once, in set 0
    if changed and any(changed - set(f) for f in feeds):
        raise NpuError("an input is given in some sets only")
    ms, first, nearest, unlike, like_sim, held = [], {}, 1.0, 0, True, {}
    for i in range(warmup + times):
        n = i % len(feeds)
        new = {k: v for k, v in feeds[n].items() if held.get(k) != v}     # only what differs from what the graph holds
        held.update(new)
        out = g.run(new)
        ms.append(g.us / 1000)
        for name, want in wants[n].items():
            data = bytes(memoryview(out[name]).cast("B"))
            if (n, name) in first and data == first[n, name][0]:
                near = first[n, name][1]                   # every byte as in the first call with this set: same verdict
            else:
                near = 1.0
                if data != want:
                    near = min(compare(memoryview(data).cast("f"), memoryview(want).cast("f"))[2], 0.9999999) if g.outputs[name].code == "f" else 0.0
                unlike += (n, name) in first
                first.setdefault((n, name), (data, near))
            if name in simulated[n]:
                like_sim &= data == simulated[n][name]
            nearest = min(nearest, near)
            if not near >= case["close"]:
                raise NpuError(f"wrong result at call {i + 1}, input set {n}, {name}: cosine {near:.7f}, needed {case['close']}")
    g.drop()
    s = sorted(ms[warmup:])
    return dict(case, sets=len(feeds), calls=len(ms), samples_ms=ms, warmup=warmup, median=(s[(len(s) - 1) // 2] + s[len(s) // 2]) / 2,
                p95=s[math.ceil(0.95 * len(s)) - 1], nearest=nearest, unlike=unlike, like_simulator=like_sim if all(set(s) == set(g.outputs) for s in simulated) else None)   # no "yes" for a part


def run(args):
    from client import Device, NpuError
    places = sorted(p.parent for p in args.out.glob("*/case.json") if not p.parent.name.startswith("."))   # .NAME is being made
    if args.case:
        places = [p for p in places if json.loads((p / "case.json").read_text())["name"] in args.case]
    if not places:
        raise SystemExit("nothing to run")
    done, failed = [], 0
    with Device(args.server) as npu:
        about = npu.about()
        real = "not an NPU" not in about
        print(about + ("" if real else ": answers are checked, the times say nothing about the NPU"), flush=True)
        for place in places:
            try:
                r = measure(npu, place, args.times, args.warmup)
            except (NpuError, OSError, ValueError) as e:
                failed += 1
                print(f"FAIL {place.name}: {e}", flush=True)
                if real:
                    break                                  # do not go on with a device that gave a wrong answer
                continue
            done.append(r)
            print(f"ok   {place.name}", flush=True)
            if args.json and real:
                args.json.mkdir(parents=True, exist_ok=True)
                (args.json / f"{r['name']}_npu{r['cores']}.json").write_text(json.dumps(dict(
                    origin="board", board=args.board, runtime=about, mode=f"{r['cores']} core(s), one caller", model_digest="crc32:" + r["model_crc32"], shape=r["about"],
                    correctness=f"lowest cosine {r['nearest']:.7f} over {r['sets']} input sets; {r['unlike']} of {r['calls']} calls unlike the first with the same inputs",
                    region="sync_call", warmup=r["warmup"], samples_ms=r["samples_ms"]), indent=1) + "\n")
    print(f"\n{'case':14}{'cores':>5}{'median ms':>11}{'P95 ms':>9}{'simulated cycles':>18}  {'answer':22}{'unlike the first':>16}  same bytes as the simulator")
    for r in sorted(done, key=lambda r: -r["median"] if real else -max(r["simulated_cycles"] or [0])):
        c = r["simulated_cycles"]
        print(f"{r['name']:14}{r['cores']:5}" + (f"{r['median']:11.3f}{r['p95']:9.3f}" if real else f"{'-':>11}{'-':>9}")
              + f"{(str(c[0]) if len(set(c)) == 1 else f'{min(c)}..{max(c)}') if c else '-':>18}  "
              + f"{'every number equal' if r['nearest'] == 1 else 'cosine %.7f' % r['nearest']:22}{r['unlike']:9} of {r['calls']:4}  " + {True: "yes", False: "no", None: "-"}[r["like_simulator"]])
    return 1 if failed else 0


def quantiles(ms):
    """Median and 95th percentile as prof.py computes them."""
    s = sorted(ms)
    return (s[(len(s) - 1) // 2] + s[len(s) // 2]) / 2, s[math.ceil(0.95 * len(s)) - 1]


def time(args):
    """How long one call takes, for a graph without inputs and answers at hand. Says nothing about right or wrong."""
    from client import Device
    with Device(args.server) as npu:
        about = npu.about()
        g = npu.load(args.model)
        ms = []
        for i in range(args.warmup + args.runs):
            g.run({} if i else {n: bytes(t.bytes) for n, t in g.inputs.items()})
            ms.append(g.us / 1000)
        g.drop()
    median, p95 = quantiles(ms[args.warmup:])
    print(about + ("" if "not an NPU" not in about else ": these are times of the PC, they say nothing about the NPU"))
    print(f"{args.model}: {args.runs} calls after {args.warmup}, inputs zero, results not checked: min {min(ms[args.warmup:]):.3f}  median {median:.3f}  P95 {p95:.3f} ms")
    return 0


def show(args):
    from cases import CASES
    for name, c in CASES.items():
        print(f"{name:12} cores {'/'.join(map(str, c.cores)):6} {c.about}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True, metavar="{list,add,run,time}")
    sub.add_parser("list").set_defaults(go=show)
    q = sub.add_parser("add")
    q.add_argument("out", type=Path), q.add_argument("name"), q.add_argument("cores", type=int), q.add_argument("model", type=Path), q.add_argument("inputs", type=Path)
    q.add_argument("--close", type=float, default=0.999, help="lowest cosine accepted, 1 means every number equal")
    q.add_argument("--about", default="")
    q.set_defaults(go=add)
    q = sub.add_parser("run")
    q.add_argument("out", type=Path), q.add_argument("case", nargs="*")
    q.add_argument("--times", type=int, default=200)
    q.add_argument("--warmup", type=int, default=5)
    q.add_argument("--server", help="address of npu_serve or stand_in.py, 127.0.0.1:8861 if not given")
    q.add_argument("--json", type=Path), q.add_argument("--board", default="MaixStation")
    q.set_defaults(go=run)
    q = sub.add_parser("time")
    q.add_argument("model", type=Path)
    q.add_argument("--runs", type=int, default=50)
    q.add_argument("--warmup", type=int, default=5)
    q.add_argument("--server", help="address of npu_serve or stand_in.py, 127.0.0.1:8861 if not given")
    q.set_defaults(go=time)
    args = p.parse_args(argv)
    if min(getattr(args, "times", 1), getattr(args, "runs", 1)) < 1 or getattr(args, "warmup", 0) < 0:
        p.error("--times and --runs at least 1, --warmup at least 0")
    return args.go(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except OSError as e:
        sys.exit(f"FAIL {e}")
