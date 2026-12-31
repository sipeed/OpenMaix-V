"""Time validated host reference calls on deterministic small tensors."""
import argparse
import json
import math
import platform
import statistics
import sys
import time
from guide import check, reference


def cases(t, width=32):
    x = [[float(i + j + 1) for j in range(width)] for i in range(t)]
    w = [[float(i + j == width - 1) for j in range(width)] for i in range(width)]
    yield dict(op="linear", x=x, weight=w, bias=[1.] * width), [
        [v + 1 for v in reversed(row)] for row in x]
    eps = 1e-5
    signs = [[1. if (i+j)%2 else -1. for j in range(width)] for i in range(t)]
    yield dict(op="rmsnorm", x=signs, scale=[2.] * width, epsilon=eps), [
        [v * 2 / math.sqrt(1 + eps) for v in row] for row in signs]
    zeros = [[0.] * width for _ in range(t)]
    yield dict(op="causal_attention", q=zeros, k=zeros, v=x), [
        [j + 1 + i / 2 for j in range(width)] for i in range(t)]


def error(y, expected):
    errors = [abs(a-b) for row, ref in zip(y,expected,strict=True)
              for a,b in zip(row,ref,strict=True)]
    check(all(math.isfinite(v) for v in errors), "nonfinite")
    return max(errors)


def measure(d, expected, warmup, runs, call=reference, clock=time.perf_counter_ns):
    check(0 <= warmup <= 50 and 1 <= runs <= 500, "invalid repeat count")
    samples, failures = [], []
    maximum = 0.
    for i in range(warmup + runs):
        try:
            start = clock()
            y = call(d)
            ns = clock() - start
            check(ns > 0, "timer")
            diff = error(y, expected)
            maximum = max(diff, maximum)
            check(diff <= 1e-6, "output mismatch")
            samples.append(ns)
        except (ArithmeticError, KeyError, TypeError, ValueError) as exc:
            samples.append(None)
            failures.append(dict(index=i, reason=str(exc)))
    valid = sorted(x for x in samples[warmup:] if x is not None)
    n = len(valid)
    return dict(op=d["op"], warmup=warmup, warmup_errors=samples[:warmup].count(None),
                attempts=runs, success=n, errors=runs-n, samples_ns=samples,
                failures=failures, max_finite_error=maximum if len(failures)<len(samples) or maximum else None,
                median_ns=statistics.median(valid) if n else None,
                p95_ns=valid[math.ceil(.95*n)-1] if n else None, small_sample=n<20)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=30)
    a = parser.parse_args()
    try:
        results = [dict(rows=t, width=32, **measure(d, target, a.warmup, a.runs))
                   for t in (1,16,32) for d,target in cases(t)]
        print(json.dumps(dict(origin="host_cpu_reference", region="guide.reference",
                              python=platform.python_version(), machine=platform.machine(),
                              clock="perf_counter_ns", results=results),allow_nan=False,indent=2))
        return 2 if any(r["failures"] for r in results) else 0
    except ValueError as exc:
        print(json.dumps(dict(error=str(exc))),file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
