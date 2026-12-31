"""Offline CPU reference. Python 3.10+. No runtime or device required."""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(path):
    with path.open("rb") as f:
        raw = f.read(262145)
    if len(raw) > 262144:
        raise ValueError("fixture too large")
    return json.loads(raw)


def check(cond, message):
    if not cond:
        raise ValueError(message)


def vector(v, n):
    check(type(v) is list and len(v) == n and 0 < n <= 128, "vector length")
    check(all(type(t) in (float, int) and abs(t) <= 1e6 for t in v), "number outside fixture range")
    return v


def matrix(x):
    check(type(x) is list and 0 < len(x) <= 128 and type(x[0]) is list, "matrix shape")
    for row in x:
        vector(row, len(x[0]))
    return x


def dot(a, b):
    return math.fsum(x*y for x, y in zip(a, b, strict=True))


def reference(d):
    op = d["op"]
    if op == "linear":
        x, w = matrix(d["x"]), matrix(d["weight"])
        check(len(w[0]) == len(x[0]), "weight must be [out,in]")
        bias = vector(d["bias"], len(w))
        return [[dot(row, col) + b for col, b in zip(w, bias)] for row in x]
    if op == "rmsnorm":
        x = matrix(d["x"])
        n = len(x[0])
        scale = vector(d["scale"], n)
        eps = d["epsilon"]
        check(type(eps) in (float, int) and 1e-12 <= eps <= 1, "epsilon")
        out = []
        for row in x:
            denominator = math.sqrt(dot(row, row)/n + eps)
            out.append([t*s/denominator for t,s in zip(row,scale,strict=True)])
        return out
    if op == "causal_attention":
        q, k, v = [matrix(d[key]) for key in ("q", "k", "v")]
        check(len(q) == len(k) == len(v) and len(q[0]) == len(k[0]), "QKV shape")
        out = []
        for i, row in enumerate(q):
            logits = [dot(row, key)/math.sqrt(len(row)) for key in k[:i+1]]
            peak = max(logits)
            weights = [math.exp(t-peak) for t in logits]
            total = sum(weights)
            out.append([dot(weights, col)/total for col in zip(*v[:i+1])])
        return out
    raise ValueError("unknown op")


def verify(d):
    y, target = reference(d), matrix(d["expected"])
    check((len(y),len(y[0])) == (len(target),len(target[0])), "output shape")
    err = max(abs(p-q) for a,b in zip(y,target) for p,q in zip(a,b))
    check(err <= 1e-6, "CPU mismatch")
    return dict(op=d["op"], backend="cpu_reference", max_abs_error=err, output=y)


def lookup(key):
    cards = load(ROOT/"data/cards.json")
    sources = load(ROOT/"data/sources.json")
    snapshot = load(ROOT/"data/snapshot.json")
    hits = []
    for c in cards:
        if key in ("*",c["id"]):
            src = c["source"]
            path = sources[src]
            hits.append(dict(c, url=path, **snapshot[src]))
    check(hits, "unknown card")
    return hits


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["lookup","check","search"])
    parser.add_argument("key")
    args = parser.parse_args()
    try:
        if args.action == "search":
            query = args.key.strip().casefold()
            check(bool(query), "empty query")
            result = [c for c in lookup("*") if any(query in c[k].casefold()
                      for k in ("id","scope","claim","avoid","en"))]
        elif args.action == "lookup":
            result = lookup(args.key)
        else:
            result = verify(load(Path(args.key)))
        print(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2))
    except (OSError,KeyError,TypeError,ValueError,OverflowError,RecursionError) as exc:
        print(json.dumps(dict(error=str(exc))),file=sys.stderr)
        sys.exit(2)
