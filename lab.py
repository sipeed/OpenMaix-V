"""CPU-only teaching quantizer and offline timing summaries."""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from guide import check, load, matrix


def quantize(d):
    rows = matrix(d["weights"])
    bits = d["bits"]
    check(type(bits) is int and bits in (4,8), "choose 4 or 8 bits")
    limit = (1 << (bits-1)) - 1
    out = []
    for row in rows:
        peak = max(map(abs,row))
        scale = peak/limit if peak else 1.0
        check(scale > 0, "scale underflow")
        codes = [min(limit,max(-limit,round(x/scale))) for x in row]
        recovered = [x*scale for x in codes]
        errors = [abs(a-b) for a,b in zip(row,recovered)]
        out.append(dict(scale=scale,codes=codes,recovered=recovered,
                        max_abs_error=max(errors),mae=statistics.mean(errors)))
    return dict(kind="cpu_symmetric_integer",bits=bits,rows=out)


def timing(d):
    check(d["origin"] in ("synthetic","board"),"origin")
    if d["origin"]=="board":
        for key in ("board","sdk","runtime","model_digest","mode","shape","dtype","correctness","source"):
            check(type(d.get(key)) is str and d[key].strip(), "missing "+key)
    check(d["region"] in ("sync_call","end_to_end"),"timing boundary")
    times = d["samples_ms"]
    check(type(times) is list and times,"no attempts")
    warmup = d["warmup"]
    check(type(warmup) is int and 0<=warmup<len(times),"warmup count")
    check(all(t is None or (type(t) in (int,float) and 0<t<1e9) for t in times),"invalid milliseconds")
    values = sorted(t for t in times[warmup:] if t is not None)
    n = len(values)
    return dict(origin=d["origin"], region=d["region"],warmup=warmup,
                warmup_errors=times[:warmup].count(None), attempts=len(times)-warmup,
                success=n,errors=times[warmup:].count(None),
                median_ms=statistics.median(values) if n else None,
                p95_ms=values[math.ceil(0.95*n)-1] if n else None,
                small_sample=n<20)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("quantize","timing"))
    p.add_argument("input",type=Path)
    a=p.parse_args()
    try:
        result={"quantize":quantize,"timing":timing}[a.mode](load(a.input))
        print(json.dumps(result,indent=2,allow_nan=False))
    except (OSError,KeyError,ValueError,TypeError,RecursionError,OverflowError) as e:
        print(json.dumps(dict(error=str(e))),file=sys.stderr)
        sys.exit(2)
