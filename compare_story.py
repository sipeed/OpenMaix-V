"""Compare two decoded, row-major [8,512] logits tensors without dependencies."""
import argparse
import json
import math
from pathlib import Path
import struct
import sys

TARGET = [403,407,261,378,432,383,286,261]


def matrix(path,dtype):
    size = struct.calcsize("<4096"+dtype)
    with path.open("rb") as stream:
        data = stream.read(size+1)
    if len(data)!=size:
        raise ValueError("expected exactly %d bytes"%size)
    values = struct.unpack("<4096"+dtype,data)
    if not all(math.isfinite(x) for x in values):
        raise ValueError("nonfinite score")
    return [values[i:i+512] for i in range(0,len(values),512)]


def compare(reference,actual):
    rows = []
    for i,(a,b) in enumerate(zip(reference,actual,strict=True)):
        first, second = sorted(range(512),key=a.__getitem__,reverse=True)[:2]
        if first!=TARGET[i]:
            raise ValueError("unexpected reference at row %d"%i)
        pred = max(range(512),key=b.__getitem__)
        diff = [x-y for x,y in zip(a,b,strict=True)]
        peak = max(map(abs,diff))
        gap = a[first]-a[second]
        rows.append(dict(row=i, expected=first, observed=pred,
                         gap=gap,max_abs=peak,mae=math.fsum(map(abs,diff))/512,
                         rmse=math.sqrt(math.fsum(d*d for d in diff)/512),
                         stable_by_bound=2*peak<gap))
    return dict(matches=sum(r["expected"]==r["observed"] for r in rows),
                max_abs=max(r["max_abs"] for r in rows), rows=rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("reference",type=Path)
    p.add_argument("actual",type=Path)
    p.add_argument("--dtype",choices=["f32","f16"],default="f32")
    p.add_argument("--atol",type=float)
    args=p.parse_args()
    try:
        if args.atol is not None and (not math.isfinite(args.atol) or args.atol<0):
            raise ValueError("invalid atol")
        r=compare(matrix(args.reference,"f"),matrix(args.actual,{"f32":"f","f16":"e"}[args.dtype]))
        r.update(dtype=args.dtype,atol=args.atol)
        print(json.dumps(r,indent=2,allow_nan=False))
        return int(r["matches"]!=8 or (args.atol is not None and r["max_abs"]>args.atol))
    except (ValueError,OSError) as exc:
        print(json.dumps(dict(error=str(exc))),file=sys.stderr)
        return 2


if __name__=="__main__":
    sys.exit(main())
