"""Audit normalized captures of an eight-step stories260K decode run."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import struct
import sys

TARGET = (403,407,261,378,432,383,286,261)
KV = tuple(f"{kind}{layer}" for layer in range(5) for kind in ("key","value"))
STATIC = {"X":64, "cos":8, "sin":8, "mask":8}
OUTPUT = {"logits":512, **{name:32 for name in KV}}


def read(folder,stem,n,hashes=None):
    name = stem + ".f32le"
    p = folder/name
    if not p.is_file() or p.is_symlink():
        raise ValueError("missing regular file: "+name)
    with p.open("rb") as f:
        raw = f.read(4*n+1)
    if len(raw)!=4*n:
        raise ValueError("unexpected length: "+name)
    if hashes is not None and hashlib.sha256(raw).hexdigest()!=hashes.get(name):
        raise ValueError("reference digest mismatch: "+name)
    values = struct.unpack(f"<{n}f",raw)
    if not all(math.isfinite(x) for x in values):
        raise ValueError("nonfinite: "+name)
    return raw,values


def audit(reference,actual,atol=None):
    if atol is not None and (not math.isfinite(atol) or atol<0):
        raise ValueError("invalid tolerance")
    with (reference/"manifest.json").open("rb") as f:
        meta = json.loads(f.read(65537))
    hashes = meta.get("sha256")
    if meta.get("origin")!="onnx_cpu_decode" or not isinstance(hashes,dict):
        raise ValueError("reference manifest")
    history = {k:bytearray(7*32*4) for k in KV}
    steps = []
    for i,wanted in enumerate(TARGET):
        for name,n in STATIC.items():
            stem = f"{i}_in_{name}"
            x,_ = read(actual,stem,n)
            y,vals = read(reference,stem,n,hashes)
            if x!=y:
                raise ValueError("different fixed input: "+stem)
            if name=="mask" and any(v!=(0 if j<i or j==7 else -10000)
                                    for j,v in enumerate(vals)):
                raise ValueError("reference mask")
        for name in KV:
            stem = f"{i}_in_past_{name}"
            raw,_ = read(actual,stem,224)
            if raw!=history[name]:
                row = next(j//128 for j,(a,b) in enumerate(zip(raw,history[name])) if a!=b)
                raise ValueError(f"cache mismatch: {stem} row {row}")
        errors = {}
        for name,n in OUTPUT.items():
            stem = f"{i}_out_{name}"
            raw,scores = read(actual,stem,n)
            _,ref = read(reference,stem,n,hashes)
            errors[name] = max(abs(a-b) for a,b in zip(scores,ref,strict=True))
            if name=="logits":
                pred = max(range(n),key=scores.__getitem__)
                if max(range(n),key=ref.__getitem__)!=wanted:
                    raise ValueError("reference token")
            elif i<7:
                history[name][128*i:128*(i+1)] = raw
        steps.append(dict(step=i,expected=wanted,observed=pred,errors=errors))
        if pred!=wanted or (atol is not None and max(errors.values())>atol):
            return dict(ok=False,steps=steps)
    return dict(ok=True,steps=steps)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("reference",type=Path)
    parser.add_argument("actual",type=Path)
    parser.add_argument("--atol",type=float)
    args=parser.parse_args()
    try:
        result=audit(args.reference,args.actual,args.atol)
        print(json.dumps(result,indent=2,allow_nan=False))
        sys.exit(0 if result["ok"] else 1)
    except (ValueError,OSError,TypeError,AttributeError,RecursionError,OverflowError) as exc:
        print(json.dumps(dict(error=str(exc))),file=sys.stderr)
        sys.exit(2)
