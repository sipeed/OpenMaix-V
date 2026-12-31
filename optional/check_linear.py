"""Verify the small example only. No external model is ever loaded."""
from pathlib import Path
import argparse
import sys
import hashlib
import struct
import json

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from guide import ROOT,load,verify,check


def validate(directory):
    source=load(ROOT/"examples/linear.json")
    target=verify(source)["output"]
    manifest=load(directory/"manifest.json")
    check(manifest["origin"]=="onnx_reference_cpu" and manifest["output"]==target,"unexpected manifest")
    check(manifest["input_shape"]==[2,3] and manifest["output_shape"]==[2,2],"shape")
    for name,values in [("X.f32le",source["x"]),("Y.f32le",target),("linear.onnx",None)]:
        with (directory/name).open("rb") as f:
            raw=f.read(65537)
        check(0<len(raw)<=65536,"size")
        if values is not None:
            check(raw==b"".join(struct.pack("<f",v) for row in values for v in row),"tensor mismatch")
        check(hashlib.sha256(raw).hexdigest()==manifest["sha256"][name],"digest mismatch")
    return {"cpu_fixture":"match","digests":3,"board_tested":False}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    try:
        print(json.dumps(validate(p.parse_args().directory)))
    except (OSError,TypeError,KeyError,ValueError,OverflowError,RecursionError):
        print('{"error":"invalid demo"}',file=sys.stderr)
        sys.exit(2)
