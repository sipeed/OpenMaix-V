"""Adapter for the optional local stand-in, using the project's tile simulator."""
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.tiles import compile_tiles,simulate


class Projection:
    def __init__(self,doc):
        self.source=doc["source"]
        self.constants=dict(weight=doc["weight"],bias=doc["bias"])
        m=doc["rows"]
        k=len(doc["weight"][0])
        if type(m) is not int or not 1<=m<=4096 or not 1<=k<=4096 or m*k>65536:
            raise ValueError("invalid input shape")
        plan=compile_tiles(self.source,dict(self.constants,x=[[0]*k]*m))
        self.m,n,self.k=plan["shape"]
        if m*n>65536:
            raise ValueError("output too large")
        self.inputs=[("X",3,[m,k])]
        self.outputs=[("Y",3,[m,n])]

    def run(self,feed):
        row=struct.Struct(f"<{self.k}f")
        if len(feed["X"])!=self.m*row.size:
            raise ValueError("unexpected X length")
        x=[list(t) for t in row.iter_unpack(feed["X"])]
        result=simulate(self.source,dict(self.constants,x=x))
        y=result["output"]
        return {"Y":b"".join(struct.pack(f"<{len(r)}f",*r) for r in y)}


def load(data):
    prefix=b"MV-TILES-V1\n"
    if not data.startswith(prefix):
        return None
    if len(data)>1024*1024:
        raise ValueError("graph too large")
    return Projection(json.loads(data[len(prefix):]))
