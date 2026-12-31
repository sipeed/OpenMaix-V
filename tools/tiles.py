"""A small tiled projection compiler and model. Descriptors are local JSON, never device packets."""
import argparse
import json
import math
import re
import struct
from pathlib import Path


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def parse(source):
    parts=source.split()
    check(len(parts)>1 and parts[0]=="projection","expected projection")
    config={}
    for part in parts[1:]:
        key,val=part.split("=",1)
        check(key not in config,"duplicate "+key)
        check(key in ("cores","rows","channels","slots","weights","ocm"),"unknown "+key)
        if key=="weights":
            check(val in ("bf16","s4"),"choose bf16 or s4")
            config[key]=val
        else:
            check(re.fullmatch(r"[1-9][0-9]{0,7}",val),"expected a positive integer")
            config[key]=int(val)
    check(set(config)=={"cores","rows","channels","slots","weights","ocm"},"missing parameter")
    check(config["cores"] in (1,2,4) and config["slots"] in (1,2),"invalid cores or slots")
    return config


def matrix(a):
    check(type(a) is list and a and type(a[0]) is list and a[0],"expected nonempty matrix")
    for row in a:
        check(type(row) is list and len(row)==len(a[0]),"ragged rows")
        check(all(type(x) in (float,int) and -1e10<=x<=1e10 for x in row),"bad value")
    return len(a),len(a[0])


def bf16(x):
    bits,=struct.unpack("<I",struct.pack("<f",x))
    rounded=(bits+32767+((bits>>16)&1))&0xffff0000
    return struct.unpack("<f",struct.pack("<I",rounded))[0]


def pack4(row):
    check(all(type(x) is int and -8<=x<=7 for x in row),"signed 4-bit overflow")
    out=bytearray((len(row)+1)//2)
    for i,v in enumerate(row):
        out[i//2]|=(v&15)<<(4*(i%2))
    return bytes(out)


def unpack4(buf,n):
    check(len(buf)==(n+1)//2 and (not n%2 or not buf[-1]&240),"bad packed row")
    return [(((buf[i//2]>>(4*(i%2)))&15)^8)-8 for i in range(n)]


def compile_tiles(source,inputs):
    cfg=parse(source)
    m,k=matrix(inputs["x"])
    n,kw=matrix(inputs["weight"])
    check(kw==k and matrix([inputs["bias"]])==(1,n),"shape mismatch")
    check(m*n*k<=2000000,"CPU teaching limit exceeded")
    tile_r=cfg["rows"]
    tile_c=cfg["channels"]
    check(math.ceil(m/tile_r)*math.ceil(n/tile_c)<=4096,"too many tiles")
    descriptors=[]
    # Weight rows are independently byte aligned. Outputs accumulate in float32.
    stride=2*k if cfg["weights"]=="bf16" else (k+1)//2
    for col in range(0,n,tile_c):
        for row in range(0,m,tile_r):
            t=len(descriptors)
            core=t%cfg["cores"]
            slot=(t//cfg["cores"])%cfg["slots"]
            height=min(tile_r,m-row)
            width=min(tile_c,n-col)
            read=height*k*2+width*(stride+2)
            write=height*width*4
            descriptors.append(dict(core=core,slot=slot,row=row,col=col,rows=height,
                                    channels=width,load_bytes=read,store_bytes=write))
    pitch=max(d["load_bytes"]+d["store_bytes"] for d in descriptors)
    check(pitch*cfg["slots"]<=cfg["ocm"],"per-core OCM budget exceeded")
    return dict(config=cfg,shape=[m,n,k],bytes_per_slot=pitch,descriptors=descriptors)


def simulate(source,inputs):
    plan=compile_tiles(source,inputs)
    cfg=plan["config"]
    m,n,k=plan["shape"]
    y=[[None]*n for _ in range(m)]
    events=[]
    busy={}
    free={}
    for d in plan["descriptors"]:
        core=d["core"]
        slot=(core,d["slot"])
        first=d["row"]
        left=d["col"]
        h=d["rows"]
        w=d["channels"]
        def issue(unit,name,after,cost,rw):
            start=max(busy.get((core,unit),0),after)
            busy[core,unit]=start+cost
            events.append(dict(name=name,unit=unit,core=core,slot=f"{core}/{slot[1]}",
                               ts=start,dur=cost,rw=rw,cname=name,row=first,col=left))
            return start+cost
        loaded=issue("SDMA0","ld:input",free.get(slot,0),1+math.ceil(d["load_bytes"]/32),"write")
        mac=issue("CONV0","projection",loaded,1+math.ceil(h*w*k/32),"read")
        biased=issue("TENG0","bias",mac,1+math.ceil(h*w/8),"write")
        free[slot]=issue("SDMA1","st:output",biased,1+math.ceil(d["store_bytes"]/32),"read")
        # The numerical path follows the same tile slices as the cost model.
        x=[[bf16(v) for v in row] for row in inputs["x"][first:first+h]]
        for col in range(left,left+w):
            wr=inputs["weight"][col]
            weight=[bf16(v) for v in wr] if cfg["weights"]=="bf16" else unpack4(pack4(wr),k)
            bias=bf16(inputs["bias"][col])
            for i,values in enumerate(x,first):
                check(y[i][col] is None,"duplicate output")
                total=0.0
                for a,b in zip(values,weight,strict=True):
                    total=struct.unpack("<f",struct.pack("<f",total+a*b))[0]
                y[i][col]=struct.unpack("<f",struct.pack("<f",total+bias))[0]
    check(all(v is not None for row in y for v in row),"unwritten output")
    return dict(origin="sim",model="tile_projection",time_unit="model_cycle",output=y,
                cycles=max(busy.values()),events=sorted(events,key=lambda e:e['ts']),**plan)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("inputs",type=Path)
    cli.add_argument("--plan",action="store_true")
    a=cli.parse_args()
    try:
        inputs=json.loads(a.inputs.read_text(encoding="utf8"))
        fn=compile_tiles if a.plan else simulate
        print(json.dumps(fn(a.source.read_text(encoding="utf8"),inputs),allow_nan=False,indent=2))
    except (OSError,ValueError,TypeError,KeyError) as exc:
        cli.error(str(exc))
