"""Small CPU decoder for the pinned stories260K FP32 data and vocabulary."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

MODEL = "b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696"
VOCAB = "037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312"


def read(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError("unexpected file or length: " + path.name)
    with path.open("rb") as stream:
        raw = stream.read(size + 1)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("unexpected SHA-256: " + path.name)
    return raw


def weights(raw):
    if struct.unpack_from("<7i", raw) != (64,172,5,8,4,512,512):
        raise ValueError("wrong architecture")
    pos = 28

    def matrix(rows, cols):
        nonlocal pos
        data = [struct.unpack_from(f"<{cols}f", raw, pos + i*cols*4) for i in range(rows)]
        pos += 4*rows*cols
        return data

    embedding = matrix(512,64)
    blocks = [{} for _ in range(5)]
    for name, rows, cols in [
        ("a",1,64), ("q",64,64), ("k",32,64), ("v",32,64), ("o",64,64),
        ("f",1,64), ("gate",172,64), ("down",64,172), ("up",172,64)
    ]:
        for block in blocks:
            block[name] = matrix(rows,cols)
    final = matrix(1,64)[0]
    if pos != 28 + 260032*4 or pos + 512*8*4 != len(raw):
        raise ValueError("weight count")
    return embedding, blocks, final


def vocabulary(raw):
    pos, tokens = 4, []
    for _ in range(512):
        length = struct.unpack_from("<i",raw,pos+4)[0]
        pos += 8
        piece = raw[pos:pos+length]
        if len(piece) == 6 and piece.startswith(b"<0x") and piece.endswith(b">"):
            piece = bytes([int(piece[3:5],16)])
        tokens.append(piece)
        pos += length
    if pos != len(raw):
        raise ValueError("vocabulary length")
    return tokens


def dot(a,b):
    return math.fsum(x*y for x,y in zip(a,b,strict=True))


def mv(w,x):
    return [dot(row,x) for row in w]


def norm(x,scale):
    rms = math.sqrt(dot(x,x)/len(x) + 1e-5)
    return [a*s/rms for a,s in zip(x,scale,strict=True)]


def rotate(x,pos):
    out = []
    for i in range(0,len(x),2):
        angle = pos / (10000 ** ((i%8)/8))
        c,s = math.cos(angle), math.sin(angle)
        a,b = x[i:i+2]
        out.extend((a*c-b*s, a*s+b*c))
    return out


def attend(q,history):
    out = []
    for head in range(8):
        left, kv = head*8, (head//2)*8
        logits = [dot(q[left:left+8], k[kv:kv+8])/math.sqrt(8) for k,_ in history]
        peak = max(logits)
        coeff = [math.exp(x-peak) for x in logits]
        total = math.fsum(coeff)
        for j in range(kv,kv+8):
            out.append(dot(coeff,[v[j] for _,v in history])/total)
    return out


def step(model,cache,token,pos,trace=None):
    table, blocks, final = model
    x = table[token]
    for w,history in zip(blocks,cache,strict=True):
        h = norm(x,w["a"][0])
        q = rotate(mv(w["q"],h),pos)
        history.append((rotate(mv(w["k"],h),pos), mv(w["v"],h)))
        projection = mv(w["o"],attend(q,history))
        x = [a+b for a,b in zip(x,projection,strict=True)]
        h = norm(x,w["f"][0])
        gate, up = mv(w["gate"],h), mv(w["up"],h)
        hidden = [g*u/(1+math.exp(-g)) for g,u in zip(gate,up,strict=True)]
        x = [a+b for a,b in zip(x,mv(w["down"],hidden),strict=True)]
        if trace is not None:
            idx = len(trace)//3
            trace[f"hidden{idx}"] = x
            trace[f"key{idx}"], trace[f"value{idx}"] = history[-1]
    logits = mv(table,norm(x,final))
    if trace is not None:
        trace["logits"] = logits
    return max(range(len(logits)), key=logits.__getitem__)


def generate(folder,steps):
    model = weights(read(folder/"stories260K.bin",1056540,MODEL))
    vocab = vocabulary(read(folder/"tok512.bin",6227,VOCAB))
    cache = [[] for _ in range(5)]
    token, ids = 1, []
    for pos in range(steps):
        token = step(model,cache,token,pos)
        if token in (1,2):
            break
        ids.append(token)
    raw = b"".join(vocab[t] for t in ids).removeprefix(b" ")
    return dict(origin="host_cpu_greedy",parameters=260032,ids=ids,
                text=raw.decode("utf8",errors="replace"),kv_rows=len(cache[0]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--steps",type=int,choices=range(1,65),metavar="1..64",default=8)
    args=parser.parse_args()
    try:
        print(json.dumps(generate(args.folder,args.steps),indent=2))
    except (OSError,ValueError,struct.error) as exc:
        print(json.dumps(dict(error=str(exc))),file=sys.stderr)
        sys.exit(2)
