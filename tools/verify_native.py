"""Compare a trusted, locally built wordbatch against the Python field reader."""
import argparse
from pathlib import Path
import random
import statistics
import struct
import subprocess
import time
from .control import unpack,pack
from .flowasm import NAMES


def verify(executable):
    rng=random.Random(607)
    tags=sorted(NAMES)
    words=[(high<<8)|tag for tag in tags for high in
           [0,(1<<56)-1,*[1<<k for k in range(56)],*[rng.getrandbits(56) for _ in range(128)]]]
    buf=b"".join(struct.pack("<Q",w) for w in words)
    lines=subprocess.run([executable,"--fields"],input=buf,capture_output=True,
                         timeout=15,check=True).stdout.splitlines()
    if len(lines)!=len(words):
        raise ValueError("wrong record count")
    for word,line in zip(words,lines,strict=True):
        r=unpack(word)
        expected=[word&255,*r["values"].values(),r["other"]]
        if list(map(int,line.split()))!=expected or pack(**r)!=word:
            raise ValueError(f"field mismatch for {word:016x}")
    for data in (b"",buf[:-1],b"\xff"*8):
        if subprocess.run([executable],input=data,capture_output=True,timeout=15).returncode!=2:
            raise ValueError("expected invalid input")
    return len(words)


def summarize(data):
    counts=[0]*16
    sums=[0]*16
    extras=0
    for word, in struct.iter_unpack("<Q",data):
        entry=unpack(word)
        if pack(**entry)!=word:
            raise ValueError("not reversible")
        index=(word&255)-160 if word&255 else 0
        extras+=bool(entry["other"])
        counts[index]+=1
        sums[index]+=sum(i*v for i,v in enumerate(entry["values"].values(),1))
    return [len(data)//8,extras]+[n for pair in zip(counts,sums) for n in pair]


def compare(exe,n):
    d=struct.pack("<6Q",0x12345678000a03a1,0x1a2,0xa3,0x1a7,0x20a8,0xab)*n
    ptime=[]
    ctime=[]
    for _ in range(3):
        t=time.perf_counter()
        expected=summarize(d)
        ptime.append(time.perf_counter()-t)
        t=time.perf_counter()
        actual=subprocess.run([exe],input=d,timeout=30,check=True,capture_output=True)
        observed=list(map(int,actual.stdout.split()))
        ctime.append(time.perf_counter()-t)
        if expected!=observed:
            raise ValueError("aggregate mismatch")
    print("synthetic words",6*n,"Python seconds",ptime,"C++ seconds including process and pipe",ctime)
    print("medians",statistics.median(ptime),statistics.median(ctime))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("executable",type=Path)
    p.add_argument("--repeats",type=int,default=0)
    a=p.parse_args()
    exe=a.executable.resolve(strict=True)
    if not 0<=a.repeats<=100000:
        p.error("use 0 to 100000 batches")
    print("matched fields for",verify(exe),"words, three invalid cases rejected")
    if a.repeats:
        compare(exe,a.repeats)
