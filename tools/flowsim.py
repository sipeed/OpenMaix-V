"""Deterministic MVF1 interpreter. Costs are illustrative, not chip cycles."""
import argparse
import json
from pathlib import Path
from .flowasm import decode, encode, link, OPS


class Stopped(ValueError):
    def __init__(self,reason,snapshot):
        super().__init__(reason)
        self.snapshot=snapshot


def run(programs, limit=4096, memory=None, costs=None):
    """One program per core. An issue round reads committed state only."""
    if not 1<=len(programs)<=4 or type(limit) is not int or not 1<=limit<=100000:
        raise ValueError("expected 1..4 programs and 1..100000 cycles")
    for program in programs:
        encode(program)
    latency=dict.fromkeys(OPS,1)
    latency.update(LDM=3,STM=3)
    for op,v in (costs or {}).items():
        if op not in latency or op=="SLEEP" or type(v) is not int or not 1<=v<=1000000:
            raise ValueError("invalid cost")
        latency[op]=v
    mem=dict(memory or {})
    for key,x in mem.items():
        if type(key) is not int or type(x) is not int or not 0<=key<65536 or not 0<=x<2**32:
            raise ValueError("word address or initial value out of range")
    cores=range(len(programs))
    regs=[[0]*16 for c in cores]
    pc=[0 for c in cores]
    exited=set()
    signals,permits,auth={},{},set()
    events=[]
    due={}
    blocked={}
    now=0

    def snapshot(status):
        return dict(origin="sim",model="MVF1",time_unit="model_cycle",cycles=now,status=status,
                    registers=regs,memory=mem,pc=pc,events=events,signals=signals,
                    permits=permits,interrupts=sorted(auth),costs=latency)

    def stop(why):
        raise Stopped(why,snapshot(why))

    def log(c,op,start,end,slot,unit="control"):
        events.append(dict(name=op,core=c,ts=start,dur=end-start,unit=unit,
                           pc=pc[c],slot=(f"word{programs[c][pc[c]][1][1]}" if unit=="memory" else slot),rw={"LDM":"read","STM":"write"}.get(op),cname="thread_state_running" if unit!="stall" else "bad"))

    def retire(c,op,a,value):
        r=regs[c]
        dest=pc[c]+1
        if op in ("MV","LDI","ADD","LDM"):
            r[a[0]]=value & 0xffffffff
        elif op=="STM":
            mem[a[1]]=value
        elif op=="JUMP":
            dest=a[0]
        elif op=="BRANCH_Z" and r[a[0]]==0:
            dest=a[1]
        elif op=="SYNC":
            signals[a[0]]=a[1]
        elif op=="INTERRUPT":
            auth.add(a[0])
        elif op=="SEMAPHORE" and a[1]==1:
            permits[a[0]]=permits.get(a[0],0)+1
        elif op=="EXIT":
            exited.add(c)
        pc[c]=dest

    while True:
        changing=set()
        for c in cores:
            if c not in due or due[c][0]!=now:
                continue
            end,op,a,value=due.pop(c)
            if op in ("STM","SYNC"):
                key=(op,a[-1] if op=="STM" else a[0])
                if key in changing:
                    stop(f"concurrent writes at {key}")
                changing.add(key)
            retire(c,op,a,value)
        if len(exited)==len(cores):
            return snapshot("ok")
        if now>=limit:
            stop("cycle limit")
        ready={}
        for c in cores:
            if c in exited or c in due:
                continue
            if pc[c]>=len(programs[c]):
                stop(f"core {c} fell off the end")
            ready[c]=programs[c][pc[c]]
        for c,(op,a) in ready.items():
            slot=a[0] if op in ("SYNC","WAIT","INTERRUPT","WAIT_AUTH","BARRIER","SEMAPHORE") else -1
            waiting=(op=="WAIT" and signals.get(slot)!=a[1] or
                     op=="WAIT_AUTH" and slot not in auth or
                     op=="BARRIER" and any(ready.get(k)!=(op,a) for k in cores) or
                     op=="SEMAPHORE" and a[1]<0 and permits.get(slot,0)==0)
            if waiting:
                blocked.setdefault(c,now)
                continue
            if c in blocked:
                log(c,op+"_stall",blocked.pop(c),now,slot,"stall")
            if op=="SEMAPHORE" and a[1]<0:
                permits[slot]-=1
            r=regs[c]
            value=None
            if op=="LDM":
                if a[1] not in mem:
                    stop(f"uninitialized load at word {a[1]}")
                value=mem[a[1]]
            elif op=="STM":
                value=r[a[0]]
            elif op=="LDI":
                value=a[1]
            elif op=="MV":
                value=r[a[1]]
            elif op=="ADD":
                value=r[a[1]]+a[2]
            duration=a[0] if op=="SLEEP" else latency[op]
            end=now+duration
            if end>limit:
                stop("cycle limit")
            unit="memory" if op in ("LDM","STM") else "control"
            log(c,op,now,end,slot,unit)
            due[c]=(end,op,a,value)
        if not due:
            stop("deadlock at "+str(pc))
        now=min(row[0] for row in due.values())


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("program",nargs="+",type=Path)
    cli.add_argument("--limit",type=int,default=4096)
    a=cli.parse_args()
    try:
        sources=[decode(p.read_bytes()) if p.suffix==".mvf" else link(p.read_text(encoding="utf8"))
                 for p in a.program]
        print(json.dumps(run(sources,a.limit),indent=2))
    except Stopped as exc:
        print(json.dumps(exc.snapshot,indent=2))
        cli.exit(2,str(exc)+"\n")
    except (ValueError,OSError) as exc:
        cli.error(str(exc))
