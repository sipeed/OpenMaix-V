"""Offline experiments with named dispatcher fields. No device I/O."""
import argparse
import json
import struct
from pathlib import Path
from .control import fields,pack,unpack,eu_name
from .flowasm import LABEL, LIMIT


def assemble(*sources):
    rows=[]
    labels={}
    for module,text in enumerate(sources):
        for line_no,line in enumerate(text.splitlines(),1):
            line=line.split("#",1)[0].strip()
            if not line:
                continue
            if ":" in line:
                label,line=map(str.strip,line.split(":",1))
                if not LABEL.fullmatch(label) or label in labels:
                    raise ValueError("invalid or duplicate label "+label)
                labels[label]=len(rows)
            if line:
                rows.append((module,line_no,line.replace(","," ").split()))
    if not 1<=len(rows)<=LIMIT:
        raise ValueError("invalid instruction count")
    encoded=[]
    for pc,(module,line_no,tokens) in enumerate(rows):
        try:
            op=tokens[0].upper()
            values={key:0 for key,_,_ in fields(op)}
            seen=set()
            for item in tokens[1:]:
                key,expr=item.split("=",1)
                if key in seen or key not in values:
                    raise ValueError("duplicate or unknown field "+key)
                seen.add(key)
                if key=="offset" and expr.startswith("@"):
                    dest=labels.get(expr[1:])
                    if dest is None or dest==len(rows):
                        raise ValueError("target must be an instruction label")
                    if dest<pc and op=="BRANCH_Z":
                        raise ValueError("negative BRANCH_Z offset")
                    if op=="JUMP":
                        if "forward" in seen:
                            raise ValueError("symbolic jump determines direction")
                        seen.add("forward")
                        values["forward"]=int(dest>=pc)
                    values[key]=abs(dest-pc)
                else:
                    values[key]=int(expr,0)
            encoded.append(pack(op,values))
        except ValueError as exc:
            raise ValueError(f"module {module}, line {line_no}: {exc}") from exc
    return tuple(encoded)


def disassemble(words):
    for word in words:
        record=unpack(word)
        if record["other"]:
            raise ValueError("unassigned bits present, use tools.control unpack to inspect")
        yield " ".join([record["op"]]+[f"{k}={v}" for k,v in record["values"].items()])


def little_endian(words):
    if not 1<=len(words)<=LIMIT:
        raise ValueError("invalid instruction count")
    return b"".join(struct.pack("<Q",word) for word in words)


def simulate(words,limit=4096,initial=None):
    """Single local dispatcher. Reject operations outside the documented subset."""
    if type(limit) is not int or not 1<=limit<=100000 or not 1<=len(words)<=LIMIT:
        raise ValueError("invalid simulation bounds")
    registers=[None]*64
    memory=dict(initial or {})
    for address,value in memory.items():
        if type(address) is not int or address%4 or not 0<=address<65536 or type(value) is not int or not 0<=value<2**32:
            raise ValueError("expected aligned byte addresses and unsigned words")
    targets={}
    signals={}
    trace=[]
    count={}
    pc=clock=0

    def read(index):
        if not 0<=index<64 or registers[index] is None:
            raise ValueError(f"uninitialized register {index} at pc {pc}")
        return registers[index]

    def require(condition,reason):
        if not condition:
            raise ValueError(f"pc {pc}: {reason}")

    while True:
        require(0<=pc<len(words),"outside program")
        rec=unpack(words[pc])
        require(not rec["other"],"unassigned bits")
        op=rec["op"]
        f=rec["values"]
        nxt=pc+1
        dur=1
        unit="dispatcher"
        extra={}
        if op=="ADD":
            mode=f["mode"]
            dest=f["target"]
            require(mode<=2,"ADD mode 3 has no agreed semantics in this profile")
            val=f["immediate"]
            if mode:
                val+=read(dest if mode==1 else f["source"])
            registers[dest]=val&0xffffffff
        elif op in ("LDM","STM"):
            require(not f.get("start") and not f.get("selector"),"only plain word transfers")
            base=read(f["base"])+4*f["offset_words"]
            size=1+f["count_minus_one"]
            first=f["reg"]
            require(base%4==0 and base+4*size<=65536 and first+size<=64,"unaligned or out of bounds")
            for i in range(size):
                addr=base+4*i
                if op=="LDM":
                    require(addr in memory,"uninitialized load")
                    registers[first+i]=memory[addr]
                else:
                    memory[addr]=read(first+i)
            extra=dict(slot=f"ocm:{base}",rw="read" if op=="LDM" else "write",bytes=4*size)
            unit="OCM"
            dur=2+size
        elif op in ("LDI","MV"):
            unit=eu_name(f["eu"])
            size=1+f.get("count_minus_one",0)
            require(f["address"]+size<=256,"descriptor overflow")
            if op=="MV":
                require(f["mask"]==0xffffffff and f["reg"]+size<=32,"MV only supports full masks and low 32 registers")
            for i in range(size):
                targets.setdefault(unit,{})[f["address"]+i]=f["value"] if op=="LDI" else read(f["reg"]+i)
            dur=size
        elif op=="SYNC":
            require(not any(f[k] for k in ("base","shared","indirect","upper","source")),"local direct sync only")
            idx=f["index"]
            if f["wait"]:
                require(signals.get(idx,-1)>=f["value"],"blocked on local sync")
            else:
                signals[idx]=f["value"]
        elif op=="WAIT":
            require(f["disable"]==0,"unsupported wait mask")
            # All descriptor writes in this serial profile retire before the next issue.
        elif op=="BRANCH_Z":
            if read(f["reg"])==0:
                nxt=pc+f["offset"]
        elif op=="JUMP":
            require(not f["mode"] and read(f["reg"])==0,"only zero-base relative jump")
            nxt=pc+(1 if f["forward"] else -1)*f["offset"]
        elif op in ("EXIT","NOP"):
            pass
        else:
            raise ValueError(f"pc {pc}: {op} field decoding only in the dispatcher profile")
        require(clock+dur<=limit,"cycle limit")
        trace.append(dict(name=op,core=0,pc=pc,unit=unit,ts=clock,dur=dur,cname="control",**extra))
        count[op]=count.get(op,0)+1
        clock+=dur
        if op=="EXIT":
            break
        pc=nxt
    return dict(origin="sim",model="dispatcher_subset",time_unit="model_cycle",events=trace,
                counts=count,cycles=clock,registers=registers,memory=memory,descriptors=targets,signals=signals)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=["assemble","listing","simulate"])
    cli.add_argument("source",nargs="+",type=Path)
    cli.add_argument("--limit",type=int,default=4096)
    opt=cli.parse_args()
    try:
        words=assemble(*(p.read_text(encoding="utf8") for p in opt.source))
        if opt.action=="assemble":
            print(little_endian(words).hex(" ",8))
        elif opt.action=="listing":
            print(*disassemble(words),sep="\n")
        else:
            print(json.dumps(simulate(words,opt.limit),indent=2))
    except (OSError,ValueError) as error:
        cli.error(str(error))
