"""Offline dependency model. Durations are abstract units, not device cycles."""
import json
import argparse
import sys
from guide import check, load
from pathlib import Path


def schedule(rows):
    check(type(rows) is list and 0 < len(rows) <= 512, "task count")
    end, order, free, trace = {}, {}, {}, []
    accesses = {}
    hazards = []
    for r in rows:
        check(type(r) is dict, "task must be an object")
        name, lane, duration, after = (r[k] for k in ("id","lane","duration","after"))
        check(all(type(x) is str and x for x in (name,lane)), "task id or lane")
        check(name not in end, "duplicate id")
        check(type(duration) is int and 0 < duration <= 10**6, "duration")
        check(type(after) is list and all(type(k) is str and k in end for k in after), "unknown or forward dependency")
        deps = list(after)
        if lane in free:
            deps.append(free[lane])
        parent = max(deps,key=end.get,default=None)
        start = end.get(parent,0)
        end[name] = start + duration
        order[name] = parent
        free[lane] = name
        for mode in ("reads", "writes"):
            names = r.get(mode, [])
            check(type(names) is list and all(type(x) is str and x for x in names), "buffer names")
            check(len(names) == len(set(names)), "duplicate buffer")
            for buf in names:
                check(buf in accesses or len(accesses)<512, "too many buffers")
                for prev,kind,t0,t1 in accesses.setdefault(buf,[]):
                    a,b = max(start,t0),min(end[name],t1)
                    if a<b and name!=prev and "writes" in (mode,kind):
                        check(len(hazards)<1024, "too many conflicts")
                        hazards.append(dict(buffer=buf,tasks=[prev,name],start=a,end=b))
                accesses[buf].append((name,mode,start,end[name]))
        trace.append(dict(id=name,lane=lane,start=start,end=end[name]))
    node = max(end,key=end.get)
    length = end[node]
    chain = []
    while node is not None:
        chain.append(node)
        node = order[node]
    return dict(kind="teaching_model",serial=sum(r["duration"] for r in rows),
                elapsed=length,hazards=hazards,critical=chain[::-1],trace=trace)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file",type=Path)
    try:
        print(json.dumps(schedule(load(parser.parse_args().file)),indent=2))
    except (OSError,KeyError,TypeError,ValueError,OverflowError,RecursionError) as exc:
        print(json.dumps(dict(error=str(exc))),file=sys.stderr)
        sys.exit(2)
