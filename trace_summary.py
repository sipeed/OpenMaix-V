"""Summarize an explicit subset of complete events without exposing event names."""
import json
import math
from collections import Counter
from pathlib import Path
import argparse
import sys
from guide import check

KINDS = {"ld:ddr_swap","st:ddr_swap","ld:param","ld:input","st:output"}


def duration(spans):
    if not spans:
        return 0
    total = 0
    last = min(a for a,b in spans)
    for a,b in sorted(spans):
        total += max(0,b-max(a,last))
        last = max(last,b)
    return total


def summary(trace,origin):
    check(origin in ("synthetic","compiler_estimate"),"invalid origin")
    events = trace.get("traceEvents") if type(trace) is dict else trace
    check(type(events) is list and len(events)<=100000, "event list")
    intervals, swap, other = [],[],[]
    counts = Counter()
    skipped = 0
    for row in events:
        check(type(row) is dict,"event type")
        if row.get("ph")!="X":
            skipped += 1
            continue
        args = row.get("args",{})
        check(type(args) is dict,"event arguments")
        key = args.get("cname")
        check(key is None or type(key) is str,"invalid class")
        t,d = row.get("ts"),row.get("dur")
        check(all(type(x) in (int,float) and abs(x)<1e16 for x in (t,d)) and d>0 and t+d>t,
              "invalid time or duration")
        counts[key if key in KINDS else "unclassified"] += 1
        span = (t,t+d)
        intervals.append(span)
        (swap if key in ("ld:ddr_swap","st:ddr_swap") else other).append(span)
    check(intervals,"no complete events")
    observed = max(b for a,b in intervals)-min(a for a,b in intervals)
    active,sw,rest = duration(intervals),duration(swap),duration(other)
    return dict(origin=origin,unit="input_time_unit",complete=len(intervals),ignored=skipped,
                classes=dict(counts),window=observed,task_sum=math.fsum(b-a for a,b in intervals),
                covered=active,uncovered=max(0,observed-active),swap_union=sw,
                swap_overlaps_other=max(0,sw+rest-active),only_swap=max(0,active-rest))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("origin",choices=("synthetic","compiler_estimate"))
    parser.add_argument("file",type=Path)
    options=parser.parse_args()
    try:
        with options.file.open("rb") as f:
            raw=f.read(8388609)
        check(len(raw)<=8388608,"file too large")
        print(json.dumps(summary(json.loads(raw),options.origin),indent=2))
    except (OSError,ValueError,TypeError,RecursionError,OverflowError):
        print('{"error":"unsupported trace"}',file=sys.stderr)
        sys.exit(2)
