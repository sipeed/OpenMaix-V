"""Use one- and four-core medians to predict a held-out two-core latency."""
import argparse
import json
import statistics
from pathlib import Path


def fit(t1,t2,t4):
    if not all(type(x) in (int,float) and 0<x<1e9 for x in (t1,t2,t4)):
        raise ValueError("expected three positive finite latencies in milliseconds")
    fixed=(4*t4-t1)/3
    variable=t1-fixed
    prediction=(t1+2*t4)/3
    return dict(medians_ms=[t1,t2,t4],speedup=t1/t4,fixed_ms=fixed,parallel_ms=variable,
                nonnegative_terms=0<=fixed<=t1,predicted_two_ms=prediction,
                residual_pct=100*(t2-prediction)/prediction)


def compare(folder,name):
    conditions=None
    medians=[]
    for count in (1,2,4):
        path=folder/f"{name}_npu{count}.json"
        doc=json.loads(path.read_text(encoding="utf8"))
        if doc["origin"]!="board" or doc["region"]!="sync_call" or doc["mode"].split(",")[0]!=f"NPU{count}":
            raise ValueError(f"incompatible timing scope or mode in {path.name}")
        profile=[doc[k] for k in ("board","sdk","runtime","shape","dtype","warmup")]
        if conditions is not None and profile!=conditions:
            raise ValueError("different measurement conditions")
        conditions=profile
        rows=doc["samples_ms"]
        if doc["warmup"]!=3 or len(rows)!=203 or not all(type(x) in (float,int) and 0<x<1e9 for x in rows):
            raise ValueError("expected three warm-ups and 200 successful calls")
        medians.append(statistics.median(rows[3:]))
    return dict(operator=name,**fit(*medians))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operator",help="workload prefix matching <operator>_npu{1,2,4}.json")
    cli.add_argument("--dir",type=Path,default=Path(__file__).resolve().parents[1]/"data/timing",
                     help="directory holding <operator>_npu{1,2,4}.json files")
    a=cli.parse_args()
    try:
        print(json.dumps(compare(a.dir,a.operator),indent=2,allow_nan=False))
    except (OSError,KeyError,ValueError,TypeError,AttributeError) as e:
        cli.error(str(e))
