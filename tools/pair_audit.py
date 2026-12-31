"""Recompute paired timings after validating every round, order and size."""
import statistics,math,json
from pathlib import Path

def audit(path):
    rows=path.read_text().splitlines()
    if len(rows)!=139 or rows[-1]!='pairs_ok 322':raise ValueError('truncated run')
    lines=iter(rows)
    result={}
    combined=[0.0]*20
    for name,k,size in [('rot2',5,40960),('score4',2,16384),('value2',4,32768)]:
        a,b=[],[]
        for r in range(23):
            for j in (0,1):
                kind=('old','batch')[(r+j)%2]
                prefix=f'pair {name} round {r} slot {j} mode {kind} calls {k if kind=="old" else 1} bytes {size} sync_us '
                line=next(lines)
                if not line.startswith(prefix):raise ValueError(line)
                us=float(line[len(prefix):])
                if not math.isfinite(us) or us<=0:raise ValueError('timing')
                (a if kind=='old' else b).append(us)
        d=[x-y for x,y in zip(a[3:],b[3:])]
        combined=[x+y for x,y in zip(combined,d)]
        result[name]=dict(first_us=[a[0],b[0]],median_us=[statistics.median(x[3:]) for x in (a,b)],
            p95_us=[sorted(x[3:])[18] for x in (a,b)],median_saved_us=statistics.median(d),
            faster=sum(v>0 for v in d))
    result['median_combined_saved_us']=statistics.median(combined)
    return result

if __name__=='__main__':
    print(json.dumps(audit(Path(__file__).resolve().parents[1]/'data/timing/head_pairs.txt'),indent=2))
