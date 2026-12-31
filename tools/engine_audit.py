"""Validate order, counts and times, then recompute summaries using nearest-rank P95."""
from pathlib import Path
import math,json,statistics

def audit(path,names,rounds,*,pairs=()):
    lines=path.read_text().splitlines()
    count=len(names)*(rounds+3)
    if len(lines)!=count+len(names)+1 or lines[-1]!=f'bench_ok calls {count}':
        raise ValueError('missing data')
    by={k:[] for k in names}
    data=iter(lines)
    for stage,r in [('first',0),('warm',1),('warm',2)]+[('timed',i) for i in range(rounds)]:
        for j in range(len(names)):
            k=names[(j+(r if stage=='timed' else 0))%len(names)]
            row=next(data).split()
            if row[:-1]!=f'call {k} {stage} round {r} slot {j} sync_us'.split():raise ValueError('order')
            x=float(row[-1])
            if not math.isfinite(x) or x<=0:raise ValueError('duration')
            by[k].append(x)
    table={}
    for k,v in by.items():
        y=sorted(v[3:])
        result=dict(first_us=v[0],timed=len(y),min_us=y[0],median_us=statistics.median(y),
                    p95_us=y[(95*rounds-1)//100],max_us=y[-1])
        line=next(data).split()
        if line[:2]!=['summary',k] or line[2::2]!=list(result) or len(line)!=14:raise ValueError('fields')
        if any(not abs(float(x)-v)<=.0011 for x,v in zip(line[3::2],result.values())):raise ValueError('summary')
        table[k]=result
    if len(names)==3:
        for k in names[1:]:
            d=[a-b for a,b in zip(by[names[0]][3:],by[k][3:])]
            table[names[0]+' minus '+k]=dict(median_us=statistics.median(d),positive=sum(x>0 for x in d))
    for ref,new in pairs:
        saved=[(x-y,100*(1-y/x)) for x,y in zip(by[ref][3:],by[new][3:])]
        us,pc=zip(*saved)
        table[ref+" minus "+new]=dict(median_us=statistics.median(us),median_percent=statistics.median(pc),
            min_percent=min(pc),max_percent=max(pc),positive=sum(t>0 for t in us))
    return table

if __name__=='__main__':
    p=Path(__file__).resolve().parents[1]/'data/timing'
    names="both sdma2_only_28mb conv2_only_28mb conv2_sdma2_gateup qkv_loop conv4_only_9mb conv4_sdma2_qkv".split()
    multi=audit(p/"multi.txt",names,30,pairs=[(names[0],names[3]),(names[4],names[6])])
    print(json.dumps({"multi":multi,**audit(p/'probe.txt',['both','sdma_only','conv_only'],30),
                      **audit(p/'mlp.txt',['fused_mlp'],200)},indent=2))
