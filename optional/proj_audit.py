"""Audit one pair_proj run against an explicit ordered list of shapes."""
import argparse,json,math,re,statistics
from pathlib import Path

SHAPES={'loop2560x8':(5,8),'loop4096x5r':(8,5),'qkv_6144x2560':(5,12),
        'down_2560x9728r':(19,5),'gateup_19456x2560':(5,38)}
def audit(log,names,rounds=23):
    if not names or len(set(names))!=len(names) or not set(names)<=SHAPES.keys() or not 4<=rounds<=100:
        raise ValueError('cases or rounds')
    lines=[l.strip() for l in log.splitlines() if l.strip().startswith(('pair','proj_pairs_ok'))]
    total=2*rounds*len(names)
    if len(lines)!=total+1 or lines[-1]!=f'proj_pairs_ok {total}':
        raise ValueError('missing rows or final count')
    report={}
    it=iter(lines)
    for name in names:
        k,t=SHAPES[name]
        w=4*k*t*37376
        x={'v2':[],'super':[]}
        for i in range(rounds):
            for j in range(2):
                m=('v2','super')[(i+j)%2]
                row=next(it)
                prefix=f'pair {name} round {i} slot {j} mode {m} w_bytes {w} out_bytes {2048*t} sync_us '
                if not row.startswith(prefix) or not re.fullmatch(r'[0-9]+[.][0-9]{3}',row[len(prefix):]):
                    raise ValueError(row)
                us=float(row[len(prefix):])
                if not math.isfinite(us) or us<=0:raise ValueError(row)
                x[m].append(us)
        d=[a-b for a,b in zip(x['v2'][3:],x['super'][3:])]
        report[name]=r=dict(w_bytes=w,pairs=len(d),faster_pairs=sum(v>0 for v in d),median_saved_us=statistics.median(d))
        for m,a in x.items():
            b=sorted(a[3:])
            med=statistics.median(b)
            r[m]=dict(first_us=a[0],median_us=med,p95_us=b[math.ceil(len(b)*.95)-1],effective_w_gbs=w/med/1000)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('log',type=Path)
    p.add_argument('names',nargs='+',choices=list(SHAPES))
    p.add_argument('--rounds',type=int,default=23)
    a=p.parse_args()
    print(json.dumps(audit(a.log.read_text(),a.names,a.rounds),indent=2,allow_nan=False))
