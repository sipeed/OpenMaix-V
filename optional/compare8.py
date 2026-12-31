"""Verify six permutations of the first eight positions through eight layers."""
import argparse,json,math,re,statistics
from pathlib import Path

ORDER=((37,29,27),(29,27,37),(27,37,29),(27,29,37),(29,37,27),(37,27,29))

def summarize(log):
    init=re.findall(r'^setup_us ([0-9.]+)$',log,re.M)
    rows=[r.split() for r in log.splitlines() if r.startswith('round ')]
    if len(init)!=1 or not 0<float(init[0])<math.inf or len(rows)!=18:raise ValueError('incomplete')
    data={k:[] for k in ORDER[0]}
    for i,row in enumerate(rows):
        r,j=divmod(i,3)
        k=ORDER[r][j]
        if len(row)!=14 or row[::2]!=['round','slot','schedule','calls','checked','elapsed_us','sync_us']:
            raise ValueError('fields')
        if list(map(int,row[1:10:2]))!=[r,j,k,64*k,655360]:raise ValueError('case')
        t,s=map(float,row[11::2])
        if not 0<s<=t<math.inf:raise ValueError('duration')
        data[k].append((t/1000,s/1000))
    summary={}
    for k,vals in data.items():
        t,s=zip(*vals)
        summary[k]=dict(times_ms=t,sync_ms=s,median_ms=statistics.median(t),
                        min_ms=min(t),max_ms=max(t),median_sync_ms=statistics.median(s))
    pairs={}
    for a,b in [(37,29),(29,27),(37,27)]:
        diffs=[x[0]-y[0] for x,y in zip(data[a],data[b])]
        pct=[100*d/t[0] for d,t in zip(diffs,data[a])]
        pairs[f'{a}-{b}']=dict(differences_ms=diffs,median_ms=statistics.median(diffs),
                               positive=sum(d>0 for d in diffs),median_percent=statistics.median(pct),
                               minimum_percent=min(pct),maximum_percent=max(pct))
    return dict(setup_ms=float(init[0])/1000,calls=sum(ORDER[0])*64*6,checked=18*655360,
                schedules=summary,pairs=pairs)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('file',type=Path)
    print(json.dumps(summarize(p.parse_args().file.read_text()),indent=2))
