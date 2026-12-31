"""Summarize paired loopback logs after checking both outputs for every run."""
from pathlib import Path
import argparse,statistics as stats,json
import numpy as np
from .check_qwen_client import check

def summary(folder,nv,mx):
    rows=[]
    for n in range(7):
        for k in (('mx4','fp4') if n%2 else ('fp4','mx4')):
            directory=folder/f'{k}-{n}'
            check(nv if k=='fp4' else mx,directory,'layer2')
            raw=directory.with_suffix('.log').read_text().strip().splitlines()
            cols=[line.split() for line in raw if not line.startswith("parts_us ")]
            joined=any(c and c[0]=="attend128s" for c in cols)
            merged=any(c and c[0]=="linear2560x4" for c in cols)
            packed=any(c and c[0]=="score4" for c in cols)
            calls=(54 if merged else 93)-8*joined-17*packed
            if len(cols)==14+5*merged+joined+4*packed and cols[3][0]=='projection_flushes':
                counts=cols.pop(3)
                if merged:
                    if counts!=['projection_flushes','42','bytes','370688']:raise ValueError('merged updates')
                elif counts not in (['projection_flushes','120','bytes','788480'],['projection_flushes','3080','bytes','3153920']):raise ValueError('updates')
            if len(cols)!=(13+5*merged+joined+4*packed) or cols[0][0]!='init_us':raise ValueError('log length')
            if any(c[:5]!=['position',str(i),'calls',str(calls),'us'] for i,c in enumerate(cols[1:3])):raise ValueError('calls')
            timing={c[0]:float(c[3])/2000 for c in cols[3:] if c[2]=='sync_us'}
            if len(timing)!=(10+5*merged+joined+4*packed) or sum(int(c[1]) for c in cols[3:])!=2*calls:raise ValueError('graphs')
            r=dict(round=n,format=k,init_ms=float(cols[0][1])/1000,
                   ms_per_position=sum(float(c[5]) for c in cols[1:3])/2000,
                   sync_ms=sum(timing.values()),by_graph_ms=timing)
            if not 0<r['sync_ms']<=r['ms_per_position'] or not r['init_ms']>0:raise ValueError('timing')
            rows.append(r)
    med={}
    for mode in ('fp4','mx4'):
        med[mode]={}
        for key in ('init_ms','ms_per_position','sync_ms'):
            a=[r[key] for r in rows if r['format']==mode and r['round']]
            med[mode][key]=[min(a),stats.median(a),max(a)]
    return dict(host_only=True,warmup_round=0,samples=rows,low_median_high=med)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('folder','nv','mx','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    report=summary(a.folder,a.nv,a.mx)
    print(json.dumps(report['low_median_high']))
    with a.out.open('x') as f:json.dump(report,f,indent=2,allow_nan=False)
