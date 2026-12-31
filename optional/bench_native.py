"""Run all 29 benchmark configurations with the local compiler and simulator.

One configuration may execute many device files and host-side routines. This checks
functional outputs only. Neither peer traffic nor latency is reproduced.
"""
import argparse
import json
import sys
from .collective import CASES,PLANS,check as messages
from .check_shift import check as shift
from .check_conditional import check as conditional
from .tile_bench import test as tiles

def run(name,n):
    if name in PLANS:
        messages(name,n)
        return 'shared_input',4
    if name in ('branch','loop'):
        conditional(name)
        return 'dynamic_vector',4 if name=='branch' else 7
    if name in ('branch_skip','wait'):
        shift(name)
        return 'dynamic_rows',4
    sets=2 if name in ('experts','experts_fp4') else 1
    tiles(name,n,sets)
    return 'host_scheduled_tiles',sets

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',choices=sorted(CASES))
    p.add_argument('--cores',type=int,choices=[1,2,4])
    p.add_argument('--list',action='store_true')
    a=p.parse_args()
    records=[]
    for name,case in CASES.items():
        if a.case and a.case!=name:continue
        for n in case.cores:
            if a.cores and a.cores!=n:continue
            record=dict(name=name,cores=n)
            if not a.list:
                from contextlib import redirect_stdout
                with redirect_stdout(sys.stderr):mode,sets=run(name,n)
                record.update(mode=mode,sets=sets,passed=True)
            records.append(record)
    if not records:p.error('no matching case and core count')
    print(json.dumps(dict(origin='inventory' if a.list else 'local_simulation',
                          configurations=len(records),sets=sum(r.get('sets',0) for r in records),
                          results=records),indent=2))
