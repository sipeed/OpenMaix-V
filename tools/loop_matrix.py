"""Factorial control-flow test of the local assembler. No SDK or device I/O."""
from tools.dispatch import assemble,simulate

import csv,sys


def program(n,reps,skip):
    if n not in (0,100,200,400) or reps not in (0,1,4,16,64) or type(skip)!=bool:
        raise ValueError('only the fixed test grid is supported')
    from .controlc import compile_source
    kind='bypass' if skip else 'nop'
    listing,_,_=compile_source(f'for _ in range({reps}):\n    {kind}({n})')
    return listing


def check(n,reps):
    a,b=[assemble(program(n,reps,skip)) for skip in (False,True)]
    assert [i for i,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y]==([3] if n else [])
    assert a[3]==0x1000001a5 and b[3]==a[3]+(n<<32)
    assert a[4:4+n]==(0,)*n
    for skip,code in enumerate([a,b]):
        s=simulate(code,limit=30000)
        cycle=[2,3]+([] if skip else list(range(4,n+4)))+[4+n,5+n]
        path=[0,1]+cycle*reps+[2,6+n]
        assert [x['pc'] for x in s['events']]==path
        assert s['registers'][25]==0
        assert s['counts'].get('NOP',0)==(0 if skip else n*reps)
        assert s['counts']['BRANCH_Z']==reps+1
        assert s['counts'].get('JUMP',0)==2*reps
        assert s['counts']['EXIT']==1
        assert s['cycles']==len(path)
        yield n,reps,skip,len(code),s['counts'].get('NOP',0),len(path)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('do not use -O')
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(['n','repetitions','skip','static_words','local_nop_visits','local_path_length'])
    for n in (0,100,200,400):
        for reps in (0,1,4,16,64):
            w.writerows(check(n,reps))
