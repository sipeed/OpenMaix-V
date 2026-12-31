"""Bounded FP32 recurrence. Emit one dispatcher loop over alternating scratch tiles."""
from .element import fp,OPS
from .projection import words,local
from .linesim import check,decode

def program(op,n,count,inputs,dest,scratch,index):
    check(1<=count<=64 and op in ('add','mul','fma'),'iteration')
    def step(src,target):
        _,ports,_,_=fp(op,n)
        for p,addr in zip(OPS[op][1],[src,*inputs[1:]]):
            ports[p]=words(local(addr,n*4))
        ports[4]=words(local(target,n*4))
        return 5,ports
    head=dest if count%2 else scratch
    other=scratch if count%2 else dest
    jobs=[step(inputs[0],head)]
    pairs=(count-1)//2
    if pairs:
        tag=f'repeat{index}'
        jobs.extend([(None,['ADD target=12 immediate=0',f'ADD target=13 immediate={pairs}',
                            f'{tag}: BRANCH_Z reg=13 offset=@{tag}end']),
                     step(head,other),step(other,head),
                     (None,['ADD mode=1 target=13 immediate=4294967295',
                            f'JUMP reg=12 offset=@{tag}',f'{tag}end:'])])
    if count%2==0:
        jobs.append(step(head,dest))
    return jobs

def trace(body):
    """Follow encoded relative branches in the compute phase, with finite bounds."""
    pc=0
    state={}
    result=[]
    for _ in range(8192):
        if pc==len(body):return result
        check(0<=pc<len(body),'dispatch target')
        w=body[pc]
        op,f=decode(w)
        nxt=pc+1
        if op=='ADD':
            r=f['target']
            check(r in (12,13) and f['mode']<=1 and not f['source'],'loop register')
            value=f['immediate']
            if f['mode']:
                check(r in state,'uninitialized counter')
                value+=state[r]
            state[r]=value&0xffffffff
        elif op=='BRANCH_Z':
            check(f['reg']==13 and 13 in state and f['offset']>0,'loop branch')
            if not state[13]:nxt=pc+f['offset']
        elif op=='JUMP':
            check(f['reg']==12 and state.get(12)==0 and not f['mode'] and not f['forward'] and f['offset']>0,'loop jump')
            nxt=pc-f['offset']
        else:result.append(w)
        pc=nxt
    raise ValueError('dispatch limit')
