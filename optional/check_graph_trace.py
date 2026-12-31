"""Trace accounting invariants. No measurements or board files required."""
from .graph_trace import trace
from .story_fused import source,NAMES
from .graph import build
from .device_sim import plan
from .sharded import build as split
from .check_repeat import case
from .check_element import case as element
from .check_pair_sum import compile_pair,container

def verify(image,macs=None):
    result=trace(image)
    cores=result['cores']
    stats=plan(image)
    n=stats['size'] if isinstance(stats,dict) else stats[0]
    if len(cores)==1 and cores[0]['read_bytes']!=n:raise ValueError('traffic')
    if macs is not None and sum(row['macs'] for row in cores)!=macs:raise ValueError('MAC count')
    if trace(image,dma=16)['span']<=result['span']:raise ValueError('sensitivity')
    for row in cores:
        clock=0
        for event in result['events']:
            if event['core']==row['core']:
                if event['ts']!=clock:raise ValueError('duration')
                clock+=event['dur']
        if clock!=row['cycles']:raise ValueError('core totals')
    return result

if __name__=='__main__':
    for name,width in zip(NAMES,[64,64,192,192,256]):
        print(name,verify(build(source(name)),width*128)['cores'])
    for n,c in ((3,2),(4,2),(4,4)):
        result=verify(split(n,c),n*8192)
        if sum(v['read_bytes'] for v in result['cores'])!=128*c+n*17408:
            raise ValueError('duplicate activation traffic')
        print(n,c,result['span'])
    for t in (1,7,64):
        m,_,_=case('add',128,t)
        if verify(m)['cores'][0]['vector_elements']!=128*t:raise ValueError('loop timing')
    for name in ('prefix','sum','pack16'):
        verify(element(name,128)[0])
    for kind in ('fp4','g128'):
        lanes,data,n,m=compile_pair(kind)
        verify(container([lanes],[1,n//4],[1,m//4],data),128*1024)
    print('16 graph service checks passed')
