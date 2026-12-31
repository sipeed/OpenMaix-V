"""Service demand of our generated graphs. Model cycles have no physical calibration."""
import argparse
import json
from pathlib import Path
from .device_sim import plan,Conditional

def trace(blob,*,dma=32,mac=128,vector=8,layout=32,setup=1,control=None):
    rates=dict(dma_bytes=dma,macs=mac,vector_elements=vector,layout_bytes=layout,setup=setup)
    if any(type(v)!=int or v<=0 for v in rates.values()):raise ValueError('positive integer parameters required')
    program=plan(blob)
    events=[]
    stats=[]
    cores=program['cores'] if isinstance(program,dict) else [program]
    for i,(n,reads,compute,writes,unit) in enumerate(cores):
        elapsed=0
        metrics=dict(read_bytes=0,write_bytes=0,macs=0,vector_elements=0,layout_bytes=0,table_bytes=0)
        def issue(engine,operation,key,work,rate):
            nonlocal elapsed
            metrics[key]+=work
            duration=setup+(work+rate-1)//rate
            events.append(dict(core=i,unit=engine,name=operation,ts=elapsed,dur=duration,cname=engine,
                               args={key:work,'per_cycle':rate}))
            elapsed+=duration
        for entry in reads:
            issue('SDMA','read X','read_bytes',entry[0][2]+1,dma)
        if isinstance(compute,Conditional):
            if type(control)!=int or not 0<=control<2**32:
                raise ValueError('dynamic graph requires --control uint32')
            compute=compute.resolve(control)
        if unit:compute,writes=[(unit,compute)],[writes]
        for engine,job in compute:
            if engine==1:
                config=job[3][0]
                width=32 if config[4]&~0x1ffff in (0,0x1d200000) else 16
                k=width*((config[4]&8191)+1)
                issue('CONV',f'K{k} x 128','macs',128*k,mac)
            elif engine==9:
                issue('SDMA','read X','read_bytes',job[0][2]+1,dma)
            elif engine==5:
                if len(job[3])==2:
                    issue('TENG','load table','table_bytes',job[3][0][32]+1,layout)
                reg=job[3][-1]
                name={0x4010:'add',0x4002:'mul',0x4012:'fma',0x40c0:'sqrt',0x4140:'recip',0x4040:'lookup'}.get(reg[41],'vector')
                if reg[2]&3:
                    name='sum' if reg[41]==0x4010 else 'squares'
                    count=reg[18]*((reg[42]&65535)+1)
                else:count=reg[38]+1
                issue('TENG',name,'vector_elements',count,vector)
            elif engine==11:
                reg=job[1][0]
                issue('DAU','arrange','layout_bytes',32*(1+max(reg[17],reg[18])),layout)
            else:raise ValueError('unknown unit')
        for entry in writes:
            issue('SDMA','write Y','write_bytes',entry[3][2]+1,dma)
        stats.append(dict(core=i,cycles=elapsed,**metrics))
    return dict(origin='sim',time_unit='model_cycle',model='serial_jobs_independent_cores',
                limits='No queue overlap, contention, IDMA, barriers or runtime overhead. Uncalibrated.',
                rates=rates,cores=stats,span=max(c['cycles'] for c in stats),events=events)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    for name,v in dict(dma=32,mac=128,vector=8,layout=32,setup=1).items():
        parser.add_argument('--'+name,type=int,default=v)
    parser.add_argument('--control',type=int,help='First uint32 in X for a data-dependent graph')
    args=vars(parser.parse_args())
    image=args.pop('model').read_bytes()
    print(json.dumps(trace(image,**args),indent=2))
