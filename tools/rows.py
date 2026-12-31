"""Lower copy-only message rounds to disjoint FP32 row transfers."""
from .linec import config, assign
from .dispatch import assemble
import importlib.util
from pathlib import Path

ROW=16384
LOCAL=0x70000
QUEUES=0x68000

def routes(name,count):
    if name not in ('pairs','ring_gather','echo','ring_pass') or count not in (2,4) or (name=='echo' and count!=2):
        raise ValueError('unsupported plan')
    source=Path(__file__).resolve().parents[1]/'maix-bench'/'plans.py'
    spec=importlib.util.spec_from_file_location('plans',source)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ids=[list(range(i*4096,(i+1)*4096)) for i in range(count)]
    indices=mod.play(mod.PLANS[name](count,4096),ids)
    result=[]
    for row in indices:
        spans=[]
        start=0
        for end in range(1,len(row)+1):
            if end==len(row) or row[end]!=row[end-1]+1:
                spans.append((4*row[start],4*start,4*(end-start)))
                start=end
        result.append(spans)
    return result


def transfer(read,offset,local,length,ptr=None):
    beats=length//32-1
    ports={}
    def sequence(port,commands):
        seq=commands+[config(1,0),config(0,1),'WAIT disable=0']
        ports[port]=assemble('\n'.join(seq+['NOP']*(-len(seq)%4)))
    # External pointer slot index: default 0 (X) for reads, 2 (Y) for writes; each 64-bit pointer takes 2 words.
    off_words=(0 if read else 4) if ptr is None else 2*ptr
    system=[f'LDM base=0 reg=16 count_minus_one=1 offset_words={off_words}',
            'MV reg=16 eu=0 address=3 count_minus_one=1 mask=4294967295',
            config(2,length-1),config(5,offset),config(14,64)]
    system.extend(config(r,0) for r in range(10,14))
    sequence(0 if read else 3,system)
    sequence(2,[config(2,2 if read else 1),config(3,beats if read else 0),
                config(4,0 if read else beats),config(5,beats)])
    if read:
        sequence(3,[config(2,length-1),config(3,0),config(4,0),config(5,local),config(14,0)]
                 +[config(r,0) for r in range(10,14)])
    else:
        sequence(1,[config(2,length-1),config(3,0),config(4,local)]+[config(r,0) for r in range(9,14)])
    return ports


def lower(name,count):
    cores=[]
    for row,spans in enumerate(routes(name,count)):
        io=[assign(0,0)]
        peer=['BARRIER']
        work=['BARRIER',config(3,2*ROW)]
        offset=0
        jobs=[]
        for source,dest,size in spans:
            if (source|dest|size)%32 or not 0<=source<=count*ROW-size or dest!=offset or not 0<size<=ROW-dest:
                raise ValueError('invalid slice')
            jobs.append(transfer(True,source,LOCAL+dest,size))
            offset+=size
        if offset!=ROW:
            raise ValueError('incomplete row')
        jobs.append(transfer(False,row*ROW,LOCAL,ROW))
        for j,job in enumerate(jobs):
            work+=['WAIT_AUTH units=256',config(0,0,9)]
            for port,words in sorted(job.items()):
                origin=QUEUES+1024*j+256*port
                if not 0<len(words)<=32 or len(words)%4 or origin+256>LOCAL:
                    raise ValueError('invalid queue')
                for idx,word in enumerate(words):
                    for half in (0,1):
                        addr=origin+idx*8+half*4
                        io.extend([assign(10,(word>>(32*half))&0xffffffff),
                                   f'STM base=0 reg=10 offset_words={addr//4}'])
                work+=[config(64+3*port,origin//32,9),config(65+3*port,len(words)//4-1,9),config(82,1<<port,9)]
            work+=['WAIT disable=2','BARRIER']
            peer.append('BARRIER')
        cores.append([assemble('\n'.join(io+work+['INTERRUPT','EXIT'])),assemble('\n'.join(peer+['EXIT']))])
    return cores
