"""One-token wide projection, 128 output columns.
Field definitions: docs/opcodes.md.
Only the X and Y model arguments are used. No device access.
"""
from .dispatch import assemble
from .linec import config,assign
from .rows import transfer
ACT=0x70000
WEIGHT=0x71000
PARAM=0x8a000
OUT=0x8b000

def words(commands):
    return assemble('\n'.join(commands+['NOP']*(-len(commands)%4)))

def block(fields):
    return [config(r,v) for r,v in fields.items()]

def local(base,size,strides=(),wide_end=None):
    fields={2:size-1,3:0,4:base,9:0,10:0,11:0,12:0,13:0,1:0}
    for i,(stride,num) in enumerate(strides):
        fields[5+i]=stride
        fields[9+i]=num-1
    if wide_end is not None:
        tail=wide_end//32
        distance=0x65c00//32-tail
        fields.update({13:64,14:0xec3b000|(tail>>10),15:0x2e1b8400|(tail&1023),
                       16:(distance>>10)&1023,17:distance&1023})
    return block(fields)+[config(0,1),'WAIT disable=0']

def array(k):
    groups=k//16
    load={4:0xc600000|(15<<13)|(groups-1),5:257,6:8*k-1}
    load.update(dict.fromkeys(range(7,15),0))
    setup=block(load)+[config(2,2),config(0,2),'WAIT disable=0']
    params=block({5:258,6:31,0:2})+['WAIT disable=0',config(2,1)]
    product={3:5,15:0,16:0x6360000,17:0xfc000000|((groups-1)*8),
             18:1<<22,19:(2048//k)<<16,20:0x3f800000,21:groups-1,23:15,1:0,0:1}
    return {0:words(local(ACT,2*k)),
            2:words(local(WEIGHT,32,[(2*k,8),(32,groups),(16*k,16)],WEIGHT+256*k)+local(PARAM,1024)),
            3:words(setup+params+block(product)+['WAIT disable=0']),
            4:words(local(OUT,512))}

def issue(unit,job,address):
    prep=[]
    run=[f'WAIT_AUTH units={1<<(unit-1)}',config(0,0,unit)]
    for p,code in sorted(job.items()):
        if not 0<len(code)<=64 or len(code)%4 or not 0x66000<=address<=ACT-512:
            raise ValueError('stream size or placement')
        for j,w in enumerate(code):
            for h in range(2):
                prep+=[assign(10,(w>>(32*h))&0xffffffff),
                       f'STM base=0 reg=10 offset_words={address//4+2*j+h}']
        run+=block_unit(unit,p,address,len(code))
        address+=512
    return prep,run+['WAIT disable=2']

def block_unit(unit,p,address,n):
    return [config(64+3*p,address//32,unit),config(65+3*p,n//4-1,unit),config(82,1<<p,unit)]

def compile_tile(k):
    if k not in (64,128,192,256,320,384):
        raise ValueError('invalid reduction width')
    return stages(array(k),2*k,256*k,1024,512)


def stages(streams,activation,weight,params,result,output=OUT):
    size=activation+weight+params
    if not (0<activation<=WEIGHT-ACT and 0<weight<=PARAM-WEIGHT and 0<params<=output-PARAM and 0<result<=0x90000-output):
        raise ValueError('scratch layout')
    if (activation|weight|params|result)%32:
        raise ValueError('unaligned transfer')
    io=[assign(0,0)]
    eu=[assign(0,0)]
    ops=[config(3,size+result)]
    for j,(off,base,n) in enumerate([(0,ACT,activation),(activation,WEIGHT,weight),(activation+weight,PARAM,params)]):
        prep,run=issue(9,transfer(True,off,base,n),0x66000+2048*j)
        io+=prep
        ops+=run
    prep,write=issue(9,transfer(False,0,output,result),0x67800)
    io+=prep
    prep,mat=issue(1,streams,0x68000)
    eu+=prep
    sync=['BARRIER']
    io+=sync+ops+sync+sync+write+sync+['INTERRUPT','EXIT']
    eu+=sync+sync+mat+sync+sync+['EXIT']
    return [assemble('\n'.join(lane)) for lane in (io,eu)]
