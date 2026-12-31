"""Compile a one-line FP32 arithmetic or byte rearrangement program."""
from .projection import ACT,OUT,block,local,words,issue,transfer,assign,config,assemble
from .idma import program

OPS={'add':(0x4010,[0,2]),'mul':(0x4002,[0,1]),'fma':(0x4012,[0,1,2]),
     'sqrt':(0x40c0,[0]),'recip':(0x4140,[0]),'sum':(0x4010,[0]),'squares':(0x4016,[0])}

def fp(name,n):
    code,ports=OPS[name]
    reduction=name in ('sum','squares')
    result=1 if reduction else n
    output=32 if reduction else 4*n
    registers=dict.fromkeys([*range(8,17),39,40,*range(52,57),74,42],0)
    registers.update({2:260+sum(32<<p for p in ports)+3*reduction,6:output//32-1,
                      37:7<<26,38:result-1,41:code})
    if reduction:
        registers.update({17:7,18:1,42:(1<<28)|(n-1)})
        registers.update(dict.fromkeys(range(19,31),0))
        registers.update({20:64,23:0x1c3,24:0x1b1,25:0x1a0})
    if name in ('sqrt','recip'):
        registers.update(dict.fromkeys(range(43,51),0))
        registers.update({47:0xff800000,49:0x7f800000})
    for p in range(3):
        if p in ports:
            registers[3+p]=n//8-1
        registers[31+p*2]=(7<<26) if p in ports else 0
        registers[32+p*2]=(7 if reduction else n-1) if p in ports else 0
    streams={p:words(local(ACT+4*n*j,4*n)) for j,p in enumerate(ports)}
    if reduction:
        streams[0]=words(local(ACT,32,[(32,n//8)]))
    streams[3]=words(block(registers)+[config(1,0),config(0,1),'WAIT disable=0'])
    streams[4]=words(local(OUT,output))
    return 5,streams,len(ports)*4*n,output

def reshape(name,n):
    size=4*n
    fields={20:0,21:0,17:size//32-1}
    if name=='pack16' and size%64==0:
        out=size//2
        fields[1]=0
    elif name=='prefix':
        out=size+512
        fields.update({1:2,3:0,4:1,5:1024,6:2*size,7:0,8:0})
    elif name in ('scale128','scale4') and size%512==0:
        out=size
        fields[1]=1
        fields.update(dict.fromkeys(range(9,17),0))
        swaps=[0x1b1,0x1a0] if name=='scale128' else [0x1c7,0x1b3,0x1a1,0x190]
        fields.update(enumerate(swaps,9))
    else:raise ValueError('unsupported layout')
    fields[18]=out//32-1
    src=local(ACT,16,[(32,size//32)]) if name=='pack16' else local(ACT,size)
    return 11,{0:words(src),1:words(block(fields)+[config(0,1),'WAIT disable=0']),
               2:words(local(OUT,out))},size,out

def compile_op(name,n):
    if type(n)!=int or not 8<=n<=4096 or n%8:
        raise ValueError('expected a multiple of 8')
    unit,streams,size,out=fp(name,n) if name in OPS else reshape(name,n)
    read,fetch=issue(9,transfer(True,0,ACT,size),0x66000)
    write,save=issue(9,transfer(False,0,OUT,out),0x66800)
    prepare,run=issue(unit,streams,0x68000)
    sync=['BARRIER']
    io=[assign(0,0)]+read+write+sync+[config(3,size+out)]+fetch+sync+sync+save+sync+['INTERRUPT','EXIT']
    eu=[assign(0,0)]+prepare+sync+sync+run+sync+sync+['EXIT']
    lanes,data=program([assemble('\n'.join(l)) for l in (io,eu)])
    return lanes,data,size,out
