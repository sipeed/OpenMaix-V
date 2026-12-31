"""Functional CPU execution of one FP32 or byte-layout instruction group."""
import numpy as np
from tools.linesim import check

def vector(data,kind):
    if kind==5<<26:
        return (np.frombuffer(data,'<u2').astype('<u4')<<16).view('<f4')
    check(kind==7<<26,'vector type')
    return np.frombuffer(data,'<f4')

def sum8(values):
    """One FP32 beat, folding lanes at distances 4, 2 and 1."""
    u=values[...,:4]+values[...,4:]
    v=u[...,:2]+u[...,2:]
    return v[...,0]+v[...,1]

def reduce4(values):
    """Accumulate in four FP32 lanes, then fold even and odd lanes."""
    lanes=np.cumsum(values.reshape(-1,4),axis=0,dtype='<f4')[-1]
    return (lanes[0]+lanes[2])+(lanes[1]+lanes[3])

def execute(unit,streams,mem):
    def read(p):
        src,=streams[p]
        return mem.read(src)
    if unit==5 and len(streams[3])==2:
        from .nonlinear import apply
        setup,core=streams[3]
        table,src=streams[0]
        output,=streams[4]
        check(setup[41]==0x4400 and setup[32]==1711,'table load')
        check((core[41],core[43],core[44]) in ((0x4040,0x3b00,0xed13),(0x41c0,0x800,0x18),(0x4240,0x800,0xe800)),'lookup mode')
        raw=mem.read(table)[:setup[32]+1]
        a=vector(mem.read(src),core[31])
        check(a.size==core[32]+1==core[38]+1,'lookup shape')
        edge=np.array([core[k] for k in range(45,51)],'<u4').view('<f4')
        if core[41]==0x4040:
            y=apply(a,raw,edge)
        else:
            from .fraction import apply as fractional
            y=fractional(a,raw,'exp2' if core[41]==0x41c0 else 'log2')
    elif unit==5:
        core,=streams[3]
        output,=streams[4]
        op=core[41]
        def fp(p):
            if p==1 and core[33]==15<<26:
                src,=streams[1]
                check(src[2]==3 and core[4]==0 and core[13]==(0x1b000000|core[34])
                      and 2*(core[34]+1)==max(16,core[38]+1),'scalar broadcast')
                value=vector(mem.read({**src,2:31}),7<<26)[0]
                return np.full(core[38]+1,value,'<f4')
            v=vector(read(p),core[31+2*p])
            if core[2]&3:
                check(p==0 and core[32]==7 and len(v)==8*(core[3]+1),'reduction beats')
            else:
                check(len(v)==core[32+2*p]+1,'floating shape')
            return v
        a=fp(0)
        if core[2]&3:
            rows=core[18]
            check(rows in (1,8) and core[17]+rows==8 and core[38]+1==rows
                  and ((core[42]&0xffff)+1)*rows==len(a),'sum dimensions')
            y=np.zeros(8,'<f4')
            check(op in (0x4010,0x4016),'reduction mode')
            values=a*a if op==0x4016 else a
            if rows==1:
                y[0]=reduce4(values)
            else:
                check(len(values)==8*rows,'one beat per row')
                y[:rows]=sum8(values.reshape(rows,8))
        elif op==0x4010:y=a+fp(2)
        elif op==0x4002:y=a*fp(1)
        elif op==0x4012:y=a*fp(1)+fp(2)
        elif op==0x40c0:y=np.sqrt(a)
        elif op==0x4140:y=np.reciprocal(a)
        else:raise ValueError('unknown arithmetic')
        check(np.isfinite(y).all(),'arithmetic output')
    elif unit==11:
        core,=streams[1]
        output,=streams[2]
        src,=streams[0]
        narrow=core[1]==0 and src[2]==15
        if narrow:
            check(src[5]==32 and src[9]==core[17] and not any(src[k] for k in (10,11,12)),'pack rows')
            raw=mem.read({**src,2:31})
        else:
            raw=read(0)
        arr=np.frombuffer(raw,'u1')
        check(len(arr)==32*(core[17]+1),'data size')
        size=32*(core[18]+1)
        if core[1]==0:
            check(2*size==len(arr),'pack ratio')
            y=arr.reshape(-1,32)[:,:16].copy() if narrow else arr[:size]
        elif core[1]==2:
            y=np.concatenate([np.zeros(core[5]//2,'u1'),arr[:core[6]//2]])
        elif core[1]==1:
            shape={(433,416,0,0):(8,4,4),(455,435,417,400):(16,32,1)}[tuple(core[j] for j in range(9,13))]
            y=arr.reshape(-1,*shape).swapaxes(1,2).copy()
        else:raise ValueError('layout')
        check(y.nbytes==size,'layout size')
    else:raise ValueError('unknown unit')
    if unit==5:
        check(core[37] in (5<<26,7<<26),'destination type')
        if core[37]==5<<26:
            bits=y.astype('<f4').view('<u4')
            y=((bits+32767+((bits>>16)&1))>>16).astype('<u2')
        check(y.nbytes==32*(core[6]+1),'output beats')
    check(output[2]+1==y.nbytes and not output[13],'output shape')
    mem.put(output[4],y.tobytes())
    return y
