"""Compile one packed-argument graph to dual dispatcher code plus IDMA sections."""
import re
import struct
from .projection import local,words,block_unit,array,config,assemble,transfer
from .idma import attach
from .element import fp,OPS
from .linesim import check

def emit(jobs,base,image,*,reuse=False):
    offsets={}
    data=bytearray()
    commands=[]
    for unit,ports in jobs:
        if unit is None:
            commands.extend(ports)
            continue
        commands.extend([f'WAIT_AUTH units={1<<(unit-1)}',config(0,0,unit)])
        for p,stream in sorted(ports.items()):
            check(len(stream)%4==0 and 0<len(stream)<=64,'port size')
            raw=struct.pack('<%dQ'%len(stream),*stream)
            if not reuse or raw not in offsets:
                offsets[raw]=base+len(data)
                data.extend(raw)
            commands.extend(block_unit(unit,p,offsets[raw],len(stream)))
        commands.append('WAIT disable=2')
    # Both lanes load an IDMA bank even when one lane only waits at barriers.
    if not data and reuse:data.extend(bytes(32))
    return attach(image,base,data)+assemble('\n'.join(commands))

def schedule(inputs,jobs,outputs,input_offsets=None,output_base=0,*,compact=False):
    image=bytearray()
    inp=sum(n for a,n in inputs)
    out=sum(n for a,n in outputs)
    io=[(None,[config(3,inp+out)])]
    offset=0
    for i,(a,n) in enumerate(inputs):
        if input_offsets is not None:offset=input_offsets[i]
        io.append((9,transfer(True,offset,a,n)))
        offset+=n
    io.append((None,['BARRIER','BARRIER']))
    offset=output_base
    for a,n in outputs:
        io.append((9,transfer(False,offset,a,n)))
        offset+=n
    io.append((None,['BARRIER','INTERRUPT','EXIT']))
    compute=[(None,['BARRIER'])]+jobs+[(None,['BARRIER','BARRIER','EXIT'])]
    compact=compact or len(jobs)>12
    lanes=[emit(io,0x800,image,reuse=compact),emit(compute,0xbc00,image,reuse=compact)]
    image.extend(bytes(-len(image)%32))
    return lanes,struct.unpack('<%dQ'%(len(image)//8),image),inp,out

def compile_source(source,defs=(),*,replica=0,fuse=False):
    if fuse:
        from .fuse import fuse_tables
        source=fuse_tables(source,defs)
    check(type(replica)==int and 0<=replica<4,"replica index")
    check(0<len(source)<=16384,'source length')
    params={}
    for decl in defs:
        key,sep,s=decl.partition('=')
        check(sep and key.isidentifier() and key not in params and re.fullmatch('[1-9][0-9]{0,4}',s),'definition')
        params[key]=s
    names={}
    allocs=[]
    used=set()
    inputs=[]
    outputs=[]
    jobs=[]
    cursor=0x70000
    def reserve(name,dtype,n):
        nonlocal cursor
        check(re.fullmatch('[a-zA-Z][a-zA-Z0-9_]{0,47}',name) and name not in names,'bad tensor name')
        size=n*{'bf16':2,'f32':4,'u8':1}[dtype]
        check(0<size<=98304 and size%32==0 and cursor+size<=0x90000,'tensor size or alignment')
        a=cursor
        names[name]=(dtype,n,a,size)
        allocs.append((name,a,size))
        cursor+=size
        return a
    for line in source.splitlines():
        tokens=line.partition('#')[0].split()
        if not tokens:continue
        check(not outputs,'unexpected instruction after return')
        op,*args=tokens
        if op=='input':
            check(not jobs and len(args)==3,'input order')
            name,dtype,num=args
            if num.startswith('$'):
                used.add(num[1:])
                check(num[1:] in params,'missing parameter')
                num=params[num[1:]]
            check(dtype in ('bf16','f32','u8') and re.fullmatch('[1-9][0-9]{0,4}',num),'input type or size')
            reserve(name,dtype,int(num))
            inputs.append(names[name][2:])
        elif op=='return':
            check(args and all(n in names for n in args) and len(set(args))==len(args),'bad output')
            outputs=[names[n][2:] for n in args]
        elif op=='view':
            check(len(args)>=4,'view syntax')
            dest,offset,length,*sources=args
            check(re.fullmatch('[a-zA-Z][a-zA-Z0-9_]{0,47}',dest) and dest not in names,'view name')
            check(all(v in names for v in sources) and re.fullmatch('[0-9]{1,5}',offset) and re.fullmatch('[1-9][0-9]{0,4}',length),'view operands')
            kind,_,base,_=names[sources[0]]
            end=base
            seen=set()
            prev=None
            for v in sources:
                if v in seen:
                    raise ValueError(f'noncontiguous view: duplicate source {v} (views require distinct back-to-back tensors)')
                seen.add(v)
                t,_,addr,size=names[v]
                if t!=kind:
                    raise ValueError(f'noncontiguous view: dtype mismatch on {v} ({t} != {kind})')
                if addr!=end:
                    if addr<end:
                        raise ValueError(f'noncontiguous view: {v} at 0x{addr:x} precedes {prev} ending at 0x{end:x} (order sources by allocation)')
                    between=[f'{nm}({sz}B)' for nm,a,sz in allocs if end<=a<addr]
                    gap=f'; intervening: {", ".join(between)}' if between else f' ({addr-end}B gap)'
                    raise ValueError(f'noncontiguous view: {v} at 0x{addr:x} does not follow {prev} ending at 0x{end:x}{gap}')
                end+=size
                prev=v
            width={'bf16':2,'f32':4,'u8':1}[kind]
            addr=base+width*int(offset)
            size=width*int(length)
            if addr%32 or size%32 or addr+size>end:
                raise ValueError(f'view bounds: {dest} offset={offset} ({width*int(offset)}B) length={length} ({size}B) exceeds {end-base}B or 32B alignment')
            names[dest]=(kind,int(length),addr,size)
        elif op=='repeat':
            from .repeat import program
            check(len(args)>=5,'repeat syntax')
            count,kind,dest,*sources=args
            if count.startswith('$'):
                used.add(count[1:])
                check(count[1:] in params,'missing count')
                count=params[count[1:]]
            check(re.fullmatch('[1-9][0-9]?',count) and kind in ('mul','add','fma'),'repeat parameters')
            check(len(sources)==len(OPS[kind][1]) and all(v in names for v in sources),'repeat operands')
            n=names[sources[0]][1]
            check(n<=4096 and all(names[v][:2]==('f32',n) for v in sources),'repeat shape')
            out=reserve(dest,'f32',n)
            scratch=cursor
            if int(count)>1:cursor+=4*n
            check(cursor<=0x90000,'scratch size')
            jobs.extend(program(kind,n,int(count),[names[v][2] for v in sources],out,scratch,len(jobs)))
        else:
            check(len(args)>=2 and all(n in names for n in args[1:]),'unknown operand')
            dest=args[0]
            ins=[names[n] for n in args[1:]]
            n=ins[0][1]
            if op in ('fp4.bf16','g128.bf16','fp4.f32','g128.f32'):
                from .lowbit import graph_product
                out=reserve(dest,op.split('.')[-1],128)
                unit,streams=1,graph_product(op,n,ins,out)
            elif op.endswith(('.bf16','.f32')):
                from .mixed import mixed
                out=reserve(dest,op.split('.')[-1],n)
                unit,streams=5,mixed(op,ins,out)
            elif op in ('rowmul','rowsum'):
                from .mixed import rows8
                out=reserve(dest,'f32',64 if op=='rowmul' else 8)
                unit,streams=5,rows8(op,ins,out)
            elif op=='scale':
                from .mixed import scalar_mul
                out=reserve(dest,'f32',n)
                unit,streams=5,scalar_mul(n,ins,out)
            elif op in OPS:
                ports=OPS[op][1]
                check(len(ins)==len(ports) and all(v[:2]==('f32',n) for v in ins) and n<=4096,'FP operand')
                unit,streams,_,result=fp(op,n)
                for p,v in zip(ports,ins):
                    streams[p]=words(local(v[2],v[3]))
                if op in ('sum','squares'):
                    streams[0]=words(local(ins[0][2],32,[(32,n//8)]))
                out=reserve(dest,'f32',result//4)
                streams[4]=words(local(out,result))
            elif op in ('silu','sigmoid','exp2','log2'):
                from .activation import fn
                check(n<=4096 and [v[:2] for v in ins]==[('f32',n),('u8',1728)],'activation operands')
                out=reserve(dest,'f32',n)
                unit,streams=5,fn(op,n,ins[0][2],ins[1][2],out)
            elif op=='project':
                check(n in (64,128,192,256,320,384) and [v[:2] for v in ins]==[('bf16',n),('bf16',128*n),('f32',256)],'projection operands')
                unit,streams=1,array(n)
                a,w,q=[v[2] for v in ins]
                out=reserve(dest,'f32',128)
                streams[0]=words(local(a,2*n))
                streams[2]=words(local(w,32,[(n*2,8),(32,n//16),(n*16,16)],w+n*256)+local(q,1024))
                streams[4]=words(local(out,512))
            else:raise ValueError('unknown operation')
            jobs.append((unit,streams))
        check(len(jobs)<=24 and len(names)<=48,'graph too large')
    check(inputs and jobs and outputs and set(params)==used,'incomplete graph or unused parameter')
    if replica:
        base=replica*sum(size for _,size in inputs)
        offsets=[]
        for _,size in inputs:
            offsets.append(base)
            base+=size
        return schedule(inputs,jobs,outputs,offsets,replica*sum(size for _,size in outputs))
    return schedule(inputs,jobs,outputs)
