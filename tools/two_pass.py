"""A K1024 product using two K512 jobs, with external parameters packed by pass."""
from .lowbit import ports,sizes
from .projection import local,words,config
from .graphc import schedule
from .mixed import patch
from .weight_lut import decode

def compile_pair(kind):
    if kind not in ('fp4','g128'):raise ValueError('two-pass mode')
    mode=kind
    lut=None
    if mode=='g128':
        lut=bytes(next(i for i in range(256) if decode(i)==(v if v<8 else v-16)) for v in range(16))
    n,w,q,out=sizes(mode,512)
    inputs=[]
    jobs=[]
    scratch=0x88000
    result=scratch+4096
    for j in range(2):
        a=0x70000+j*0xa000
        b=a+n
        c=b+w
        inputs.extend([(a,n),(b,w),(c,q)])
        target=result if j else scratch
        steps=ports(mode,512,lut,(a,b,c,target))
        if j==0:
            steps[3]=patch(steps[3],{18:(1<<28)|(1<<22),23:127})
            steps[4]=words(local(target,4096))
        else:
            steps[1]=words(local(scratch,4096))
            steps[3]=words([config(22,127)])+tuple(patch(steps[3],{18:1<<23,3:7}))
        jobs.append((1,steps))
    return schedule(inputs,jobs,[(result,out)])

def compile_segments(kind,count,bf16=False,*,stream=False,replica=0,shared_x=False,tiles=1,residual=False,double_buf=False,separate_w=False):
    """Each tile produces 128 rows and starts a fresh sum."""
    if type(tiles)!=int or not 1<=tiles<=8 or (tiles>1 and (not shared_x or type(count)!=int or tiles*count>40)):raise ValueError("tile count")
    if residual and (not shared_x or (count,tiles) not in ((8,2),(8,3),(8,5),(19,1),(19,2))):raise ValueError("residual shape")
    if shared_x and (not stream or kind!='fp4' or bf16):raise ValueError('shared X mode')
    if double_buf and not shared_x:raise ValueError('double buffer requires shared X mode')
    if separate_w and not (shared_x and double_buf):raise ValueError('separate_w requires shared_x and double_buf')
    if type(replica)!=int or not 0<=replica<4 or (replica and not stream):raise ValueError('replica')
    if kind not in ('g128','fp4') or type(count)!=int or not 2<=count<=(24 if stream else 8):
        raise ValueError('segment count')
    mode=kind
    lut=None
    if mode=='g128':
        lut=bytes(next(i for i in range(256) if decode(i)==(v if v<8 else v-16)) for v in range(16))
    n,w,q,_=sizes(mode,512)
    inputs=[]
    jobs=[]
    scratch,result=0xc0000,0xc1000
    x_base=0x88000 if double_buf else 0x80000
    slots=(0x70000,0x7a000) if double_buf else (0x70000,0x70000)
    for repeat in range(count*tiles):
        tile,i=divmod(repeat,count)
        a=0x70000 if stream else 0x70000+i*0xa000
        b=a+n
        if shared_x:a,b=x_base+i*n,slots[repeat&1]
        c=b+w
        inputs.append((a,n+w+q))
        final=i==count-1
        steps=ports(mode,512,lut,(a,b,c,result+512*tile if final else scratch),final and bf16)
        if final:
            steps[1]=words(local(scratch,4096))
            steps[3]=words([config(22,127)])+tuple(patch(steps[3],{18:1<<23,3:7}))
        else:
            steps[3]=patch(steps[3],{18:(1<<28)|((1<<22) if i==0 else 0),23:127})
            steps[4]=patch(words(local(scratch,4096)),{13:11 if i else 0})
        jobs.append((1,steps))
    if stream:
        if residual and (not shared_x or bf16):raise ValueError('residual mode')
        return streamed(jobs,n+w+q,result,256 if bf16 else 512*tiles,replica,shared_x,tiles,residual,double_buf,separate_w)
    return schedule(inputs,jobs,[(result,256 if bf16 else 512)])

def streamed(jobs,width,result,out,replica,shared_x=False,tiles=1,residual=False,double_buf=False,separate_w=False):
    """Serialize X loads and CONV in one scratch slot, or overlap SDMA/CONV across two slots."""
    import struct
    from .graphc import emit
    from .rows import transfer
    xbytes=1024*(len(jobs)//tiles)
    size=len(jobs)*width-(tiles-1)*xbytes
    io=[(None,[config(3,size+out+(out if residual else 0))])]
    x_ptr=0 if separate_w else None
    w_ptr=2 if separate_w else None
    r_ptr=4 if (separate_w and residual) else None
    y_ptr=(6 if residual else 4) if separate_w else None
    if shared_x:
        io.append((9,transfer(True,0,0x88000 if double_buf else 0x80000,xbytes,ptr=x_ptr)))
        width-=1024
    compute=[]
    barrier=(None,['BARRIER'])
    if double_buf:
        slots=(0x70000,0x7a000)
        def woff(idx):return (0 if separate_w else xbytes)+replica*len(jobs)*width+idx*width
        io.extend([(9,transfer(True,woff(0),slots[0],width,ptr=w_ptr)),barrier])
        compute.append(barrier)
        for i,job in enumerate(jobs):
            if i+1<len(jobs):
                io.extend([(9,transfer(True,woff(i+1),slots[(i+1)&1],width,ptr=w_ptr)),barrier])
            elif residual:
                offset=replica*out if separate_w else xbytes+4*len(jobs)*width+replica*out
                io.extend([(9,transfer(True,offset,0xb8000,out,ptr=r_ptr)),barrier])
            else:
                io.append(barrier)
            compute.extend([job,barrier])
        if residual:
            from .element import fp
            n=out//4
            unit,streams,_,_=fp('add',n)
            base,total=0xb8000,0xb9000
            for port,addr in zip((0,2),(result,base)):streams[port]=words(local(addr,out))
            streams[4]=words(local(total,out))
            io.append(barrier)
            compute.extend([(unit,streams),barrier])
            result=total
    else:
        for i,job in enumerate(jobs):
            offset=(xbytes+replica*len(jobs)*width if shared_x else replica*size)+i*width
            io.extend([(9,transfer(True,offset,0x70000,width)),barrier,barrier])
            compute.extend([barrier,job,barrier])
        if residual:
            # After the last product: load this core's own rows of the residual and add them to the rows it has just
            # produced, FP32, one rounding, as the separate add graph does. The residual of all cores follows the weights.
            from .element import fp
            n=out//4
            unit,streams,_,_=fp('add',n)
            base,total=0xb8000,0xb9000
            for port,addr in zip((0,2),(result,base)):streams[port]=words(local(addr,out))
            streams[4]=words(local(total,out))
            offset=xbytes+4*len(jobs)*width+replica*out
            io.extend([(9,transfer(True,offset,base,out)),barrier,barrier])
            compute.extend([barrier,(unit,streams),barrier])
            result=total
    io.extend([(9,transfer(False,replica*out,result,out,ptr=y_ptr)),(None,['BARRIER','INTERRUPT','EXIT'])])
    compute.append((None,['BARRIER','EXIT']))
    image=bytearray()
    lanes=[emit(io,0x800,image,reuse=True),emit(compute,0xbc00,image,reuse=True)]
    image.extend(bytes(-len(image)%32))
    return lanes,struct.unpack('<%dQ'%(len(image)//8),image),size,out
