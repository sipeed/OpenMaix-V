"""Read one word from a loaded tile before selecting vector work."""
from .element import fp
from .projection import local,words
from .graphc import schedule
from .linesim import decode,check

def vector(name,inputs,target):
    _,streams,_,_=fp(name,16)
    for p,addr in zip((0,1,2) if name=='fma' else (0,2),inputs):
        streams[p]=words(local(addr,64))
    streams[4]=words(local(target,64))
    return 5,streams

def lower(name):
    if name not in ('branch','loop'):raise ValueError(name)
    flag,x,b,c,out,tmp=[0x70000+256*i for i in range(6)]
    inputs=[(flag,32),(x,64),(b,64),(c,64)]
    jobs=[(None,['ADD target=12 immediate=0',f'LDM base=0 reg=13 offset_words={flag//4}'])]
    if name=='branch':
        jobs.extend([(None,['BRANCH_Z reg=13 offset=@plus']),
            vector('fma',[b,c,x],out),(None,['JUMP reg=12 offset=@done','plus:']),
            vector('add',[x,b],out),(None,['done:'])])
    else:
        jobs.extend([vector('add',[x,c],out),
            (None,['ADD target=14 immediate=400','again: BRANCH_Z reg=13 offset=@done',
                   'BRANCH_Z reg=14 offset=@done']),
            vector('add',[out,b],tmp),vector('add',[tmp,c],out),
            (None,['ADD mode=1 target=13 immediate=4294967295',
                   'ADD mode=1 target=14 immediate=4294967295',
                   'JUMP reg=12 offset=@again','done:'])])
    return schedule(inputs,jobs,[(out,64)])

def expand(body,value):
    """Walk a bounded data-dependent path. Only one local control word is visible."""
    reg={}
    pc=0
    result=[]
    for _ in range(20000):
        if pc==len(body):return result
        check(0<=pc<len(body),'path bounds')
        w=body[pc]
        op,f=decode(w)
        nxt=pc+1
        if op=='LDM':
            check(f==dict(base=0,reg=13,offset_words=0x70000//4,count_minus_one=0,start=0,selector=0),'control input')
            reg[13]=value
        elif op=='ADD':
            r=f['target']
            check(r in (12,13,14) and f['mode']<=1 and not f['source'],'control register')
            reg[r]=((reg[r] if f['mode'] else 0)+f['immediate'])&0xffffffff
        elif op=='BRANCH_Z':
            check(f['reg'] in (13,14) and f['offset']>0,'zero test')
            if reg[f['reg']]==0:nxt=pc+f['offset']
        elif op=='JUMP':
            check(f['reg']==12 and reg[12]==0 and not f['mode'] and f['offset']>0,'relative jump')
            nxt=pc+(1 if f['forward'] else -1)*f['offset']
        else:result.append(w)
        pc=nxt
    raise ValueError('path exceeds dispatcher budget')

def shift(core,cores):
    """Compute one row from shared X. In two-core mode, read the opposite row."""
    from .mixed import mixed
    from .projection import array
    check(cores in (1,2) and 0<=core<cores,'conditional core')
    active=core==cores-1
    flag=0x70000
    x,one,source,temp,out=range(0x70400,0x71800,1024)
    weights=[0x72000,0x83000]
    inputs=[(flag,32),(x,1024),(one,1024)]
    offsets=[0,32+(cores-core-1)*1024,32+cores*1024]
    def convert(src,dtype,dest,output):
        n=512 if dtype=='bf16' else 1024
        return 5,mixed('mul.'+output,[(dtype,256,src,n),('f32',256,one,1024)],dest)
    jobs=[convert(x,'f32',source,'bf16')]
    if active:
        jobs.append((None,['ADD target=12 immediate=0',f'LDM base=0 reg=13 offset_words={flag//4}',
            'BRANCH_Z reg=13 offset=@done','ADD target=14 immediate=32','again: BRANCH_Z reg=14 offset=@done']))
        for i,w in enumerate(weights):
            inputs.append((w,66560))
            offsets.append(32+(cores+1)*1024+66560*i)
            p=array(256)
            p[0]=words(local(source,512))
            p[2]=words(local(w,32,[(512,8),(32,16),(4096,16)],w+65536)+local(w+65536,1024))
            p[4]=words(local(temp+512*i,512))
            jobs.append((1,p))
        jobs.extend([convert(temp,'f32',source,'bf16'),
            (None,['ADD mode=1 target=14 immediate=4294967295','JUMP reg=12 offset=@again','done:'])])
    jobs.append(convert(source,'bf16',out,'f32'))
    return schedule(inputs,jobs,[(out,1024)],offsets,core*1024)
