"""Mixed BF16/FP32 arithmetic in a packed graph. Each tensor occupies whole beats."""
from .element import fp,OPS
from .projection import local,words,config
from .linesim import decode,check
from .activation import fn
from .dispatch import assemble

TYPES={'bf16':5<<26,'f32':7<<26}
SUPPORTED=('mul','add','fma','silu','sigmoid')

def patch(stream,updates):
    out=[]
    pending=dict(updates)
    for word in stream:
        op,f=decode(word)
        addr=f.get('address')
        if op=='LDI' and addr in pending:
            target=pending.pop(addr)
            word,=assemble(config(addr,target))
        out.append(word)
    check(not pending,'missing vector register')
    return out

def mixed(op,inputs,out):
    name,dtype=op.split('.')
    check(name in SUPPORTED and dtype in TYPES,'typed operation')
    n=inputs[0][1]
    check(0<n<=4096 and n%16==0,'mixed width')
    if name in ('silu','sigmoid'):
        check(len(inputs)==2 and inputs[0][0] in TYPES and inputs[1][:2]==('u8',1728),'table arguments')
        return fn(name,n,inputs[0][2],inputs[1][2],out,inputs[0][0],dtype)
    indices=OPS[name][1]
    check(len(indices)==len(inputs),'mixed operand count')
    size=n*(2 if dtype=='bf16' else 4)
    _,ports,_,_=fp(name,n)
    fields={6:size//32-1,37:TYPES[dtype]}
    for p,(kind,width,addr,num) in zip(indices,inputs):
        check(kind in TYPES and width==n,'mixed operand')
        fields[3+p]=num//32-1
        fields[31+2*p]=TYPES[kind]
        ports[p]=words(local(addr,num))
    ports[3]=patch(ports[3],fields)
    ports[4]=words(local(out,size))
    return ports

def scalar_mul(n,inputs,out):
    check(n>=8 and n<=4096 and [t[:2] for t in inputs]==[('f32',n),('f32',8)],'scale shapes')
    _,ports,_,_=fp('mul',n)
    pairs=max(8,n//2)-1
    ports[3]=patch(ports[3],{4:0,13:0x1b000000|pairs,33:15<<26,34:pairs})
    ports[0]=words(local(inputs[0][2],4*n))
    ports[1]=words(local(inputs[1][2],4))
    ports[4]=words(local(out,4*n))
    return ports

def rows8(op,inputs,target):
    """Multiply every 8-column row by a common vector, or sum each of eight rows."""
    if op=='rowmul':
        check([v[:2] for v in inputs]==[('f32',64),('f32',8)],'row product')
        _,ports,_,_=fp('mul',64)
        ports[0]=words(local(inputs[0][2],256))
        ports[1]=words(local(inputs[1][2],32,[(0,8)]))
        ports[4]=words(local(target,256))
    else:
        check([v[:2] for v in inputs]==[('f32',64)],'row sum')
        _,ports,_,_=fp('sum',64)
        ports[0]=words(local(inputs[0][2],32,[(32,8)]))
        ports[3]=patch(ports[3],{17:0,18:8,38:7,42:(1<<28)|7})
        ports[4]=words(local(target,32))
    return ports
