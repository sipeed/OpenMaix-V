"""Host-only checks of gated and expert graphs. No external runtime or model."""
from .fused_cases import host_float
from .public_cases import initial,product,xorshift64star,bf16_bits,uniform,crc,np
from .wide_reference import dense,report
from .nonlinear import table,outside,apply
LUT=table('silu')
EDGE=outside('silu')

def rounded(x):
    return host_float(bf16_bits(x))

def gated(x):
    left,right=np.hsplit(x,2)
    return rounded(rounded(apply(left,LUT,EDGE))*right)

def gate_test():
    rng=xorshift64star()
    x=initial(rng,'fp4',12,2048)
    z=host_float(product(rng,'fp4',x,1024,None))
    return [bf16_bits(gated(z))]

def experts(cores,num):
    rng=xorshift64star()
    x=initial(rng,'fp4',1,2048)
    scales=uniform(rng,num*32,-256,257).reshape(num,2,16)[:,:,0]/128
    parts=np.zeros((cores,2048),dtype='f')
    reference=np.zeros((cores,2048),dtype="d")
    for i,(gain,out) in enumerate(scales):
        first,last=[],[]
        a=host_float(product(rng,'fp4',x,1024,None,first,paired=True))
        h=gated(rounded(gain*a))
        y=host_float(product(rng,'fp4',h,2048,None,last,paired=True))
        g,u=np.hsplit(gain*dense(x,first,'fp4'),2)
        z=g*u*np.exp(-np.logaddexp(0,-g))
        reference[i%cores]+=out*dense(z,last,'fp4')[0]
        parts[i%cores]=rounded(parts[i%cores]+y*out)
    s=parts[0]
    for v in parts[1:]:s=rounded(s+v)
    report('expert total',s,reference.sum(axis=0))
    if cores>1:report('expert parts',parts,reference)
    return [bf16_bits(s)]+([bf16_bits(parts)] if cores>1 else [])

if __name__=='__main__':
    for name,fn,expected in [('gate',gate_test,[0xb6948cb5]),('expert3',lambda:experts(1,3),[0x64ff6113]),('expert9',lambda:experts(4,9),[0xc890101d,0x644b1e9f])]:
        result=[crc(a.tobytes()) for a in fn()]
        print(name,list(map(hex,result)),'matches published board',result==expected,flush=True)
        if name=='gate' and result!=expected:raise ValueError('gate')
        if name=='expert3' and result!=expected:raise ValueError('expert3 regression')
        if name=='expert9' and result!=expected:raise ValueError('expert9 regression')
