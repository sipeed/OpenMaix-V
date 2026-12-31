"""Synthetic checks of FP32 weight quantization, signed codes, and input binding."""
import numpy as np
from .g128_pack import run,quantize,encode,bind
from .check_stream import model
from .device_sim import plan,evaluate
from .scalar_g128 import reference
from .public_cases import bf16_bits
from .fused_cases import host_float

def verify(k):
    rng=np.random.default_rng(k)
    w=rng.normal(0,.02,(128,k)).astype('f')
    x=rng.normal(size=k).astype('f')
    w[0]=0
    w[1,::127]*=10
    errors=run(w,x)
    c,s=quantize(w)
    c0,s0=quantize(w,0)
    def cost(u,v):
        return np.linalg.norm(w.astype('d')-u*np.repeat(v,128,axis=1))
    if cost(c,s)>cost(c0,s0)+1e-6:raise ValueError('refinement')
    parts=encode(c,s)
    image=model('g128',k//512,False)
    exe=plan(image)
    for xval in (x,np.ones_like(x),np.zeros_like(x)):
        y=np.frombuffer(evaluate(exe,bind(parts,xval)),'<f4')
        a=host_float(bf16_bits(xval))
        if y[0]!=0:raise ValueError('zero row')
        rows=[0,1,7,127]
        prev=np.zeros(4,'<f4')
        for j,data in enumerate(parts):
            packed=np.frombuffer(data,'u1',32768).reshape(128,256)[rows]
            scales=np.frombuffer(data,'<f4',512,33280).reshape(4,128).T[rows]
            v=a[j*512:j*512+512]
            if j<len(parts)-1:
                prev+=reference(v,(packed,scales))[0]
            else:
                for g in range(4):
                    prev+=reference(v[g*128:g*128+128],(packed[:,g*64:g*64+64],scales[:,g:g+1]))[0]
        np.testing.assert_array_equal(y[rows],prev)
    print(k,'relative L2 vs unquantized, quantized',errors['against_original']['relative_l2'],
          errors['against_quantized']['relative_l2'])

if __name__=='__main__':
    for k in (1024,2560,9728,12288):verify(k)
    w=np.zeros((128,1024),'<f4')
    w[0]=np.tile(np.arange(-8,8),64)
    c,s=quantize(w)
    np.testing.assert_array_equal(c,w)
    np.testing.assert_array_equal(s,np.ones_like(s))
    if encode(c,s)[0][:8]!=bytes.fromhex('98badcfe10325476'):raise ValueError('nibble order')
    for bad in [w[:1],w[:,:512],w[:,1:],np.full_like(w,np.nan),w.astype('i4')]:
        try:quantize(bad)
        except ValueError:continue
        raise ValueError('accepted malformed input')
    rng=np.random.default_rng(2560)
    w=rng.normal(0,.02,(128,2560)).astype('f')
    x=rng.normal(size=2560).astype('f')
    w[0]=0
    w[1,::127]*=10
    for depth in (1,2,3,4):
        err=run(w,x,depth=depth)
        print(depth,err['bytes_read'],*[err[key]['relative_l2'] for key in ('weight','against_original','against_quantized')])
    records=[]
    for seed in range(8):
        rng=np.random.default_rng(5100+seed)
        w=rng.normal(0,.02,(128,2560)).astype('f')
        x=rng.normal(size=2560).astype('f')
        w[0]=0
        w[1,::127]*=10
        records.append([run(w,x,depth=d)['against_original']['relative_l2'] for d in (1,2,3,4)])
    print('min/median/max over eight fresh seeds')
    print(np.percentile(records,[0,50,100],axis=0))
