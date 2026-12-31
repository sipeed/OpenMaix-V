"""Row-major E4M3FN values with an E8M0 scale for each block of 32."""
import numpy as np
from tools.weight_lut import decode
from .story_long import nearest,GRID

def pack(x):
    x=np.asarray(x,dtype='d')
    if x.ndim!=2 or min(x.shape)<1 or not np.isfinite(x).all():raise ValueError('finite matrix')
    z=np.pad(x,((0,0),(0,-x.shape[1]%32))).reshape(x.shape[0],-1,32)
    a=np.max(abs(z),axis=2)
    # Align the largest binary exponent with the largest E4M3FN exponent.
    e=np.where(a==0,0,np.frexp(a)[1]-1-8)
    if np.any(abs(e)>127):raise ValueError('scale outside E8M0 range')
    c=nearest(np.ldexp(abs(z),-e[:,:,None]),GRID)
    return (c+128*np.signbit(z)).astype('u1'),(e+127).astype('u1')

def unpack(c,s,width):
    if c.dtype!=np.uint8 or s.dtype!=np.uint8 or s.ndim!=2 or c.shape!=s.shape+(32,):raise ValueError('layout')
    if np.any(s==255) or np.any((c&127)==127) or (width+31)//32!=s.shape[1] or width<=0:raise ValueError('format')
    vals=np.array([decode(i) for i in range(256)])[c]
    return np.ldexp(vals,s.astype('i2')[:,:,None]-127).reshape(len(s),-1)[:,:width]

def trial(model,out):
    import story,json
    from .story_long import model as load_model,rollout,quality
    from .public_cases import bf16_bits
    raw=story.read(model,1056540,story.MODEL)
    ref=load_model(raw,'original')
    sizes=[0,0,0,0]
    def quant(a):
        c,s=pack(a)
        b=unpack(c,s,a.shape[1])
        if not np.array_equal(b,(bf16_bits(b).astype('<u4')<<16).view('<f4')):raise ValueError('BF16 expansion')
        sizes[0]+=a.size
        sizes[1]+=c.size
        sizes[2]+=s.size
        sizes[3]+=int(np.count_nonzero(abs(a)>np.repeat(np.ldexp(448.,s.astype('i2')-127),32,1)[:,:a.shape[1]]))
        return b
    mx=quant(ref[0]),[{k:v if k in ('a','f') else quant(v) for k,v in layer.items()} for layer in ref[1]],ref[2]
    stats=dict(elements=sizes[0],padded_codes=sizes[1],scales=sizes[2],above_grid=sizes[3],runs={})
    for prefix in ([1],[1,291],[1,338],[1,385]):
        ids,base,_=rollout(ref,prefix,512)
        _,y,_=rollout(mx,prefix,512,ids)
        _,free,_=rollout(mx,prefix,512)
        r=quality(base,y,len(prefix)-1)
        r['free_first']=quality(base,free,len(prefix)-1)['first_mismatch']
        stats['runs'][str(prefix[-1])]=r
    with out.open('x') as f:json.dump(stats,f,indent=2,allow_nan=False)
    print(json.dumps(stats))

if __name__=='__main__':
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    trial(a.model,a.out)
