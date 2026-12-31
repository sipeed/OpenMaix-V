"""Quantize 128 FP32 rows, then bind a BF16 vector to a streamed device graph."""
from pathlib import Path
import numpy as np
from .public_cases import bf16_bits
from .check_stream import model
from .device_sim import evaluate,plan

def finite(a):
    a=np.asarray(a)
    if a.dtype.kind!='f' or not np.isfinite(a).all() or np.max(np.abs(a),initial=0)>2**30:
        raise ValueError('expected finite moderate floating-point inputs')
    return a.astype('<f4')

def quantize(w,steps=3):
    """Signed 4-bit codes with one positive FP32 scale per row and 128 columns."""
    if type(steps)!=int or not 0<=steps<=12:raise ValueError('iteration count')
    w=finite(w)
    if w.ndim!=2 or w.shape[0]!=128 or w.shape[1]%512 or not 1024<=w.shape[1]<=12288:
        raise ValueError('weights must be [128, 512 * passes] for 2..24 passes')
    v=w.reshape(128,-1,128).astype('d')
    s=np.maximum(v.max(2)/7,-v.min(2)/8)
    s=np.where(s<np.finfo('f').tiny,1.,s)
    for i in range(steps+1):
        q=np.rint(v/s.astype('<f4')[...,None]).clip(-8,7)
        if i<steps:
            norm=(q*q).sum(2)
            s=np.divide((q*v).sum(2),norm,out=s,where=norm>0)
    return q.astype('i1').reshape(w.shape),s.astype('<f4')

def encode(codes,scales):
    n,k=codes.shape
    if (n!=128 or k%512 or not 1024<=k<=12288 or scales.shape!=(128,k//128)
        or codes.dtype!=np.dtype('i1') or codes.min()<-8 or codes.max()>7
        or not np.isfinite(scales).all() or scales.min()<=0 or scales.dtype!=np.dtype('<f4')):
        raise ValueError('invalid g128 format')
    raw=(codes[:,::2]&15).astype('u1')|(codes[:,1::2].astype('u1')<<4)
    return tuple(raw[:,j*256:(j+1)*256].tobytes()+bytes(512)+
                 scales[:,j*4:(j+1)*4].T.tobytes() for j in range(k//512))

def bind(parts,x):
    x=finite(x)
    if (not 2<=len(parts)<=24 or x.shape!=(512*len(parts),)
        or any(type(t)!=bytes or len(t)!=35328 for t in parts)):
        raise ValueError('invalid segment size')
    a=bf16_bits(x).reshape(-1,512)
    return b''.join(v.tobytes()+p for v,p in zip(a,parts))

def metrics(y,ref):
    diff=np.linalg.norm(y.astype('d')-ref)
    norm=np.linalg.norm(ref)
    return dict(l2=float(diff),relative_l2=float(diff/norm) if norm else None)

def expand(w,x,depth):
    """Approximate W by a sum of g128 matrices, repeating x inside packed X."""
    if (type(depth)!=int or not 1<=depth<=4 or w.ndim!=2 or x.shape!=(w.shape[1],)
        or depth*w.shape[1]>12288):
        raise ValueError('expected depth 1..4 and total width <=12288')
    residual=w.astype('d')
    codes=[]
    scales=[]
    for _ in range(depth):
        c,s=quantize(residual)
        residual-=c.astype('d')*np.repeat(s,128,axis=1)
        codes.append(c)
        scales.append(s)
    return np.hstack(codes),np.hstack(scales),np.tile(x,depth)

def run(w,x,folder=None,depth=1):
    w,x=finite(w),finite(x)
    c,s,expanded=expand(w,x,depth)
    parts=encode(c,s)
    data=bind(parts,expanded)
    image=model('g128',len(parts),False)
    result=evaluate(plan(image),data)
    y=np.frombuffer(result,'<f4')
    quant=c.astype('d')*np.repeat(s,128,axis=1)
    a=(bf16_bits(expanded).astype('<u4')<<16).view('<f4')
    expected=quant@a
    error=metrics(y,expected)
    if error['l2']>1e-5*np.linalg.norm(abs(quant)@abs(a)):raise ValueError('packed product mismatch')
    if folder:
        folder.mkdir()
        for name,v in [('model.axmodel',image),('X.bin',data),('want_Y.bin',result)]:
            (folder/name).write_bytes(v)
    return dict(width=x.size,depth=depth,bytes_read=len(data),
                weight=metrics(quant.reshape(128,depth,-1).sum(1),w.astype('d')),
                against_original=metrics(y,w.astype('d')@x),against_quantized=error)

if __name__=='__main__':
    import argparse,json
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('weights',type=Path)
    p.add_argument('vector',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('--depth',type=int,choices=range(1,5),default=1)
    args=p.parse_args()
    print(json.dumps(run(np.load(args.weights,allow_pickle=False),
                         np.load(args.vector,allow_pickle=False),args.folder,args.depth),indent=2))
