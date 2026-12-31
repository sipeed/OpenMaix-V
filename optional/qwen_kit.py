"""Build a local kit with private quantized weights. Never upload the kit."""
from pathlib import Path
import argparse
import hashlib
from .qwen_audit import PROMPT
from .qwen_source import Weights
from .qwen_source import digest
import numpy as np

MATRICES=['self_attn.'+key+'_proj' for key in 'qkvo']+['mlp.'+key+'_proj' for key in ['gate','up','down']]
GAINS=['input_layernorm','self_attn.q_norm','self_attn.k_norm','post_attention_layernorm']

def entries():
    yield 'model.embed_tokens.weight'
    yield 'model.norm.weight'
    for i in range(36):
        for suffix in GAINS+MATRICES:yield f'model.layers.{i}.{suffix}.weight'

def generate(weights,dest,library,threads,kind='g128',shared_x=False,multi=False,joined=False,packed_heads=False,*,source=None,prompt=None):
    from .qwen_ops import FLOW,replicate,lut
    from .fraction import table
    from .stream_cores import build
    from .qwen_g128 import Q4
    from .device_sim import plan
    if packed_heads:
        if joined:raise ValueError("incompatible attention modes")
        multi=True
    if multi:shared_x=True
    if shared_x and kind=='g128':raise ValueError('shared X requires FP4')
    w=Weights(weights) if source is None else source
    if kind in ('fp4','mx4'):
        from .qwen_fp4 import FP4
        quant=FP4(w,library,threads,mx=kind=="mx4")
    elif kind=='g128':quant=Q4(w,library,threads)
    else:raise ValueError('format')
    offsets=[]
    dest.mkdir(mode=0o700)
    with (dest/'weights.bin').open('xb') as f:
        for name in entries():
            tensor=w.bits(name)
            offsets.append(f'{f.tell()} {tensor.size}')
            if tensor.ndim==1:tensor.tofile(f)
            else:
                c,q=quant.packed(name)
                c.tofile(f)
                if kind=='mx4':
                    if not np.array_equal(q[:,::2],q[:,1::2]) or np.any(q%8):raise ValueError('invalid MX scales')
                    q=(q[:,::2]//8+112).astype('u1')
                q.tofile(f)
                quant.data.clear()
        if len(offsets)!=len(w.names) or f.tell()!=(2262920192 if kind=='fp4' else 2137224192):raise ValueError('weight size')
    def save(path,raw):
        with (dest/path).open('xb') as f:f.write(raw)
    save('format.txt',(kind+'\n').encode())
    save('offsets.txt',('\n'.join(offsets)+'\n').encode())
    save('prompt.i32',np.array(PROMPT if prompt is None else prompt,'<i4').tobytes())
    pos=np.arange(128)[:,None]*getattr(w,"rope_theta",1e6)**(-np.arange(64)[None,:]/64)
    c,s=np.cos(pos),np.sin(pos)
    save('position.f32',np.hstack([c,c,-s,s]).astype('<f4').tobytes())
    save('silu.bin',lut())
    save('exp2.bin',table('exp2')+bytes(16))
    images={f'linear{k}':build('fp4' if kind=='mx4' else kind,k//512,4) for k in (2560,4096,9728)}
    if shared_x:
        from .shared_x import build as packed
        images={f'linear{k}':packed(k//512) for k in (2560,4096,9728)}
        if multi:
            for k,t in [(5,2),(5,3),(5,4),(8,2),(8,3)]:
                images[f'linear{k*512}x{t}']=packed(k,t)
    for key in ['headrot' ,'score128','value128']:
        images[key]=replicate((FLOW/(key+'.omk')).read_text(),4)
    if joined:images["attend128s"]=replicate((FLOW/"attend128s.omk").read_text(),4)
    if packed_heads:
        from .packed_heads import graphs
        images.update(graphs())
    images['rms']=replicate((FLOW/'rms.omk').read_text(),1,['N=2560'])
    images['add']=replicate('input X f32 2560\ninput B f32 2560\nadd Y X B\nreturn Y',1)
    for n in (4096,1536):
        images[f'gate{n}']=replicate('input X f32 $N\ninput U f32 $N\ninput T u8 1728\nsilu S X T\nmul Y S U\nreturn Y',1,[f'N={n}'])
    for key,blob in images.items():
        prog=plan(blob)
        save(key+'.axmodel',blob)
        print(key,len(blob),hashlib.md5(blob).hexdigest()[:8])
    save('SHA256SUMS',''.join(f'{digest(p)}  {p.name}\n' for p in sorted(dest.iterdir())).encode())

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('library',type=Path)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--kind',choices=['g128','fp4','mx4'],default='g128')
    p.add_argument('--shared-x',action='store_true')
    p.add_argument('--multi',action='store_true')
    p.add_argument("--joined",action="store_true")
    p.add_argument("--packed-heads",action="store_true")
    args=p.parse_args()
    generate(args.model,args.dest,args.library,args.threads,args.kind,args.shared_x,args.multi,args.joined,args.packed_heads)
