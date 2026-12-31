"""Optional accelerated loopback for the canonical four-core projections."""
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from optional.device_backend import DeviceProgram
from optional.device_sim import parse
from optional.stream_cores import build
from optional.g128_cpu import Batch
from optional.shared_x import build as shared
import numpy as np

class Linear(DeviceProgram):
    def __init__(self,data,n,kind,tiles=1,residual=False):
        self.tiles=tiles
        self.residual=residual
        super().__init__(data)
        self.n=n
        self.kind=kind
        lib=Path(os.environ['OPENMAIX_Q4_LIB'])
        threads=int(os.environ.get('OPENMAIX_THREADS','4'))
        if kind=='g128':self.op=Batch(lib,threads)
        else:
            from optional.qwen_fp4 import FP4
            self.op=FP4(None,lib,threads).matrix

    def run(self,feeds):
        if set(feeds)!={'X'}:raise ValueError('inputs')
        raw=np.frombuffer(feeds['X'],'u1')
        if self.kind=='shared' and self.residual:
            cut=len(raw)-2048*self.tiles
            extra=raw[cut:].view('<f4')
            raw=raw[:cut]
        if self.kind=='shared':
            start=self.n*1024
            body=raw[start:].reshape(4*self.tiles,self.n,37376)
            if body[:,:,32768:33280].any():raise ValueError('zero bias required')
            x=raw[:start].view('<u2').reshape(1,-1)
            w=body[:,:,:32768].reshape(4*self.tiles,self.n,128,256).transpose(0,2,1,3).copy().reshape(512*self.tiles,-1)
            s=body[:,:,33280:].reshape(4*self.tiles,self.n,16,128,2).transpose(0,3,1,2,4).copy().reshape(512*self.tiles,-1)
            y=self.op(x,w,s)
            if self.residual:y=y+extra
            return {'Y':y.astype('<f4').tobytes()}
        b=raw.reshape(4,self.n,36352 if self.kind=='g128' else 38400)
        if b[:,:,33792:34304].any() or not (b[:,:,:1024]==b[:1,:,:1024]).all():
            raise ValueError('zero bias and replicated activations expected')
        x=b[0,:,:1024].copy().view('<u2').reshape(1,-1)
        w=b[:,:,1024:33792].reshape(4,self.n,128,256).transpose(0,2,1,3).copy().reshape(512,-1)
        if self.kind=='g128':
            s=b[:,:,34304:].copy().view('<f4').reshape(4,-1,128).transpose(0,2,1).copy().reshape(512,-1)
        else:
            s=b[:,:,34304:].reshape(4,self.n,16,128,2).transpose(0,3,1,2,4).copy().reshape(512,-1)
        return {'Y':self.op(x,w,s).tobytes()}

def load(data):
    _,size,m,_,cores=parse(data)
    tiles,extra=divmod(m,2048)
    n,rem=divmod(size,1024+149504*tiles)
    if (not extra and 1<=tiles<=8 and not rem and cores==4 and n in (5,8,19)
            and n*tiles<=40 and (data==shared(n,tiles) or data==shared(n,tiles,double_buf=True))):
        return Linear(data,n,'shared',tiles)
    n,rem=divmod(size-2048*tiles,1024+149504*tiles) if tiles else (0,1)
    if (not extra and 1<=tiles<=8 and not rem and cores==4 and n in (8,19)
            and n*tiles<=40 and (data==shared(n,tiles,True) or data==shared(n,tiles,True,double_buf=True))):
        return Linear(data,n,'shared',tiles,True)
    for kind,block in (('g128',36352),('fp4',38400)):
        n=size//(4*block)
        if cores==4 and n in (5,8,19) and data==build(kind,n,4):
            return Linear(data,n,kind)
    return DeviceProgram(data)
