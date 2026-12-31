"""Finite, exactly representable small residuals, for arithmetic validation."""
from .project_test import packed,reference
import numpy as np
from pathlib import Path

def cases():
    r=np.arange(128)
    for which in ('near','far','single','fraction','mixed','swap'):
        x=np.ones(64)
        w=np.zeros((128,64))
        s=2.**(r//16-4)
        w[:,0]=s
        w[:,2]=-s
        j=17 if which=='far' else 1
        w[:,j]=s*2.**(-12-r%16)
        if which=='single':w[:,[0,2]]=0
        if which=='fraction':w[:,j]=s*(128+r%16)/128*2.**(-13)
        if which=='mixed':
            x[0]=x[2]=1.875
            w[:,0]*=1.75
            w[:,2]*=1.75
            x[1]=1.75
        if which=='swap':
            x[1]=2.**-18
            w[:,1]*=2.**18
        yield which,packed(x,w)

if __name__=='__main__':
    import sys
    root=Path(sys.argv[1])
    root.mkdir()
    for name,raw in cases():
        d=root/name
        d.mkdir()
        (d/'X.bin').write_bytes(raw)
        (d/'want_Y.bin').write_bytes(reference(raw,64).tobytes())
