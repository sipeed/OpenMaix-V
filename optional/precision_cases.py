"""Numerical validation data for the K=64 BF16 projection, without any model weights."""
import numpy as np
from pathlib import Path
from .project_test import packed,reference

def inputs():
    x=np.ones(64,'f')
    x[1::2]=255/128
    w=np.zeros((128,64),'f')
    for i in range(128):
        w[i,0]=1
        w[i,1]=(1 if i%2==0 else -1)*2.**(-10-i//8)
        w[i,[2,14,16,62][i//2%4]]=-1
    yield 'cancel',packed(x,w)
    for i in range(128):
        w[i]=0
        w[i,[0,2]]=1,-1
        w[i,1+i%32*2]=(1 if i<64 else -1)*2.**(-20-i//32%2*4)
    yield 'place',packed(x,w)
    a=np.arange(128)[:,None]
    j=np.arange(64)[None,:]
    w=(128+(a*13+j*23)%128)/128
    w*=np.where((a*29+j*47)%17<8,-1,1)
    yield 'flat',packed(x,w)
    yield 'spread',packed(x,w*2.**(-((a*5+j*11)%16)))
    rng=np.random.default_rng(101)
    yield 'fresh',packed(rng.normal(size=64),rng.normal(size=(128,64)))

if __name__=='__main__':
    import sys
    root=Path(sys.argv[1])
    root.mkdir()
    for name,data in inputs():
        folder=root/name
        folder.mkdir()
        (folder/'X.bin').write_bytes(data)
        (folder/'want_Y.bin').write_bytes(reference(data,64).tobytes())
