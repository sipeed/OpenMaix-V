"""Self-contained disjoint attention and rotation controls without model weights."""
from pathlib import Path
import argparse
import numpy as np
from .story_heads import files
from .check_attention import case
from .project_test import packed
from .device_sim import plan,evaluate

def check(root=None):
    if root:root.mkdir()
    def save(name,image,x,y):
        print(name,len(image),len(x),len(y))
        if root:
            folder=root/name
            folder.mkdir()
            for k,v in [('model.axmodel',image),('X.bin',x),('want_Y.bin',y)]:
                (folder/k).write_bytes(v)
    f=files(1)
    rot=f['rotate.axmodel']
    prog=plan(rot)
    rng=np.random.default_rng(893)
    worst=0
    for pos in range(8):
        x=rng.choice([-1.,1.],64)
        g=rng.choice([.5,1.,2.],64)
        w=rng.integers(-16,17,(128,64))/16.
        raw=np.r_[x,g,[1/64]*8,[1e-5]*8].astype('<f4').tobytes()
        raw+=packed(x,w)[128:]+packed(x,w[np.arange(128)^1])[128:]
        raw+=f['position.bin'][1024*pos:1024*(pos+1)]
        y=evaluate(prog,raw)
        result=np.frombuffer(y,'<f4')
        ref=w@(x*g)
        z=ref[:96].reshape(-1,2)
        angles=pos/10000.**(np.arange(4)/4.)
        z[:]=((z[:,0]+1j*z[:,1])*np.tile(np.exp(1j*angles),12)).view('d').reshape(-1,2)
        np.testing.assert_allclose(result,ref,rtol=0,atol=1e-5)
        np.testing.assert_array_equal(result[96:],ref[96:])
        worst=max(worst,np.max(abs(result-ref)))
        if pos==7:save('rotate',rot,raw,y)
    print('rotation max',worst)
    one=plan(f['attend1.axmodel'])
    for n in (1,2,4):
        image=files(n)[f'attend{n}.axmodel']
        prog=plan(image)
        for t in range(1,9):
            raw=y=b''
            for h in range(n):
                a,b,e=case(one,*[rng.normal(size=s).astype('<f4') for s in [(8,),(t,8),(t,8)]])
                raw+=a
                y+=b
            if evaluate(prog,raw)!=y:raise ValueError('replica mismatch')
        save('attend'+str(n),image,raw,y)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--out',type=Path)
    check(a.parse_args().out)
