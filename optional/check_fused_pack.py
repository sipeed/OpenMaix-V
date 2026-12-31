"""Independent check of every row in the fused five-layer weight layout."""
from pathlib import Path
import numpy as np
import story
from .public_cases import bf16_bits
from .nonlinear import table
from .story_fused import NAMES,source
from .graph import build

def verify(raw,folder):
    embed,blocks,norm=story.weights(story.read(raw,1056540,story.MODEL))
    file=(folder/'fused.bin').read_bytes()
    gains=[norm]
    mats=[]
    for b in blocks:
        gains.extend([b['a'][0],b['f'][0]])
        mats.extend([np.vstack([b['q'],b['k'],b['v']]),b['o'],
                     np.vstack([b['gate'],np.zeros((20,64)),b['up']]),b['down']])
    mats.append(embed)
    prefix=np.asarray(embed,'<f4').tobytes()+np.asarray(gains,'<f4').tobytes()
    if not file.startswith(prefix):raise ValueError('embedding or RMS')
    offset=len(prefix)
    for m in mats:
        m=np.asarray(m,'<f4')
        n,k=m.shape
        padded=np.pad(m,((0,-n%128),(0,-k%64)))
        for j in range(0,n,128):
            expected=bf16_bits(padded[j:j+128]).tobytes()+bytes(512)+np.ones(128,'<f4').tobytes()
            if file[offset:offset+len(expected)]!=expected:raise ValueError('weights or padding')
            offset+=len(expected)
    if offset!=len(file) or (folder/'silu.bin').read_bytes()!=table('silu')+bytes(16):
        raise ValueError('fused size or table')
    for name in NAMES:
        if (folder/(name+'.axmodel')).read_bytes()!=build(source(name)):raise ValueError(name)
    print(len(mats),'projections',offset,'weight bytes, table and five models checked')

if __name__=='__main__':
    import sys
    verify(*map(Path,sys.argv[1:]))
