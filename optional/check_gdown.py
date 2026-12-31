"""Run the long down projection as 1024 invocations of one compiled eight-pass tile."""
from .check_segments import image
from .device_sim import plan,evaluate
from .public_cases import initial,product,xorshift64star,crc
from .fused_cases import host_float
import numpy as np

def run():
    rng=xorshift64star()
    x=initial(rng,'g128',64,2048)
    gate=product(rng,'g128',x,4096,.015)
    up=product(rng,'g128',x,4096,.006)
    observed=[]
    product(rng,'g128',host_float(gate),2048,.0035,observed)
    w,q=observed
    w=w.reshape(2048,2048)
    exe=plan(image('g128',8,True))
    y=np.empty((64,2048),'<u2')
    for col in range(0,2048,128):
        target=slice(col,col+128)
        blocks=[]
        for b in range(8):
            weight=w[target,b*256:b*256+256].tobytes()
            scales=q[target,b*4:b*4+4].T.astype('<f4').tobytes()
            blocks.append(weight+bytes(512)+scales)
        for row in range(64):
            raw=b''.join(gate[row,512*j:512*j+512].tobytes()+v for j,v in enumerate(blocks))
            y[row,target]=np.frombuffer(evaluate(exe,raw),'<u2')
        print(col+128,'columns complete',flush=True)
    values=[crc(v.tobytes()) for v in (gate,up,y)]
    print([hex(v) for v in values])
    if values!=[0xdfd20169,0xcad0b658,0x1ef0cbc5]:raise ValueError('published checksums')

if __name__=='__main__':run()
