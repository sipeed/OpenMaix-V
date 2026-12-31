"""Four-core FP4 down projection for one or four experts, K=512."""
from tools.lowbit import ports
from tools.two_pass import streamed
from .link_rows import container

def down(n):
    if type(n)!=int or n not in (1,4):raise ValueError('expert count')
    cores=[]
    data=[]
    for core in range(4):
        jobs=[]
        for i in range(4*n):
            addresses=(0x80000+1024*(i//4),0x70000,0x78000,0xb0000+i*512)
            jobs.append((1,ports('fp4',512,None,addresses)))
        lanes,image,_,_=streamed(jobs,38400,0xb0000,2048*n,core,True,4)
        cores.append(lanes)
        data.append(image)
    return container(cores,[1,n*(1024+16*37376)//4],[1,2048*n],per_core=data)

def synthetic(n,out):
    from .low_precision import case
    from .device_sim import evaluate,plan
    from .device_backend import DeviceProgram
    m=down(n)
    vectors=[]
    constants=[]
    expected=[]
    for core in range(4):
        for expert in range(n):
            for tile in range(4):
                ref,raw,_=case('fp4',512,2026+16*core+4*expert+tile)
                if not core and not tile:vectors.append(raw[:1024])
                constants.append(raw[1024:])
                expected.append(evaluate(plan(ref),vectors[expert]+constants[-1]))
    data=b''.join(vectors+constants)
    y=DeviceProgram(m).run({'X':data})['Y']
    if y!=b''.join(expected):raise ValueError('independent projections')
    print(n,len(m),len(data),len(y))
    if out:
        root=out/f'down{n}'
        root.mkdir()
        for name,buf in [('model.axmodel',m),('X.bin',data),('want_Y.bin',y)]:
            (root/name).write_bytes(buf)

if __name__=='__main__':
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.out:a.out.mkdir()
    for n in [1,4]:synthetic(n,a.out)
