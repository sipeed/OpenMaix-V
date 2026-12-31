"""Model-free integer controls and optional first-layer QKV fixture."""
from tools.projection import compile_tile
from tools.linesim import prefix,fetch,decode,check
from tools.rowsim import port
from .link_rows import container
import numpy as np
import hashlib
from pathlib import Path
import argparse

def packed(x,w):
    def bits(a):
        b=np.ascontiguousarray(a,dtype='<f4').view('<u4')
        return ((b+32767+((b>>16)&1))>>16).astype('<u2').tobytes()
    return bits(x)+bits(w)+bytes(512)+np.ones(128,'<f4').tobytes()

def unpack(data):
    return (np.frombuffer(data,dtype='<u2').astype('<u4')<<16).view('<f4')

def reference(data,k):
    a=unpack(data[:2*k])
    b=unpack(data[2*k:-1024]).reshape(128,k)
    return (b.astype('d')@a).astype('<f4')

def audit(lanes,k):
    mem={}
    io=prefix(lanes[0],(0x66000,0x68000),mem)
    eu=prefix(lanes[1],(0x68000,0x70000),mem)
    def jobs(seq,unit):
        pending={}
        for word in seq:
            op,v=decode(word)
            if op=='LDI':
                if v['eu']==0:
                    check(unit==9 and v['address']==3 and v['value']==258*k+1536,'traffic')
                    continue
                check(v['eu']==unit,'target')
                pending[v['address']]=v['value']
                if v['address']==82:
                    p=v['value'].bit_length()-1
                    start=32*pending[64+3*p]
                    size=32*(1+pending[65+3*p])
                    yield p,start,size
            elif op=='WAIT_AUTH':
                check(v['units']==1<<(unit-1),'unit mask')
            elif op=='WAIT':
                check(v['disable']==2,'wait')
            else:
                check(op in ['BARRIER','EXIT','INTERRUPT'],'unsupported instruction')
        check(sum(decode(w)[0]=='BARRIER' for w in seq)==3,'barrier count')
    transfers=[(p,port(mem,p,a,n,0x66000)) for p,a,n in jobs(io,9)]
    check([p for p,_ in transfers]==[0,2,3]*3+[1,2,3],'SDMA layout')
    for j,(offset,local,size) in enumerate([(0,0x70000,k*2),(k*2,0x71000,256*k),(258*k,0x8a000,1024),(0,0x8b000,512)]):
        src,core,dst=[v for _,v in transfers[3*j:3*j+3]]
        ext,ocm=(src,dst) if j<3 else (dst,src)
        label='X' if j<3 else 'Y'
        check(ext=={2:size-1,3:label,4:label,5:offset,10:0,11:0,12:0,13:0,14:64},'external range')
        b=size//32-1
        check(core=={2:2 if j<3 else 1,3:b if j<3 else 0,4:0 if j<3 else b,5:b},'beats')
        want={2:size-1,3:0,4:0,5:local,10:0,11:0,12:0,13:0,14:0} if j<3 else {2:511,3:0,4:local,9:0,10:0,11:0,12:0,13:0}
        check(ocm==want,'local range')
    streams={}
    for p,a,n in jobs(eu,1):
        halves=fetch(mem,a,n//4)
        fields={}
        launches=[]
        for lo,hi in zip(halves[::2],halves[1::2]):
            op,v=decode(lo|(hi<<32))
            if op in ('NOP','WAIT'):
                continue
            check(op=='LDI' and v['eu']==0,'port instruction')
            fields[v['address']]=v['value']
            if v['address']==0:
                launches.append(fields.copy())
        streams[p]=launches
    check({p:len(v) for p,v in streams.items()}=={0:1,2:2,3:3,4:1},'launches')
    weight,params=streams[2]
    for desc,base,size in [(streams[0][0],0x70000,2*k),(params,0x8a000,1024),(streams[4][0],0x8b000,512)]:
        check(desc[4]==base and desc[2]+1==size and not any(desc[i] for i in [3,9,10,11,12,13]),'flat view')
    spans=[weight[4]+a*weight[5]+b*weight[6]+c*weight[7] for c in range(weight[11]+1)
           for b in range(weight[10]+1) for a in range(weight[9]+1)]
    check(weight[13]==64 and weight[2]==31 and weight[12]==weight[3]==0 and
          sorted(spans)==list(range(0x71000,0x71000+256*k,32)),'weight coverage')
    load,scale,calc=streams[3]
    check(load[6]+1==len(spans) and scale[6]==31 and calc[21]+1==k//16 and calc[23]==15,'array sizes')
    check(load[4]&8191==k//16-1 and load[4]>>13&15==15 and calc[16]==0x06360000,'wide mode')

def save(root,name,x,w):
    p=root/name
    p.mkdir()
    data=packed(x,w)
    y=reference(data,len(x))
    (p/'X.bin').write_bytes(data)
    (p/'want_Y.bin').write_bytes(y.tobytes())
    print(name,len(data),y[:5],float(np.max(abs(y-x@w.T))))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--decode',type=Path)
    args=parser.parse_args()
    for k in (64,128,192,256,320,384):
        audit(compile_tile(k),k)
    image=container([compile_tile(64)],[1,4384],[1,128])
    root=args.folder
    root.mkdir()
    (root/'project.axmodel').write_bytes(image)
    print(len(image),hashlib.md5(image).hexdigest())
    a=np.arange(1,65,dtype='<f4')
    w=np.tile(np.eye(64,dtype='<f4'),(2,1))
    w[64:]=w[64:][::-1]
    save(root,'identity',a,w)
    rng=np.random.default_rng(1231)
    save(root,'dense',rng.integers(1,8,64).astype('f'),rng.integers(1,10,(128,64)).astype('f'))
    if args.decode:
        import onnx
        arrays={z.name:onnx.numpy_helper.to_array(z) for z in onnx.load(args.decode/'decode8.onnx').graph.initializer}
        x=np.fromfile(args.decode/'0_in_X.f32le','<f4')
        x=x/np.sqrt(np.mean(x*x)+arrays['c0'])*arrays['c3']
        save(root,'qkv',x,np.concatenate([arrays[t].T for t in ('c4','c8','c13')]))
