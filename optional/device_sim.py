"""Execute our projection containers on a private CPU memory image."""
from pathlib import Path
import struct
import numpy as np
import onnx
from flatbuffers.table import Table
from tools.linesim import decode,fetch,prefix,check
from tools.rowsim import port

def parse(blob,index=0):
    check(len(blob)<=77824,'model size')
    model=onnx.load_model_from_string(blob)
    g=model.graph
    check(len(g.initializer)==len(g.node)==len(g.input)==len(g.output)==1 and
          g.name=='ax-model' and g.node[0].op_type=='neu mode' and model.producer_name=='OpenMaix','container')
    d=g.initializer[0].raw_data
    def field(t,i):
        o=t.Offset(4+2*i)
        check(o,'missing field')
        return o
    def child(t,i):
        return Table(d,t.Indirect(t.Pos+field(t,i)))
    def vec(t,i,n):
        o=field(t,i)
        check(t.VectorLen(o)==n,'vector count')
        return [Table(d,t.Indirect(t.Vector(o)+j*4)) for j in range(n)]
    def word(t,i):
        return struct.unpack_from('<I',d,t.Pos+field(t,i))[0]
    root=Table(d,struct.unpack_from('<I',d)[0])
    count=root.VectorLen(field(root,7))
    check(count in (1,2,4) and 0<=index<count,'core count')
    core=vec(root,7,count)[index]
    ptr=vec(core,2,4 if count==1 else 5)
    for j,(t,name) in enumerate(zip(ptr,[b'X',b'X_offset',b'Y',b'Y_offset'])):
        check(t.String(t.Pos+field(t,0))==name and word(t,1)==j,'argument table')
    code=child(core,0)
    o=field(code,1)
    pos=code.Vector(o)
    size=code.VectorLen(o)*8
    lanes=[]
    end=word(vec(code,0,2)[0],2)
    section=d[pos:pos+end]
    check(end%32==0 and end<size,"section bounds")
    for j,entry in enumerate(vec(code,0,2)):
        check(d[entry.Pos+field(entry,0)]==j,'lane id')
        n,base=word(entry,1),word(entry,2)
        check(n%8==0 and 0<n<=32768 and base==end and base+n<=size,'code span')
        lanes.append(struct.unpack_from(f'<{n//8}Q',d,pos+base))
        end+=n
    check(end==size,'trailing data')
    shapes=[[dim.dim_value for dim in v.type.tensor_type.shape.dim] for v in [g.input[0],g.output[0]]]
    check(len(shapes[1])==2 and shapes[1][0]==1 and 0<shapes[1][1]<=16384 and len(shapes[0])==2 and shapes[0][0]==1,'model shapes')
    return lanes,shapes[0][1]*4,shapes[1][1]*4,section,count

def launch(group,unit,mem,ptr_map=None):
    registers={}
    jobs=[]
    queues={}
    for word in group:
        op,f=decode(word)
        if op=='WAIT_AUTH':
            check(f['units']==1<<(unit-1) and not queues,'unit mask')
            registers={}
        elif op=='WAIT':
            check(f['disable']==2 and queues,'unit wait')
            jobs.append(queues)
            queues={}
        elif op=='LDI' and f['eu']==unit:
            addr,v=f['address'],f['value']
            registers[addr]=v
            if addr==82:
                check(v in [1,2,4,8,16] and registers.get(0)==0,'queue launch')
                p=v.bit_length()-1
                a=64+3*p
                start=registers[a]*32
                size=(registers[a+1]+1)*32
                check(p not in queues and 32<=size<=512 and 0x800<=start<=0x70000-size,'FIFO')
                if unit==9:
                    queues[p]=port(mem,p,start,size,0x800,ptr_map=ptr_map)
                else:
                    halves=fetch(mem,start,size//4)
                    queues[p]=events([lo|(hi<<32) for lo,hi in zip(halves[::2],halves[1::2])])
        else:
            raise ValueError('unsupported dispatch')
    check(not queues,'missing wait')
    return jobs

def events(seq):
    regs={}
    result=[]
    gprs={}
    for w in seq:
        op,f=decode(w)
        if op=='NOP': continue
        if op=='WAIT':
            check(f['disable']==0,'wait mask')
        elif op=='ADD' and f['mode']==0:
            gprs[f['target']]=f['immediate']
        elif op=='MV' and not f['count_minus_one'] and f['mask']==0xffffffff and f['eu']==0:
            regs[f['address']]=gprs[f['reg']]
        else:
            check(op=='LDI' and f['eu']==0,'port operation')
            regs[f['address']]=f['value']
            if not f['address']:
                result.append(regs.copy())
    return result

def plan(blob):
    first=parse(blob)
    size,out_size,count=first[1],first[2],first[4]
    if count==1:
        return single(first)
    cores=[single(first)]+[single(parse(blob,i)) for i in range(1,count)]
    offset=0
    for core in cores:
        for job in (core[3] if not core[4] else [core[3]]):
            check(job[3][5]==offset,'missing or overlapping output')
            offset+=job[3][2]+1
    check(offset==out_size,'incomplete outputs')
    return dict(cores=cores,size=size)

class Iterations(list):
    """Scheduled stages in a bounded loop."""

def single(parsed):
    lanes,size,out_size,section,count=parsed
    mem={}
    def split(lane,region,ending):
        if section:
            from tools.idma import load
            body=load(lane,section,int(region[0]==0x68000),mem)
        else:
            body=prefix(lane,region,mem)
        groups=[[]]
        for w in body:
            if decode(w)[0]=='BARRIER':
                groups.append([])
            else:groups[-1].append(w)
        check(4<=len(groups)<=84 and [decode(w)[0] for w in groups[-1]]==ending,'synchronization')
        return groups[:-1]
    io=split(lanes[0],(0x66000,0x68000),['INTERRUPT','EXIT'])
    eu=split(lanes[1],(0x68000,0x70000),['EXIT'])
    check(len(io)==len(eu),'phase count')
    if len(io)>3:
        check(not eu[-1] and size%count==out_size%count==0,'streaming cores')
        stages=Iterations()
        base=0
        span=0
        width=None
        head=launch(io[0][1:],9,mem)
        if len(head)==2:
            if head[0][3][5]==0x88000:
                return shared_double_plan(io,eu,mem,head,size,out_size,count)
            check(len(io)%2==1,'phase count')
            return shared_plan(io,eu,mem,head,size,out_size,count)
        check(len(io)%2==1,'phase count')
        for i in range(0,len(io)-1,2):
            check(not eu[i] and not io[i+1],'overlap')
            read,=launch(io[i][int(i==0):],9,mem)
            length=read[0][2]+1
            if i==0:
                base=read[0][5]
                width=67072 if length==67584 else length
                check(width in (36352,38400,67072),'slot width')
            check(read[0][5]==base+span and read[3][5]==0x70000 and
                  length==width+512*(i==0 and width==67072),'stream input')
            jobs=compute_jobs(eu[i+1],mem,2)
            check([j[0] for j in jobs]==([1,5] if width==67072 else [1]),'stream operations')
            span+=length
            stages.append((9,read))
            stages.extend(jobs)
        write,=launch(io[-1],9,mem)
        check(span*count==size and base+span<=size and (write[3][2]+1)*count==out_size
              and out_size//count in (256,512) and base*out_size==write[3][5]*size,'stream output')
        check(decode(io[0][0])==('LDI',dict(eu=0,address=3,value=(size+out_size)//count)),'traffic')
        return size,[],stages,[write],0
    a,b,c=io
    d,e,f=eu
    check(not b and not d and not f,'phase overlap')
    reads=launch(a[1:],9,mem)
    looping=any(decode(w)[0]=='BRANCH_Z' for w in e)
    if any(decode(w)[0]=='LDM' for w in e):
        check(reads[0][0][5]==0 and reads[0][3][5]==0x70000 and reads[0][0][2]==31,'control input')
        stages=Conditional(e,mem)
    elif looping:
        from tools.repeat import trace
        stages=compute_jobs(trace(e),mem,192)
    else:
        stages=compute_jobs(e,mem,24)
    writes=launch(c,9,mem)
    read_bytes=sum(job[0][2]+1 for job in reads)
    written=sum(job[3][2]+1 for job in writes)
    check(decode(a[0])==('LDI',dict(eu=0,address=3,value=read_bytes+written)),'traffic')
    check(count>1 or (written==out_size and read_bytes==size),'declared output')
    if not isinstance(stages,Conditional) and len(stages)==len(writes)==1:
        return size,reads,stages[0][1],writes[0],stages[0][0]
    return size,reads,stages,writes,0

class Conditional:
    def __init__(self,body,mem):
        self.body,self.mem=body,mem
    def resolve(self,value):
        from tools.conditional import expand
        return compute_jobs(expand(self.body,value),self.mem,801)

def compute_jobs(e,mem,limit):
    stages=Iterations() if limit>24 else []
    start=0
    for index,w in enumerate(e):
        if decode(w)[0]=='WAIT':
            auth,mask=decode(e[start])
            check(auth=='WAIT_AUTH' and mask['units'] in (1,16,1024),'compute unit')
            unit=mask['units'].bit_length()
            job,=launch(e[start:index+1],unit,mem)
            stages.append((unit,job))
            start=index+1
    check(start==len(e) and (len(stages)>0 or not e) and len(stages)<=limit,'compute schedule')
    return stages

class Memory:
    def __init__(self):
        self.blocks={}
    def put(self,addr,data):
        check(0x70000<=addr<=0xc2000-len(data) and addr%32==len(data)%32==0,'private write')
        for i in range(0,len(data),32):
            check(addr+i not in self.blocks,'overlap')
            self.blocks[addr+i]=data[i:i+32]
    def read(self,desc):
        check(desc[0]==1 and desc[3]==0 and desc[13] in (0,64),'read mode')
        width=desc[2]+1
        check(width%32==0 and width<=98304,'line size')
        offsets=[desc[4]]
        for j in range(4):
            count=desc[9+j]+1
            check(count*len(offsets)*width<=98304,'view bounds')
            offsets=[a+r*desc.get(5+j,0) for r in range(count) for a in offsets]
        return b''.join(self.blocks[a+i] for a in offsets for i in range(0,width,32))

def evaluate(compiled,x,offset=0):
    if isinstance(compiled,dict):
        result=bytearray()
        for core in compiled['cores']:
            result.extend(evaluate(core,x,len(result)))
        return bytes(result)
    size,reads,conv,write,unit=compiled
    check(len(x)==size,'input length')
    m=Memory()
    def load(job):
        src,copy,dest=job[0],job[2],job[3]
        off,n=src[5],src[2]+1
        check(src[3]==src[4]=='X' and src[14]==64 and off+n<=size and dest[14]==dest[3]==dest[4]==0,'load')
        check(n==dest[2]+1==32*(copy[3]+1)==32*(copy[5]+1) and copy[2]==2,'transfer size')
        m.put(dest[5],x[off:off+n])
    for job in reads:load(job)
    stages,writes=([(unit,conv)],[write]) if unit else (conv,write)
    if isinstance(stages,Conditional):stages=stages.resolve(int.from_bytes(m.blocks[0x70000][:4],"little"))
    produced=set()
    for kind,job in stages:
        if kind==9:
            dest=job[3][5]
            for addr in range(dest,dest+job[0][2]+1,32):
                m.blocks.pop(addr,None)
            load(job)
            continue
        # Reuse only complete output tiles produced within the loop.
        if (kind==5 or (kind==1 and (job[3][0][4]&~0x1ffff==0xc600000 or (job[3][0][4]&~0x1ffff==0x1d200000 and job[3][2][18]==0x10400000)))) and isinstance(stages,Iterations):
            descriptor,=job[4]
            addr,width=descriptor[4],descriptor[2]+1
            if (addr,width) in produced:
                for pos in range(addr,addr+width,32):del m.blocks[pos]
            produced.add((addr,width))
        if kind==1:
            matrix_job(job,m)
        else:
            from .element_sim import execute
            execute(kind,job,m)
    result=bytearray()
    for job in writes:
        dest=job[3]
        check(dest[3]==dest[4]=='Y' and dest[14]==64 and dest[5]==offset+len(result) and job[2][2]==1,'store')
        payload=m.read({0:1,**job[1]})
        check(len(payload)==dest[2]+1==(job[2][5]+1)*32,'output bytes')
        result.extend(payload)
    return bytes(result)

def matrix_job(conv,m):
    act,=conv[0]
    weight,param=conv[2]
    load,scale,prod=conv[3]
    out,=conv[4]
    check(load[0]==scale[0]==2 and load[5]==257 and scale[5] in (258,3330) and prod[0]==1,'bank')
    shape=load[4]
    family=shape&~0x1ffff
    blocks=(shape&8191)+1
    columns=((shape>>13)&15)+1
    step=prod[18]
    check(step in (1<<22,(1<<28)|(1<<22),1<<28,1<<23),'pass')
    if step!=1<<22:check((family,blocks) in ((0x4c800000,32),(0x1d200000,16)),'pass type')
    check(prod[17]==((3<<30)|((columns-1)<<26)|((blocks-1)*8)) and prod[3]==(7 if step==1<<23 else 5),'mode')
    def floats(v):
        return (np.frombuffer(v,dtype='<u2').astype('<u4')<<16).view('<f4')
    a_bytes,w_bytes,q_bytes=m.read(act),m.read(weight),m.read(param)
    check(len(w_bytes)==(load[6]+1)*32 and len(q_bytes)==(scale[6]+1)*32 and len(a_bytes)==(prod[21]+1)*32,'array sizes')
    check(q_bytes[:512]==bytes(512),'bias')
    scales=q_bytes[512:]
    if family==0xc400000:
        from .row_fp8 import project
        k=blocks*16
        check(columns==8 and k in (64,128,192) and prod[16]==0x86260000 and prod[15]==0,'fp8 format')
        check(scale[5]==258 and len(scales)==512 and all(load[i]==0 for i in range(7,15)),'fp8 params')
        matrix=np.frombuffer(w_bytes,'u1').reshape(8,k//32,16,32).transpose(0,2,1,3).reshape(128,k)
        y=project(floats(a_bytes),matrix,np.frombuffer(scales,'<f4'))
    elif family==0xc600000:
        k=blocks*16
        check(columns==16 and 16<=k<=384 and prod[16]==0x06360000 and prod[15]==0,'wide format')
        a=floats(a_bytes)
        w=floats(w_bytes)
        q=np.frombuffer(scales,'<f4')
        matrix=w.reshape(16,k//16,8,16).transpose(0,2,1,3).reshape(128,k)
        from .bf16_dot import dot
        y=dot(a,matrix)*q
    else:
        from tools.weight_lut import decode as fp8,E2M1
        check(columns==8 and family in (0,0x4c800000,0x1c800000,0x1d200000),'low bit format')
        k=blocks*(32 if family in (0,0x1d200000) else 16)
        check(k%64==0 and 128<=k<=1536,'width')
        packed=np.frombuffer(w_bytes,'u1').reshape(8,k//64,16,32).transpose(0,2,1,3).reshape(128,-1)
        ids=np.stack([packed%16,packed//16],axis=2).reshape(128,k)
        if family==0:
            check(prod[16]==0x80000000 and prod[15]==0,'integer format')
            matrix=(ids.astype('i2')+8)%16-8
            acc=matrix.astype('i4')@np.frombuffer(a_bytes,'i1').astype('i4')
            y=np.rint(acc.astype('f')*np.frombuffer(scales,'<f4')).clip(-128,127).astype('i1')
        else:
            check((prod[16]|(1<<25))=={0x4c800000:0x86460000,0x1c800000:0x9e460000,0x1d200000:0x9e960000}[family],'compute')
            if family==0x1d200000:
                table=np.array([fp8(v) for v in E2M1])
            else:
                table=np.array([fp8((load[7+((i^8)//2)]>>(16*(i%2)))&255) for i in range(16)])
            if family==0x4c800000:
                q=np.frombuffer(scales,'<f4').reshape(-1,128).T
                group=128
            else:
                q=np.array([fp8(v) for v in scales])
                if family==0x1d200000:
                    q=q.reshape(-1,128,2).transpose(0,2,1)
                q=q.reshape(-1,128).T
                group=16
            previous=None
            if step==1<<23:
                saved,=conv[1]
                whole=m.read(saved)
                check(len(whole)==4096 and prod[22]==127,'saved sums')
                previous=np.frombuffer(whole,'<f4',count=128)
            matrix=table[ids]*np.repeat(q,group,axis=1)
            if family==0x1d200000:
                from .float_dot import dot as fp4_dot
                value=fp4_dot(floats(a_bytes),table[ids],q)
            elif family==0x4c800000 and k<=512:
                from .group_dot import dot as group_dot
                value=group_dot(floats(a_bytes),table[ids],q,previous)
            else:
                value=matrix@floats(a_bytes)
            if previous is not None and family!=0x4c800000:
                value=value+previous
            if step&(1<<28):
                check(prod[16]&(1<<25),'partial type')
                value=np.pad(value,(0,896))
            if prod[16]&(1<<25):
                y=value.astype('<f4')
            else:
                from .public_cases import bf16_bits
                check(np.isfinite(value).all(),'lowbit output')
                y=bf16_bits(value)
    middle=step==1<<28
    check(np.isfinite(y).all() and out[2]+1==y.nbytes==32*(prod[23]+1) and out[3]==0 and out[13]==(11 if middle else 0),'output')
    if middle:
        check(y.nbytes==4096 and y.dtype==np.dtype('<f4'),'middle pass')
        prev=m.read({**out,13:0})
        y=y+np.frombuffer(prev,'<f4')
        check(np.isfinite(y).all(),'partial sum')
        for j in range(out[4],out[4]+4096,32):del m.blocks[j]
    m.put(out[4],y.tobytes())
    return y

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('image',type=Path)
    p.add_argument('sets',nargs='+',type=Path)
    args=p.parse_args()
    program=plan(args.image.read_bytes())
    for folder in args.sets:
        result=evaluate(program,(folder/'X.bin').read_bytes())
        check(result==(folder/'want_Y.bin').read_bytes(),'mismatch')
        print(folder,len(result),'bytes match')

def shared_plan(io,eu,mem,head,size,out_size,count):
    rounds=(len(io)-1)//2
    tiles,tail=divmod(out_size,2048)
    # One more round after the products, when the input carries 512*tiles bytes of residual per core: load, then add.
    residual=not tail and tiles and rounds>2 and (rounds-1)%tiles==0 and size==1024*((rounds-1)//tiles)+4*37376*(rounds-1)+4*512*tiles
    if residual:rounds-=1;size-=4*512*tiles
    down=tiles in (4,16) and rounds==tiles
    check(not tail and 1<=tiles<=(16 if down else 8) and rounds<=40,"tile count")
    count_k,rem=divmod(rounds,tiles)
    out=512*tiles
    xbytes=1024*(tiles//4 if down else count_k)
    unit=37376
    block=unit*rounds
    first=head[0]
    check((down or 2<=count_k<=24) and count==4 and size==xbytes+4*block and not rem,'shared shape')
    check(first[0][5]==0 and first[0][2]+1==xbytes and first[3][5]==0x80000,'activation')
    check(decode(io[0][0])==('LDI',dict(eu=0,address=3,value=xbytes+block+out+(out if residual else 0))),'shared traffic')
    write,=launch(io[-1],9,mem)
    core,rem=divmod(write[3][5],out)
    check(not rem and 0<=core<4 and write[3][2]+1==out,'output slice')
    steps=Iterations()
    for i in range(rounds):
        check(not eu[2*i] and not io[2*i+1],'overlap')
        read,=head[1:] if not i else launch(io[2*i],9,mem)
        check(read[0][5]==xbytes+core*block+i*unit and read[0][2]+1==unit and read[3][5]==0x70000,'constant slot')
        (kind,job),=compute_jobs(eu[2*i+1],mem,1)
        if down:
            check(job[3][2][18]==1<<22 and job[4][0][4]==0xb0000+512*i,"independent rows")
        check(kind==1 and job[0][0][4]==0x80000+(i//4 if down else i%count_k)*1024 and job[2][0][4]==0x70000 and
              job[2][1][4]==0x78000 and job[3][0][4]&~0x1ffff==0x1d200000,'shared projection')
        steps.extend([(9,read),(kind,job)])
    if residual:
        i=rounds
        check(not eu[2*i] and not io[2*i+1],'overlap')
        read,=launch(io[2*i],9,mem)
        check(read[0][5]==xbytes+4*block+core*out and read[0][2]+1==out and read[3][5]==0xb8000,'residual slot')
        (kind,job),=compute_jobs(eu[2*i+1],mem,1)
        check(kind==5,'residual addition')
        steps.extend([(9,read),(kind,job)])
        size+=4*out
    return size,[first],steps,[write],0

def shared_double_plan(io,eu,mem,head,size,out_size,count):
    tiles,tail=divmod(out_size,2048)
    # Double-buffered schedule: phase 0 loads X + W[0]; phases 1..rounds-1 overlap CONV[i] with SDMA(W[i+1]);
    # phase rounds runs CONV[rounds-1] (overlapped with residual SDMA if residual); optional phase rounds+1 runs ADD;
    # final phase writes Y.
    out=512*tiles
    unit=37376
    residual=False
    rounds=len(io)-2
    if not tail and tiles and len(io)>=5:
        r_res=len(io)-3
        if r_res>=2 and r_res%tiles==0 and size==1024*(r_res//tiles)+4*unit*r_res+4*out:
            residual=True
            rounds=r_res
            size-=4*out
    check(not tail and 1<=tiles<=8 and 2<=rounds<=40,'tile count')
    count_k,rem=divmod(rounds,tiles)
    xbytes=1024*count_k
    block=unit*rounds
    first,w0=head
    check(2<=count_k<=24 and count==4 and size==xbytes+4*block and not rem,'shared shape')
    check(not eu[0],'prologue overlap')
    check(first[0][5]==0 and first[0][2]+1==xbytes and first[3][5]==0x88000 and 0x88000+xbytes<=0xb8000,'activation')
    check(decode(io[0][0])==('LDI',dict(eu=0,address=3,value=xbytes+block+out+(out if residual else 0))),'shared traffic')
    write,=launch(io[-1],9,mem)
    core,rem=divmod(write[3][5],out)
    check(not rem and 0<=core<4 and write[3][2]+1==out,'output slice')
    slots=(0x70000,0x7a000)
    check(w0[0][5]==xbytes+core*block and w0[0][2]+1==unit and w0[3][5]==slots[0],'initial slot')
    steps=Iterations([(9,w0)])
    for i in range(rounds):
        (kind,job),=compute_jobs(eu[i+1],mem,1)
        slot=slots[i&1]
        check(kind==1 and job[0][0][4]==0x88000+(i%count_k)*1024 and job[2][0][4]==slot and
              job[2][1][4]==slot+0x8000 and job[3][0][4]&~0x1ffff==0x1d200000,'shared projection')
        steps.append((kind,job))
        if i+1<rounds:
            read,=launch(io[i+1],9,mem)
            next_slot=slots[(i+1)&1]
            check(next_slot!=slot and read[0][5]==xbytes+core*block+(i+1)*unit and read[0][2]+1==unit and read[3][5]==next_slot,'prefetch slot')
            steps.append((9,read))
        elif residual:
            read,=launch(io[i+1],9,mem)
            check(read[0][5]==xbytes+4*block+core*out and read[0][2]+1==out and read[3][5]==0xb8000,'residual slot')
            steps.append((9,read))
        else:
            check(not io[i+1],'epilogue overlap')
    if residual:
        check(not io[rounds+1],'residual add overlap')
        (kind,job),=compute_jobs(eu[rounds+1],mem,1)
        check(kind==5,'residual addition')
        steps.append((kind,job))
        size+=4*out
    return size,[first],steps,[write],0


def parse_multi(blob,index=0):
    check(len(blob)<=77824,'model size')
    model=onnx.load_model_from_string(blob)
    g=model.graph
    check(len(g.initializer)==len(g.node)==len(g.output)==1 and len(g.input)>=2 and
          g.name=='ax-model' and g.node[0].op_type=='neu mode' and model.producer_name=='OpenMaix','multi container')
    d=g.initializer[0].raw_data
    def field(t,i):
        o=t.Offset(4+2*i)
        check(o,'missing field')
        return o
    def child(t,i):
        return Table(d,t.Indirect(t.Pos+field(t,i)))
    def vec(t,i,n):
        o=field(t,i)
        check(t.VectorLen(o)==n,'vector count')
        return [Table(d,t.Indirect(t.Vector(o)+j*4)) for j in range(n)]
    def word(t,i):
        return struct.unpack_from('<I',d,t.Pos+field(t,i))[0]
    root=Table(d,struct.unpack_from('<I',d)[0])
    count=root.VectorLen(field(root,7))
    check(count in (1,2,4) and 0<=index<count,'core count')
    core=vec(root,7,count)[index]
    in_names=[v.name for v in g.input]
    expected_ptrs=[]
    for n in in_names:
        expected_ptrs.extend([n.encode(),(n+'_offset').encode()])
    expected_ptrs.extend([b'Y',b'Y_offset'])
    ptr=vec(core,2,len(expected_ptrs)+(1 if count>1 else 0))
    ptr_map={}
    for j,label in enumerate(expected_ptrs):
        t=ptr[j]
        check(t.String(t.Pos+field(t,0))==label and word(t,1)==j,'multi argument table')
        if not label.endswith(b'_offset'):
            ptr_map[2*j]=label.decode()
    code=child(core,0)
    o=field(code,1)
    pos=code.Vector(o)
    size=code.VectorLen(o)*8
    lanes=[]
    end=word(vec(code,0,2)[0],2)
    section=d[pos:pos+end]
    check(end%32==0 and end<size,'section bounds')
    for j,entry in enumerate(vec(code,0,2)):
        check(d[entry.Pos+field(entry,0)]==j,'lane id')
        n,base=word(entry,1),word(entry,2)
        check(n%8==0 and 0<n<=32768 and base==end and base+n<=size,'code span')
        lanes.append(struct.unpack_from(f'<{n//8}Q',d,pos+base))
        end+=n
    check(end==size,'trailing data')
    in_sizes={}
    for v in g.input:
        dims=[dim.dim_value for dim in v.type.tensor_type.shape.dim]
        check(len(dims)==2 and dims[0]==1 and dims[1]>0,'multi input shape')
        in_sizes[v.name]=dims[1]*4
    out_dims=[dim.dim_value for dim in g.output[0].type.tensor_type.shape.dim]
    check(len(out_dims)==2 and out_dims[0]==1 and 0<out_dims[1]<=16384,'multi output shape')
    return lanes,in_sizes,out_dims[1]*4,section,count,ptr_map


def plan_multi(blob):
    first=parse_multi(blob,0)
    in_sizes,out_size,count=first[1],first[2],first[4]
    def single_multi(parsed):
        lanes,in_sz,out_sz,section,cnt,ptr_map=parsed
        mem={}
        def split(lane,region,ending):
            from tools.idma import load
            body=load(lane,section,int(region[0]==0x68000),mem)
            groups=[[]]
            for w in body:
                if decode(w)[0]=='BARRIER':groups.append([])
                else:groups[-1].append(w)
            check(4<=len(groups)<=84 and [decode(w)[0] for w in groups[-1]]==ending,'synchronization')
            return groups[:-1]
        io=split(lanes[0],(0x66000,0x68000),['INTERRUPT','EXIT'])
        eu=split(lanes[1],(0x68000,0x70000),['EXIT'])
        check(len(io)==len(eu) and len(io)>3 and not eu[0] and not eu[-1],'multi phase count')
        head=launch(io[0][1:],9,mem,ptr_map=ptr_map)
        check(len(head)==2,'multi prologue')
        first_x,w0=head
        residual='R' in in_sz
        rounds=len(io)-(3 if residual else 2)
        tiles,tail=divmod(out_sz,2048)
        check(not tail and 1<=tiles<=8 and 2<=rounds<=40,'multi tile count')
        count_k,rem=divmod(rounds,tiles)
        out=512*tiles
        xbytes=1024*count_k
        unit=37376
        block=unit*rounds
        check(2<=count_k<=24 and cnt==4 and not rem,'multi shape')
        check(in_sz['X']==xbytes and in_sz['W']==4*block and (not residual or in_sz['R']==4*out),'multi tensor sizes')
        check(first_x[0][3]==first_x[0][4]=='X' and first_x[0][5]==0 and first_x[0][2]+1==xbytes and first_x[3][5]==0x88000,'multi X load')
        check(decode(io[0][0])==('LDI',dict(eu=0,address=3,value=xbytes+block+out+(out if residual else 0))),'multi traffic')
        write,=launch(io[-1],9,mem,ptr_map=ptr_map)
        core,rem=divmod(write[3][5],out)
        check(not rem and 0<=core<4 and write[3][2]+1==out and write[3][3]==write[3][4]=='Y','multi output slice')
        slots=(0x70000,0x7a000)
        check(w0[0][3]==w0[0][4]=='W' and w0[0][5]==core*block and w0[0][2]+1==unit and w0[3][5]==slots[0],'multi W0')
        steps=Iterations([(9,w0)])
        for i in range(rounds):
            (kind,job),=compute_jobs(eu[i+1],mem,1)
            slot=slots[i&1]
            check(kind==1 and job[0][0][4]==0x88000+(i%count_k)*1024 and job[2][0][4]==slot and
                  job[2][1][4]==slot+0x8000 and job[3][0][4]&~0x1ffff==0x1d200000,'multi projection')
            steps.append((kind,job))
            if i+1<rounds:
                read,=launch(io[i+1],9,mem,ptr_map=ptr_map)
                next_slot=slots[(i+1)&1]
                check(next_slot!=slot and read[0][3]==read[0][4]=='W' and read[0][5]==core*block+(i+1)*unit and
                      read[0][2]+1==unit and read[3][5]==next_slot,'multi prefetch')
                steps.append((9,read))
            elif residual:
                read,=launch(io[i+1],9,mem,ptr_map=ptr_map)
                check(read[0][3]==read[0][4]=='R' and read[0][5]==core*out and read[0][2]+1==out and read[3][5]==0xb8000,'multi residual')
                steps.append((9,read))
            else:
                check(not io[i+1],'multi epilogue')
        if residual:
            check(not io[rounds+1],'multi residual add')
            (kind,job),=compute_jobs(eu[rounds+1],mem,1)
            check(kind==5,'multi residual addition')
            steps.append((kind,job))
        return in_sz,[first_x],steps,[write]
    cores=[single_multi(first)]+[single_multi(parse_multi(blob,i)) for i in range(1,count)]
    offset=0
    for core in cores:
        write=core[3][0]
        check(write[3][5]==offset,'multi output offset')
        offset+=write[3][2]+1
    check(offset==out_size,'multi incomplete output')
    return dict(cores=cores,in_sizes=in_sizes,out_size=out_size)


def evaluate_multi(compiled,tensors):
    check(set(tensors)==set(compiled['in_sizes']),'multi input keys')
    for k,sz in compiled['in_sizes'].items():
        check(len(tensors[k])==sz,f'multi input {k} length')
    result=bytearray()
    for in_sz,reads,stages,writes in compiled['cores']:
        m=Memory()
        def load(job):
            src,copy,dest=job[0],job[2],job[3]
            tname=src[3]
            off,n=src[5],src[2]+1
            check(tname in tensors and src[4]==tname and src[14]==64 and off+n<=in_sz[tname] and dest[14]==dest[3]==dest[4]==0,'multi load')
            check(n==dest[2]+1==32*(copy[3]+1)==32*(copy[5]+1) and copy[2]==2,'multi transfer size')
            m.put(dest[5],tensors[tname][off:off+n])
        for job in reads:load(job)
        produced=set()
        for kind,job in stages:
            if kind==9:
                dest=job[3][5]
                for addr in range(dest,dest+job[0][2]+1,32):m.blocks.pop(addr,None)
                load(job)
                continue
            if kind==1 and (job[3][0][4]&~0x1ffff==0x1d200000 and job[3][2][18]==0x10400000):
                descriptor,=job[4]
                addr,width=descriptor[4],descriptor[2]+1
                if (addr,width) in produced:
                    for pos in range(addr,addr+width,32):del m.blocks[pos]
                produced.add((addr,width))
            if kind==1:matrix_job(job,m)
            else:
                from .element_sim import execute
                execute(kind,job,m)
        for job in writes:
            dest=job[3]
            check(dest[3]==dest[4]=='Y' and dest[14]==64 and dest[5]==len(result) and job[2][2]==1,'multi store')
            payload=m.read({0:1,**job[1]})
            check(len(payload)==dest[2]+1==(job[2][5]+1)*32,'multi output bytes')
            result.extend(payload)
    return bytes(result)
