"""Internal code loader. Encode our private FIFO payloads using literal runs."""
import struct
from .linesim import decode,fetch,prefix,check
from .linec import config
from .dispatch import assemble

def crc(data):
    value=0xffffffff
    for v in data:
        value^=v<<24
        for _ in range(8):
            value=((value<<1)^(0x04c11db7 if value&0x80000000 else 0))&0xffffffff
    return value

def encode(data):
    pieces=[data[j:j+128] for j in range(0,len(data),128)]
    return b''.join(bytes([len(part)-1])+part for part in pieces)

def program(lanes):
    image=bytearray()
    programs=[]
    for idx,lane in enumerate(lanes):
        mem={}
        rest=list(prefix(lane,[(0x66000,0x68000),(0x68000,0x70000)][idx],mem))
        chunk=bytearray()
        start=(0x800,0xbc00)[idx]
        for j,w in enumerate(rest):
            op,f=decode(w)
            if op!='LDI' or not f['eu'] or f['address'] not in range(64,80,3):
                continue
            op2,t=decode(rest[j+1])
            check(op2=='LDI' and t['address']==f['address']+1 and f['eu']==t['eu'],'queue length')
            raw=fetch(mem,32*f['value'],8*(t['value']+1))
            rest[j]=assemble(config(f['address'],(start+len(chunk))//32,f['eu']))[0]
            chunk.extend(struct.pack('<%dI'%len(raw),*raw))
        programs.append(attach(image,start,chunk)+tuple(rest))
    image.extend(bytes(-len(image)%32))
    return programs,struct.unpack('<%dQ'%(len(image)//8),image)

def load(lane,image,index,mem):
    ops=[decode(w) for w in lane[:14]]
    check(ops[0]==ops[12]==('WAIT',{'disable':1}) and ops[13][0]=='BARRIER','IDMA sync')
    for (op,f),(addr,reg) in zip(ops[1:4],[(4,1),(5,2),(7,0)]):
        check(op=='MV' and f==dict(eu=0,address=addr,reg=reg,count_minus_one=0,mask=0xffffffff),'runtime base')
    fields={}
    for op,f in ops[4:12]:
        check(op=='LDI' and f['eu']==0,'IDMA setup')
        fields[f['address']]=f['value']
    check(fields[0]==fields[1]==1 and ops[11][1]['address']==0,'IDMA start')
    start=fields[8]
    check(start==(0x800,0xbc00)[index],'code bank')
    off,n=fields[6],fields[9]+1
    padded=image[off:off+((n+7)//8)*8]
    check(off%8==0 and 0<n<=len(padded) and crc(padded)==fields[11],'packed CRC')
    raw=bytearray()
    j=0
    while j<n:
        size=padded[j]+1
        j+=1
        check(size<=128 and j+size<=n,'invalid literal')
        raw.extend(padded[j:j+size])
        j+=size
    check(len(raw)==fields[10]+1 and len(raw)<=8192 and len(raw)%32==0 and crc(raw)==fields[12],'raw CRC')
    for j,(value,) in enumerate(struct.iter_unpack('<I',raw)):
        mem[start+4*j]=value
    return lane[14:]


def attach(image,start,chunk):
    check(0<len(chunk)<=8192 and len(chunk)%32==0,'payload size')
    data=encode(chunk)
    padded=data+bytes(-len(data)%8)
    command=['WAIT disable=1']+[f'MV reg={reg} eu=0 address={addr} mask=4294967295' for reg,addr in ((1,4),(2,5),(0,7))]
    fields={1:1,6:len(image),8:start,9:len(data)-1,10:len(chunk)-1,11:crc(padded),12:crc(chunk),0:1}
    command.extend(config(i,v) for i,v in fields.items())
    command+=['WAIT disable=1','BARRIER']
    image.extend(padded)
    return assemble('\n'.join(command))
