"""Replay two-lane row transfers in private memory using symbolic X/Y pointers."""
from .linesim import decode,check,prefix,fetch

def port(mem,p,base,size,lower=0x68000,ptr_map=None):
    check(lower<=base<=0x70000-size and 32<=size<=256,'queue bounds')
    halves=fetch(mem,base,size//4)
    regs={}
    pointer=None
    done=False
    for a,b in zip(halves[::2],halves[1::2]):
        op,v=decode(a|(b<<32))
        if op=='NOP':
            continue
        check(not done,'trailing op')
        if op=='WAIT':
            check(v['disable']==0 and regs[0]==1,'start or wait')
            done=True
            continue
        check(0 not in regs,'write after start')
        if op=='LDM':
            if ptr_map is None:
                check(p in (0,3) and v==dict(base=0,reg=16,count_minus_one=1,offset_words=0 if p==0 else 4,start=0,selector=0),'pointer load')
                pointer='X' if p==0 else 'Y'
            else:
                off=v.get('offset_words')
                check(p in (0,3) and off in ptr_map and v==dict(base=0,reg=16,count_minus_one=1,offset_words=off,start=0,selector=0),'pointer load')
                pointer=ptr_map[off]
        elif op=='MV':
            check(pointer and v==dict(reg=16,eu=0,address=3,count_minus_one=1,mask=0xffffffff),'pointer copy')
            regs[3]=regs[4]=pointer
        else:
            check(op=='LDI' and v['eu']==0 and v['address'] not in regs,'bad field')
            regs[v['address']]=v['value']
    check(done and regs.pop(0)==1 and regs.pop(1)==0,'missing termination')
    return regs

def simulate(programs,x):
    check(len(programs) in (2,4) and len(x)==len(programs)*16384,'input length')
    out=bytearray(len(x))
    for core,(control,peer) in enumerate(programs):
        mem={}
        body=prefix(control,(0x68000,0x70000),mem)
        check([decode(w)[0] for w in body[-2:]]==['INTERRUPT','EXIT'],'end')
        check(decode(body[0])==('LDI',dict(eu=0,address=3,value=32768)),'config')
        local=bytearray()
        wrote=False
        cmds=iter(body[1:-2])
        def field(address):
            op,v=decode(next(cmds))
            check(op=='LDI' and v['eu']==9 and v['address']==address,'wrong unit field')
            return v['value']
        sync=1
        for w in cmds:
            check(not wrote and decode(w)==('WAIT_AUTH',{'units':256}) and field(0)==0,'phase start')
            read=len(local)<16384
            d={}
            for p in (0 if read else 1,2,3):
                a=64+3*p
                d[p]=port(mem,p,field(a)*32,(field(a+1)+1)*32)
                check(field(82)==1<<p,'port selection')
            check(decode(next(cmds))==('WAIT',{'disable':2}) and decode(next(cmds))[0]=='BARRIER','completion')
            sync+=1
            ext=d[0 if read else 3]
            n=ext[2]+1
            off=ext[5]
            name='X' if read else 'Y'
            check(ext=={2:n-1,3:name,4:name,5:off,10:0,11:0,12:0,13:0,14:64},'external address')
            check(n%32==off%32==0 and 0<=off<=len(x)-n,'buffer bounds')
            b=n//32-1
            check(d[2]=={2:2 if read else 1,3:b if read else 0,4:0 if read else b,5:b},'copy count')
            if read:
                check(d[3]=={2:n-1,3:0,4:0,5:0x70000+len(local),10:0,11:0,12:0,13:0,14:0} and len(local)+n<=16384,'local destination')
                local.extend(x[off:off+n])
            else:
                check(d[1]=={2:n-1,3:0,4:0x70000,9:0,10:0,11:0,12:0,13:0} and n==16384 and off==core*n,'local source')
                out[off:off+n]=local
                wrote=True
        check(wrote and [decode(w)[0] for w in peer]==['BARRIER']*sync+['EXIT'],'peer')
    return bytes(out)
