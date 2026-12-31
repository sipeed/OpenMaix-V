"""Independent host checks for multi-output projections and echo data."""
from .public_cases import xorshift64star,initial,product,crc,np
from .wide_reference import dense,report

def host_float(word):
    return (word.astype('<u4')<<16).view('<f4')

def fused(mode):
    rng=xorshift64star()
    x=initial(rng,mode,64,2048)
    first,last=[],[]
    a=product(rng,mode,x,4096,.015,first)
    b=product(rng,mode,x,4096,.006)
    c=product(rng,mode,a if mode=='s8' else host_float(a),2048,.0035,last,grouped=mode=="g128")
    if mode=='g128':
        report(mode,host_float(c),dense(dense(x,first,mode),last,mode))
    return a,b,c

def chain():
    rng=xorshift64star()
    a=initial(rng,'s8',64,2048)
    first=product(rng,'s8',a,2048,.008)
    return first,product(rng,'s8',first,2048,.008)

def echo():
    rng=xorshift64star()
    bell=bytes(next(rng)%256 for _ in range(32))
    for i in range(100):
        result=bytearray(bell)
        if result[:4]==bytes(4):break
    return crc(result)

if __name__=='__main__':
    if echo()!=0x47364e55:raise ValueError('echo')
    print('echo 0x47364e55 match')
    for mode,expected in [('s8',[0x16112e22,0xb27f19cd,0xeba414ef]),
                          ('g128',[0xdfd20169,0xcad0b658,0x1ef0cbc5]),
                          ('chain',[0xb2b22f48,0xb6900b90])]:
        ys=chain() if mode=='chain' else fused(mode)
        got=[crc(y.tobytes()) for y in ys]
        print(mode,list(map(hex,got)),'matches published board',got==expected,flush=True)
        if got!=expected:raise ValueError(mode)
