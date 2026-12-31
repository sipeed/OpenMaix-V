"""One FP32 carried sum and a reusable BF16 input slot for a 128-row projection."""
import struct
from .graphc import emit
from .rows import transfer
from .projection import local,words,array,config
from .element import fp

WIDTH=67072

def lower(passes,core=0):
    if type(passes)!=int or not 2<=passes<=38 or not 0<=core<4:raise ValueError('stream dimensions')
    total=WIDTH*passes+512
    start=0x70000
    weight=start+512
    param=weight+65536
    partial=0x81800
    prev=start+WIDTH
    io=[(None,[config(3,total+512)])]
    compute=[]
    barrier=(None,['BARRIER'])
    for i in range(passes):
        size=WIDTH+(0 if i else 512)
        offset=core*total+i*WIDTH+(512 if i else 0)
        io.extend([(9,transfer(True,offset,start,size)),barrier,barrier])
        mul=array(256)
        mul[0]=words(local(start,512))
        mul[2]=words(local(weight,32,[(512,8),(32,16),(4096,16)],param)+local(param,1024))
        mul[4]=words(local(partial,512))
        dest=0x81a00+512*(i%2)
        _,add,_,_=fp('add',128)
        for p,base in [(0,prev),(2,partial),(4,dest)]:add[p]=words(local(base,512))
        compute.extend([barrier,(1,mul),(5,add),barrier])
        prev=dest
    io.extend([(9,transfer(False,core*512,prev,512)),(None,['BARRIER','INTERRUPT','EXIT'])])
    compute.append((None,['BARRIER','EXIT']))
    image=bytearray()
    lanes=[emit(io,0x800,image,reuse=True),emit(compute,0xbc00,image,reuse=True)]
    image.extend(bytes(-len(image)%32))
    return lanes,struct.unpack('<%dQ'%(len(image)//8),image),total
