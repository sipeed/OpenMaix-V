"""Device tiles with 4-bit weights. Host packer supplies grouped scales."""
from .projection import words,block,local,stages,ACT,WEIGHT,PARAM,config
from .weight_lut import assemble_table

# Input block, load prefix, parameter flags, batch prefix, result mode.
FORMATS={
    'fp8':(16,0x0c400000,258,0,0x86260000),
    's8':(32,0,258,0,0x80000000),
    'g128':(16,0x4c800000,258,0x40000000,0x86460000),
    'g16':(16,0x1c800000,3330,0x10000000,0x9e460000),
    'fp4':(32,0x1d200000,3330,0x10000000,0x9e960000),
}
OUTPUT=0x8e000

def sizes(mode,k):
    if mode=='fp8':
        if type(k)!=int or k not in (64,128,192):raise ValueError('FP8 tile width')
        return 2*k,128*k,1024,512
    if mode not in FORMATS or type(k)!=int or not 128<=k<=1536 or k%128:
        raise ValueError('unsupported packed tile')
    params={'s8':1024,'g128':512+4*k,'g16':512+8*k,'fp4':512+8*k}[mode]
    return (k if mode=='s8' else 2*k,64*k,params,128 if mode=='s8' else 512)

def ports(mode,k,lut=None,addresses=(ACT,WEIGHT,PARAM,OUTPUT),bf16=False):
    act,w,q,out=sizes(mode,k)
    width,prefix,scale,batch,compute=FORMATS[mode]
    a,b,c,d=addresses
    if bf16:
        if mode in ('fp8','s8'):raise ValueError('bad output format')
        out=256
        compute&=~(1<<25)
    if mode in ('g128','g16'):
        if lut is None:
            raise ValueError('expected 16 LUT bytes')
        table=assemble_table(lut)
        table=table[8:]+table[:8]
    elif lut is not None:
        raise ValueError('fixed table')
    else:
        table=bytes(16)
    groups=k//width
    first={4:prefix|(7<<13)|(groups-1),5:257,6:w//32-1}
    for i in range(8):
        first[7+i]=table[2*i]|(table[2*i+1]<<16)
    control=block(first)+[config(2,2),config(0,2),'WAIT disable=0']
    control+=block({5:scale,6:q//32-1,0:2})+['WAIT disable=0',config(2,1)]
    control+=block({3:5,15:batch,16:compute,17:0xdc000000|((groups-1)*8),
                    18:1<<22,19:((4096//act)<<16)|(128 if mode=='s8' else 0),
                    20:0x3f800000,21:act//32-1,23:out//32-1,1:0,0:1})+['WAIT disable=0']
    order=[(k//2,16),(32,k//64),(8*k,8)]
    if mode=='fp8':
        order=[(k,16),(32,k//32),(16*k,8)]
    streams={0:words(local(a,act)),2:words(local(b,32,order)+local(c,q)),
             3:words(control),4:words(local(d,out))}
    return streams

def lower(mode,k,lut=None):
    return stages(ports(mode,k,lut),*sizes(mode,k),OUTPUT)

def graph_product(name,k,inputs,target):
    from .weight_lut import decode
    mode,kind=name.split('.')
    if kind not in ('bf16','f32') or mode not in ('fp4','g128'):raise ValueError('packed product type')
    act,w,q,_=sizes(mode,k)
    if [v[:2] for v in inputs]!=[('bf16',k),('u8',w),('u8',q)]:
        raise ValueError('packed operands')
    lut=None
    if mode=='g128':
        lut=bytes(next(i for i in range(256) if decode(i)==(v if v<8 else v-16)) for v in range(16))
    return ports(mode,k,lut,[v[2] for v in inputs]+[target],kind=='bf16')
