"""Reference for two four-bit indices per byte and a programmable E4M3FN table."""
import argparse
import json
import math
import struct


def byte(code):
    if type(code)!=int or not 0<=code<256:
        raise ValueError("expected a byte")
    return code


def decode(code):
    sign=-1.0 if byte(code)&128 else 1.0
    exp,frac=divmod(code&127,8)
    if exp==15 and frac==7:
        return math.nan
    if exp==0:
        return sign*math.ldexp(frac,-9)
    return sign*math.ldexp(8+frac,exp-10)


def assemble_table(codes):
    if len(codes)!=16:
        raise ValueError("expected 16 table entries")
    if any(not math.isfinite(decode(c)) for c in codes):
        raise ValueError("NaN table entry")
    return bytes(codes)


def unpack(data,table,scales,factor=1.0):
    values=[decode(c) for c in assemble_table(table)]
    if len(data)!=8*len(scales) or not scales:
        raise ValueError("expected one scale for each group of 16 indices")
    if type(factor) not in (int,float) or not math.isfinite(factor) or factor<0:
        raise ValueError("expected nonnegative finite scale")
    result=[]
    for group,s in enumerate(scales):
        level=decode(s)
        if level<0 or not math.isfinite(level):
            raise ValueError("invalid block scale")
        for pair in data[8*group:8*group+8]:
            for index in (byte(pair)&15,pair>>4):
                v=values[index]*level*factor
                if not math.isfinite(v) or abs(v)>3.4028234663852886e38:
                    raise ValueError("non-finite result")
                result.append(struct.unpack('<f',struct.pack('<f',v))[0])
    return result


# This particular table represents FP4 E2M1. Other finite codebooks work too.
E2M1=assemble_table([0,48,56,60,64,68,72,76,128,176,184,188,192,196,200,204])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--table',default=E2M1.hex())
    cli.add_argument('--data',default='1032547698badcfe')
    cli.add_argument('--scales',default='38')
    cli.add_argument('--factor',type=float,default=1.0)
    opt=cli.parse_args()
    try:
        print(json.dumps(unpack(bytes.fromhex(opt.data),bytes.fromhex(opt.table),
                                bytes.fromhex(opt.scales),opt.factor),allow_nan=False))
    except ValueError as e:
        cli.error(str(e))
