"""Execute OpenMaix.line.1 offline. Addresses are logical, and memory is private."""
import argparse
import json
import re
import struct
import math
from pathlib import Path
from .control import unpack


def check(condition, message):
    if not condition:
        raise ValueError(message)


def decode(word):
    check(type(word) is int and 0 <= word < 1 << 64, 'bad word')
    rec = unpack(word)
    check(not rec['other'], 'reserved bits')
    return rec['op'], rec['values']


def load(text):
    check(len(text) < 32768, 'image too large')
    obj = json.loads(text)
    check(type(obj) is dict and obj.get('format') == 'OpenMaix.line.1', 'unsupported format')
    lanes = obj.get('lanes')
    check(type(lanes) is list and len(lanes) == 2, 'two lanes required')
    for lane in lanes:
        check(type(lane) is list and 1 <= len(lane) <= 512, 'invalid lane size')
        check(all(type(s) is str and re.fullmatch('[0-9a-f]{16}',s) for s in lane), 'invalid hex word')
    return tuple(tuple(int(s,16) for s in lane) for lane in lanes)


def fetch(mem, a, count):
    check(all(a+4*i in mem for i in range(count)), 'uninitialized scratch')
    return [mem[a+4*i] for i in range(count)]


def prefix(lane, bank, mem):
    regs = {}
    for pc, word in enumerate(lane):
        op, f = decode(word)
        if op == 'BARRIER':
            return lane[pc+1:]
        if op == 'NOP':
            continue
        if op == 'ADD':
            r = f['target']
            check(f['mode'] in (0,1) and not f['source'], 'unsupported addition')
            check(not f['mode'] or r in regs, 'uninitialized register')
            regs[r] = (f['immediate']+(regs[r] if f['mode'] else 0)) & 0xffffffff
            continue
        check(op in ('LDM','STM') and not f['count_minus_one'] and not f.get('start')
              and not f.get('selector'), 'expected single word')
        check(f['base'] in regs, 'missing base')
        a = regs[f['base']] + 4*f['offset_words']
        check(a % 4 == 0 and bank[0] <= a < bank[1], 'address outside bank')
        if op == 'LDM':
            regs[f['reg']] = fetch(mem, a, 1)[0]
        else:
            check(f['reg'] in regs, 'missing value')
            mem[a] = regs[f['reg']]
    raise ValueError('missing first barrier')


def execute_port(mem, address, length, port):
    check(0x67100 <= address and address+length <= 0x67400 and 32 <= length <= 256, 'bad FIFO')
    halves = fetch(mem, address, length//4)
    regs = {}
    descriptor = {}
    started = finished = False
    for i in range(0,len(halves),2):
        op,f = decode(halves[i] | halves[i+1]<<32)
        if op == 'NOP':
            continue
        if op == 'WAIT':
            check(started and not finished and f['disable']==0, 'bad port wait')
            finished = True
            continue
        check(not started, 'configuration after start')
        if op == 'LDI':
            check(f['eu']==0,'wrong port')
            descriptor[f['address']] = f['value']
            if f['address']==0:
                check(f['value']==1,'bad start')
                started = True
        elif op == 'LDM':
            check(port==3 and f==dict(base=0,reg=16,count_minus_one=1,offset_words=4,
                                     start=0,selector=0),'unexpected pointer')
            # Symbolic reference to the declared output. Never dereference a host pointer.
            regs.update({16:'Y.lo',17:'Y.hi'})
        elif op == 'MV':
            check(f==dict(eu=0,reg=16,count_minus_one=1,address=3,mask=0xffffffff)
                  and 16 in regs,'unexpected register transfer')
            descriptor.update({3:regs[16],4:regs[17]})
        else:
            raise ValueError('unsupported port word')
    check(finished,'unfinished port')
    return descriptor


def simulate(lanes):
    check(len(lanes)==2 and all(1<=len(l)<=512 for l in lanes),'expected two bounded lanes')
    mem = {}
    io = prefix(lanes[0],(0x67100,0x67400),mem)
    compute = prefix(lanes[1],(0x66000,0x66020),mem)
    check([decode(w)[0] for w in compute]==['BARRIER','EXIT'],'compute termination')
    check(len(io)>=6 and [decode(w)[0] for w in io[-4:]]==['WAIT','BARRIER','INTERRUPT','EXIT']
          and decode(io[-4])[1]['disable']==2,'IO termination')
    descriptors = {}
    config = {}
    unit = None
    check(decode(io[0])==('LDI',dict(eu=0,address=3,value=32)), 'expected one line')
    for word in io[1:-4]:
        op,f = decode(word)
        if op=='WAIT_AUTH':
            check(unit is None and f['units'] in (256,512),'bad authorization request')
            unit = f['units'].bit_length()
            continue
        check(op=='LDI' and f['eu']==unit,'target not in requested mask')
        a,v = f['address'],f['value']
        check(a in (0,67,68,70,71,73,74,82),'unknown unit field')
        config[a]=v
        if a==82:
            check(v in (2,4,8) and config.get(0)==0,'unknown port')
            port = v.bit_length()-1
            k = 64+3*port
            check(k in config and k+1 in config and port not in descriptors,'incomplete or duplicate FIFO')
            descriptors[port]=execute_port(mem,32*config[k],32*(1+config[k+1]),port)
    check(set(descriptors)=={1,2,3},'missing port')
    source,copy,target=(descriptors[p] for p in (1,2,3))
    check(source=={0:1,1:0,2:31,3:0,4:0x66000,9:0,10:0,11:0,12:0,13:0},'bad source line')
    check(copy=={0:1,1:0,2:1,3:0,4:0,5:0},'bad copy mode')
    check(target=={0:1,1:0,2:31,3:'Y.lo',4:'Y.hi',5:0,10:0,11:0,12:0,13:0,14:64},'bad output range')
    raw = struct.pack('<8I',*fetch(mem, source[4],8))
    values = struct.unpack('<8f',raw)
    check(all(map(math.isfinite,values)), 'nonfinite output')
    return dict(origin='sim',sdma=unit-9,bytes=raw.hex(),Y=values)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image',type=Path)
    args=parser.parse_args()
    with args.image.open() as fp:
        print(json.dumps(simulate(load(fp.read(32768)))))
