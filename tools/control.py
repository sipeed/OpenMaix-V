"""Bit layout checks on synthetic dispatcher words, independent of the MVF1 format."""
import argparse
import json
from .flowasm import OPS,NAMES

# Inclusive bit intervals, least significant bit numbered zero.
# Bit intervals from public field references documented in docs/opcodes.md (21/21 encoding checks across all 16 classes + 15 custom vectors for 6 core classes; hardware execution unconfirmed).
# An unnamed bit is preserved, never guessed to be a new field.
LAYOUT = {
    "LDI":"eu:8-12 address:16-23 value:32-63",
    "SYNC":"wait:8 source:15-20 upper:21 indirect:22 base:24-29 index:32-40 shared:41 value:48-63",
    "WAIT":"disable:8-15",
    "SLEEP":"delay_minus_one:32-63",
    "JUMP":"forward:8 mode:9 reg:15-20 offset:32-63",
    "BRANCH_Z":"reg:15-20 offset:32-63",
    "LDM":"count_minus_one:8-13 base:15-20 start:23 reg:24-29 selector:30-31 offset_words:32-63",
    "STM":"count_minus_one:8-13 base:15-20 reg:24-29 offset_words:32-63",
    "MV":"eu:8-12 count_minus_one:13-17 address:18-25 reg:26-31 mask:32-63",
    "WAIT_AUTH":"units:8-23",
    "ADD":"mode:8-9 source:15-20 target:24-29 immediate:32-63",
    "SEMAPHORE":"mode:8 base:24-29 index:32-40 shared:41",
    "NOP":"","EXIT":"","INTERRUPT":"","BARRIER":""
}


def _layout(op):
    if op not in LAYOUT:
        raise ValueError("unknown operation")
    for item in LAYOUT[op].split():
        name,interval=item.split(":")
        edges=interval.split("-")
        low,high=int(edges[0]),int(edges[-1])
        yield name,low,(1<<(high-low+1))-1


def bounded(x,maximum):
    if type(x) is not int or not 0<=x<=maximum:
        raise ValueError(f"expected unsigned integer in 0..{maximum}")
    return x


SCHEMAS={op:tuple(_layout(op)) for op in LAYOUT}
MASKS={op:255+sum(m<<k for _,k,m in row) for op,row in SCHEMAS.items()}


def fields(op):
    if op not in SCHEMAS:
        raise ValueError("unknown operation")
    return SCHEMAS[op]


def pack(op,values,other=0):
    if op not in LAYOUT or not isinstance(values,dict):
        raise ValueError("expected a known name and field dictionary")
    word=OPS[op][0]
    left=values.copy()
    for key,lo,mask in fields(op):
        if key not in left:
            raise ValueError("missing "+key)
        word |= bounded(left.pop(key),mask)<<lo
    if left or bounded(other,2**64-1)&MASKS[op]:
        raise ValueError("unknown field or overlapping bits")
    return word|other


def unpack(word):
    op=NAMES.get(bounded(word,2**64-1)&255)
    if op is None:
        raise ValueError("unrecognized low byte")
    values={k:(word>>lo)&mask for k,lo,mask in fields(op)}
    return dict(op=op,values=values,other=word&~MASKS[op])


def eu_name(number):
    bounded(number,15)
    if number in (0,15):
        return "dispatcher" if number==0 else "CF0"
    for start,end,name in [(1,4,"CONV"),(5,8,"TENG"),(9,10,"SDMA"),(11,14,"DAU")]:
        if start<=number<=end:
            return name+str(number-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["pack","unpack","layout"])
    p.add_argument("item")
    a=p.parse_args()
    try:
        if a.command=="unpack":
            print(json.dumps(unpack(int(a.item,0))))
        elif a.command=="pack":
            print(f"0x{pack(**json.loads(a.item)):016x}")
        else:
            print(json.dumps({key:[lo,mask.bit_length()] for key,lo,mask in fields(a.item)}))
    except (TypeError,ValueError) as exc:
        p.error(str(exc))
