"""Assemble and link a portable teaching ISA. MVF1 is never submitted to a device."""
import argparse
import re
import struct
from pathlib import Path

# Fields beyond the operation number are specific to this exercise.
OPS = {
    "NOP": (0, ""), "LDI": (161, "ri"), "SYNC": (162, "si"),
    "WAIT": (163, "si"), "SLEEP": (164, "n"), "JUMP": (165, "p"),
    "BRANCH_Z": (166, "rp"), "LDM": (167, "ra"), "MV": (168, "rr"),
    "INTERRUPT": (169, "s"), "WAIT_AUTH": (170, "s"),
    "ADD": (171, "rri"), "STM": (172, "ra"), "EXIT": (173, ""),
    "BARRIER": (174, "s"), "SEMAPHORE": (175, "si")
}
NAMES = {v[0]: k for k, v in OPS.items()}
HEADER = struct.Struct("<4sII")
WORD = struct.Struct("<BBBBi")
LIMIT = 4096
LABEL = re.compile(r"[A-Za-z_][A-Za-z_0-9]{0,63}")


def validate(op, args, count):
    if op not in OPS or len(args) != len(OPS[op][1]):
        raise ValueError(f"bad instruction or operands: {op}")
    limits = dict(r=(0,15), i=(-2**31,2**31-1), a=(0,65535),
                  p=(0,count-1), n=(1,1000000), s=(0,255))
    for kind, x in zip(OPS[op][1], args):
        lo, hi = limits[kind]
        if type(x) is not int or not lo <= x <= hi:
            raise ValueError(f"{op} operand {kind} out of bounds: {x}")
    if op == "SEMAPHORE" and args[1] not in (-1,1):
        raise ValueError("use +1 to post, -1 to acquire")
    return op, tuple(args)


def link(*sources):
    """Resolve labels across units. Absolute targets are word offsets."""
    symbols, lines = {}, []
    for unit, text in enumerate(sources):
        for number, line in enumerate(text.splitlines(),1):
            src = line.partition("#")[0].strip()
            if not src:
                continue
            where = f"unit {unit} line {number}"
            if ":" in src:
                key, src = (s.strip() for s in src.split(":",1))
                if not LABEL.fullmatch(key) or key in symbols:
                    raise ValueError(f"{where}: duplicate or invalid label {key}")
                symbols[key] = len(lines)
            if src:
                lines.append((where, src.replace(",", " ").split()))
                if len(lines) > LIMIT:
                    raise ValueError("program too large")
    program = []
    for where, row in lines:
        op = row[0].upper()
        try:
            if op not in OPS or len(row)-1 != len(OPS[op][1]):
                raise ValueError("wrong operation or operand count")
            args = []
            for token, kind in zip(row[1:],OPS[op][1]):
                if kind == "r":
                    if not re.fullmatch(r"[rR][0-9]{1,2}", token):
                        raise ValueError("expected register")
                    args.append(int(token[1:]))
                elif kind == "p" and LABEL.fullmatch(token):
                    if token not in symbols:
                        raise ValueError("unknown label "+token)
                    args.append(symbols[token])
                else:
                    args.append(int(token,0))
            program.append(validate(op,args,len(lines)))
        except ValueError as exc:
            raise ValueError(f"{where}: {exc}") from exc
    if not program:
        raise ValueError("empty program")
    return tuple(program)


def encode(program):
    size = len(program)
    if not 1 <= size <= LIMIT:
        raise ValueError("bad length")
    out = bytearray(HEADER.pack(b"MVF1",size,0))
    for op,args in program:
        validate(op,args,size)
        slots = [0,0,0,0]
        for j,(kind,v) in enumerate(zip(OPS[op][1],args)):
            slots[j if kind in "rs" else 3] = v
        out.extend(WORD.pack(OPS[op][0],*slots))
    return bytes(out)


def decode(raw):
    if len(raw)<HEADER.size:
        raise ValueError("truncated header")
    magic,n,reserved=HEADER.unpack_from(raw)
    if magic!=b"MVF1" or reserved or not 1<=n<=LIMIT or len(raw)!=HEADER.size+n*8:
        raise ValueError("invalid MVF1 header or size")
    result=[]
    for code,*slots in WORD.iter_unpack(raw[HEADER.size:]):
        if code not in NAMES:
            raise ValueError("unknown operation")
        op=NAMES[code]
        args=[slots[j if kind in "rs" else 3] for j,kind in enumerate(OPS[op][1])]
        result.append(validate(op,args,n))
    if encode(result)!=raw:
        raise ValueError("nonzero reserved fields")
    return tuple(result)


def listing(program):
    for op,args in program:
        yield " ".join([op]+[("r" if kind=="r" else "")+str(x)
                               for kind,x in zip(OPS[op][1],args)])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path,nargs="+")
    cli.add_argument("-o",type=Path)
    cli.add_argument("--disassemble",action="store_true")
    a=cli.parse_args()
    try:
        if a.disassemble:
            if len(a.source)!=1 or a.o:
                cli.error("disassembly takes one file and prints to stdout")
            print(*listing(decode(a.source[0].read_bytes())),sep="\n")
        else:
            raw=encode(link(*(p.read_text(encoding="utf8") for p in a.source)))
            with (a.o or Path("example.mvf")).open("xb") as stream:
                stream.write(raw)
    except (OSError,ValueError) as exc:
        cli.error(str(exc))
