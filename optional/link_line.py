"""Build and verify OpenMaix line fixtures offline. Never submits a graph."""
import argparse
import hashlib
import json
import struct
from pathlib import Path
from .link_pair import wrap
from tools.linec import compile_kernel
from tools.linesim import simulate

# Local build records, identical bytes to the files used in the four board checks.
CHECKS = {
    (0,0,False): '76b34a66963b8eefe00ebc9654c5e784',
    (0,0,True): '4adb475125a63fddab08742c9e74a26b',
    (0,1,True): '47ba733212fe49582363f28835a835a5',
    (1,0,False): '134d2681665d4789c82b763832bbfba0',
}


def build(spec):
    program = compile_kernel(spec)
    result = simulate(program)
    x, = struct.unpack('<f', struct.pack('<f',spec['start']))
    expected = [x * 2.0**(j*spec['power_step']) for j in (*range(7),spec['read'])]
    if result['Y'] != tuple(expected):
        raise ValueError('reference mismatch')
    return wrap(program,output_count=8)


def verify():
    for (sdma,read,nop),digest in CHECKS.items():
        spec = dict(sdma=sdma,start=1,power_step=1,read=read,nop=nop)
        data = build(spec)
        if hashlib.md5(data).hexdigest() != digest:
            raise ValueError('fixture mismatch, check flatbuffers==25.2.10')
        print('matched',digest,len(data),json.dumps(spec))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--source',type=Path)
    parser.add_argument('--out',type=Path)
    args = parser.parse_args()
    if args.verify:
        if args.source or args.out:
            parser.error('verify does not write files')
        verify()
    else:
        if not args.source or not args.out:
            parser.error('supply --source and --out or use --verify')
        if args.source.stat().st_size>4096:
            parser.error('source too large')
        data = build(json.loads(args.source.read_text()))
        with args.out.open('xb') as f:
            f.write(data)
        print(hashlib.sha256(data).hexdigest(),len(data))
