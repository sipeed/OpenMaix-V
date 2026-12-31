"""Compile one FP32 line to dispatcher code. No device access.
Field definitions: docs/opcodes.md.
"""
from .dispatch import assemble
import argparse
import json
import struct
import math
from pathlib import Path

DATA = 0x66000
FIFO = 0x67000


def config(address, value, unit=0):
    return f'LDI eu={unit} address={address} value={value}'


def assign(reg, value):
    return f'ADD target={reg} immediate={value}'


def store(reg, byte):
    if not (DATA <= byte < DATA + 32 or FIFO + 256 <= byte < FIFO + 1024) or byte % 4:
        raise ValueError('store outside scratch')
    return f'STM base=0 reg={reg} offset_words={byte//4}'


def stream(port):
    if port == 1:
        # Read one complete, initialized line of local data.
        seq = [config(2, 31), config(3, 0), config(4, DATA)]
        seq.extend(config(i, 0) for i in range(9, 14))
    elif port == 2:
        seq = [config(2, 1)] + [config(i, 0) for i in (3, 4, 5)]
    elif port == 3:
        # Output pointer supplied by the runtime, with zero displacement.
        seq = ['LDM base=0 reg=16 count_minus_one=1 offset_words=4',
               'MV reg=16 eu=0 address=3 count_minus_one=1 mask=4294967295',
               config(2, 31), config(5, 0), config(14, 64)]
        seq.extend(config(i, 0) for i in range(10, 14))
    else:
        raise ValueError('unknown port')
    seq.extend([config(1, 0), config(0, 1), 'WAIT disable=0'])
    return assemble('\n'.join(seq + ['NOP'] * (-len(seq) % 4)))


def link(unit):
    setup = [assign(0, 0)]
    run = [f'WAIT_AUTH units={1 << (unit-1)}', config(0, 0, unit)]
    for port in (1, 2, 3):
        address = FIFO + 256 * port
        words = stream(port)
        if not 0 < len(words) <= 32 or len(words) % 4:
            raise ValueError('invalid stream length')
        for j, word in enumerate(words):
            for half, val in enumerate((word & 0xffffffff, word >> 32)):
                setup.extend([assign(10, val), store(10, address + 8*j + 4*half)])
        run.extend([config(64+3*port, address//32, unit),
                    config(65+3*port, len(words)//4-1, unit), config(82, 1 << port, unit)])
    return setup + ['BARRIER', config(3, 32)] + run + ['WAIT disable=2', 'BARRIER', 'INTERRUPT', 'EXIT']


def compile_kernel(spec):
    if not isinstance(spec, dict) or set(spec) != {'sdma', 'start', 'power_step', 'read', 'nop'}:
        raise ValueError('expected sdma, start, power_step, read, nop')
    u, x, step, read, nop = (spec[k] for k in ('sdma', 'start', 'power_step', 'read', 'nop'))
    if any(type(i) is not int for i in (u, step, read)) or u not in (0, 1) or not 0 <= read < 8:
        raise ValueError('invalid unit or word')
    if type(x) not in (int, float) or not 2**-32 <= x <= 2**32 or not -8 <= step <= 8 or type(nop) is not bool:
        raise ValueError('invalid initial value, exponent step or nop')
    bits, = struct.unpack('<I', struct.pack('<f', x))
    data = [assign(0, 0), assign(12, bits)]
    if nop:
        data.append('NOP')
    for i in range(8):
        data += [store(12, DATA + i*4), f'ADD mode=1 target=12 immediate={(step<<23)&0xffffffff}']
    data += [f'LDM base=0 reg=13 offset_words={DATA//4+read}', store(13, DATA+28),
             'BARRIER', 'BARRIER', 'EXIT']
    return tuple(assemble('\n'.join(lane)) for lane in (link(9+u), data))


def dump(program):
    return json.dumps({'format':'OpenMaix.line.1', 'lanes':[[f'{word:016x}' for word in lane] for lane in program]},indent=1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.source.stat().st_size > 4096:
        parser.error('source too large')
    text = dump(compile_kernel(json.loads(args.source.read_text())))
    with args.output.open('x') as fp:
        fp.write(text+'\n')
