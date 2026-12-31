"""Verify 2-slot SDMA/CONV double-buffered shared-X FP4 graphs against single-slot graphs."""
from pathlib import Path
import argparse
import numpy as np
from .shared_x import build
from .device_sim import plan, evaluate

SHAPES = (
    (5, 1, False), (5, 2, False), (5, 3, False), (5, 4, False), (5, 8, False),
    (8, 5, False), (8, 5, True), (19, 1, True), (19, 2, True),
)

def sample_input(passes, tiles, residual, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    x_part = rng.integers(0x3c00, 0x4200, size=passes * 512, dtype='<u2').tobytes()
    blocks = []
    for _ in range(4 * tiles * passes):
        codes = rng.integers(0, 256, size=32768, dtype='u1').tobytes()
        scales = rng.integers(0x30, 0x48, size=4096, dtype='u1').tobytes()
        blocks.append(codes + bytes(512) + scales)
    r_part = rng.uniform(-1.0, 1.0, size=512 * tiles).astype('<f4').tobytes() if residual else b''
    return x_part + b''.join(blocks) + r_part

def check(shapes=SHAPES, out=None):
    rows = []
    for idx, (passes, tiles, residual) in enumerate(shapes):
        single_img = build(passes, tiles, residual, double_buf=False)
        double_img = build(passes, tiles, residual, double_buf=True)
        p0 = plan(single_img)
        p1 = plan(double_img)
        if p0['size'] != p1['size']:
            raise ValueError(f'size mismatch on {(passes, tiles, residual)}')
        raw = sample_input(passes, tiles, residual, 20261231 + idx)
        y0 = evaluate(p0, raw)
        y1 = evaluate(p1, raw)
        if y0 != y1:
            raise ValueError(f'output mismatch on {(passes, tiles, residual)}')
        rows.append((passes, tiles, residual, len(single_img), len(double_img), len(y1)))
        if out is not None:
            name = f'linear{passes*512}' + (f'x{tiles}' if tiles > 1 else '') + ('r' if residual else '')
            sub = out / name
            sub.mkdir(parents=True)
            (sub / 'single.axmodel').write_bytes(single_img)
            (sub / 'double.axmodel').write_bytes(double_img)
            (sub / 'X.bin').write_bytes(raw)
            (sub / 'want_Y.bin').write_bytes(y1)
    return rows

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, help='Emit A/B single vs double-buffered test cases for widest shapes')
    p.add_argument('--all', action='store_true', help='Verify all 9 projection shapes')
    args = p.parse_args()
    targets = SHAPES if (args.all or args.out is None) else ((5, 8, False), (8, 5, True), (19, 2, True))
    for passes, tiles, res, s0, s1, out_b in check(targets, args.out):
        print(f'linear{passes*512}{"x"+str(tiles) if tiles>1 else ""}{"r" if res else ""}: single={s0}B double={s1}B out={out_b}B 0_diff')
