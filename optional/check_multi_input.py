"""Verify multi-input zero-copy (X, W, optional R -> Y) double-buffered FP4 graphs."""
from pathlib import Path
import argparse
from .shared_x import build, build_multi
from .device_sim import plan, evaluate, plan_multi, evaluate_multi
from .check_double_buf import SHAPES, sample_input

def split_inputs(raw, passes, tiles, residual):
    x_bytes = passes * 1024
    w_bytes = 4 * tiles * passes * 37376
    tensors = {'X': raw[:x_bytes], 'W': raw[x_bytes:x_bytes + w_bytes]}
    if residual:
        tensors['R'] = raw[x_bytes + w_bytes:]
    return tensors

def check(shapes=SHAPES, out=None):
    rows = []
    for idx, (passes, tiles, residual) in enumerate(shapes):
        single_img = build(passes, tiles, residual, double_buf=False)
        multi_img = build_multi(passes, tiles, residual)
        p0 = plan(single_img)
        pm = plan_multi(multi_img)
        raw = sample_input(passes, tiles, residual, 20261231 + idx)
        tensors = split_inputs(raw, passes, tiles, residual)
        y0 = evaluate(p0, raw)
        ym = evaluate_multi(pm, tensors)
        if y0 != ym:
            raise ValueError(f'multi-input output mismatch on {(passes, tiles, residual)}')
        rows.append((passes, tiles, residual, len(single_img), len(multi_img), len(ym)))
        if out is not None:
            name = f'linear{passes*512}' + (f'x{tiles}' if tiles > 1 else '') + ('r' if residual else '')
            sub = out / name
            sub.mkdir(parents=True)
            (sub / 'single.axmodel').write_bytes(single_img)
            (sub / 'multi.axmodel').write_bytes(multi_img)
            (sub / 'X_packed.bin').write_bytes(raw)
            for k, v in tensors.items():
                (sub / f'{k}.bin').write_bytes(v)
            (sub / 'want_Y.bin').write_bytes(ym)
    return rows

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, help='Emit multi-input A/B cases for board verification')
    p.add_argument('--all', action='store_true', help='Verify all 9 projection shapes')
    args = p.parse_args()
    targets = SHAPES if (args.all or args.out is None) else ((5, 8, False), (8, 5, True), (19, 2, True))
    for passes, tiles, res, s0, sm, out_b in check(targets, args.out):
        ins = 'X,W,R' if res else 'X,W'
        print(f'linear{passes*512}{"x"+str(tiles) if tiles>1 else ""}{"r" if res else ""} ({ins}): single={s0}B multi={sm}B out={out_b}B 0_diff')
