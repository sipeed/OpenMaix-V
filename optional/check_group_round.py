"""Check signed g128 rounding consistency across vector, scalar, and device_sim references."""
import hashlib
import numpy as np
from .public_cases import bf16_bits
from .group_dot import dot
from .scalar_g128 import reference

# SHA256 of 128 little-endian FP32 results per matrix, in generator order.
EXPECTED = (
    '0bb201bd005e2c3e408c484e1e124f3b37b1aa0ff119603f40c764e56e31ac96',
    '025e03668b733d1c1bb997da76e670a34552be382a5810e7f1d5eeb88c2a9265',
    '90dc8b33c4caad1a8fb232373d0cf5a90518ce8ef6abe68d285d7602ce0e5e3e',
)

def examples():
    rng = np.random.Generator(np.random.PCG64(310912))
    for i in range(3):
        x = rng.uniform(1, 2, 128)
        x[32:48] *= 2**-12
        x[40] *= 2**-12
        x[120] *= 2**-17
        bits = bf16_bits(x)
        w = rng.integers(1, 8, (128, 128), dtype='i1')
        if i == 1:
            w = -w
        if i == 2:
            w = rng.integers(-8, 8, (128, 128), dtype='i1')
        packed = ((w[:, ::2] & 15) | (w[:, 1::2] << 4)).astype('u1')
        scales = rng.uniform(.01, .09, (128, 1)).astype('<f4')
        yield bits, w, packed, scales

def check(library=None, graph=False):
    if library:
        from .g128_cpu import Batch
        batch = Batch(library)
    if graph:
        from .low_precision import case
        from .device_sim import plan, evaluate
        program = plan(case('g128', 128, 120)[0])
    for i, (bits, w, packed, scales) in enumerate(examples()):
        x = (bits.astype('<u4') << 16).view('<f4')
        results = {'vector': dot(x, w.astype('d'), scales).tobytes(),
                   'scalar': reference(x, (packed, scales)).tobytes()}
        if graph:
            data = bits.tobytes() + packed.tobytes() + bytes(512) + scales.tobytes()
            results['graph'] = evaluate(program, data)
        if library:
            # Pad with seven zero groups to reach the batch API minimum K.
            results['batch'] = batch(np.pad(bits[None, :], ((0,0),(0,896))),
                                     np.pad(packed, ((0,0),(0,448))),
                                     np.pad(scales, ((0,0),(0,7)), constant_values=1)).tobytes()
        for name, raw in results.items():
            if hashlib.sha256(raw).hexdigest() != EXPECTED[i]:
                raise ValueError(f'case {i}, {name}: unexpected g128 result')

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--library')
    p.add_argument('--graph', action='store_true')
    args = p.parse_args()
    check(args.library, args.graph)
    print('3 cases, 384 outputs per path matched')
