"""Single-row FP8 projection through the compiler and host simulator."""
import unittest

import numpy as np

from optional.check_lowbit import build
from optional.device_sim import plan, evaluate
from optional.public_cases import bf16_bits


class FP8Tile(unittest.TestCase):
    def test_integral_products(self):
        for k in (64, 128, 192):
            with self.subTest(k=k):
                image = build('fp8', k, None)
                rng = np.random.default_rng(11)
                w = rng.integers(-4, 5, (128, k), dtype='i2')
                x = rng.integers(-6, 7, k, dtype='i2')
                codes = np.array([0, 56, 64, 68, 72], 'u1')[abs(w)] + 128*(w < 0)
                s = (np.arange(128, dtype='<f4') + 128)/256
                data = (bf16_bits(x.astype('f')).tobytes() + codes.astype('u1').tobytes()
                        + bytes(512) + s.tobytes())
                self.assertEqual(evaluate(plan(image), data), ((w @ x)*s).astype('<f4').tobytes())

    def test_round_before_scale(self):
        x = np.zeros(128, dtype='<f4')
        x[:16], x[-1] = 1, 2**-20
        data = (bf16_bits(x).tobytes() + bytes([56])*16384 + bytes(512)
                + np.full(128, 0.7, dtype='<f4').tobytes())
        self.assertEqual(evaluate(plan(build('fp8', 128, None)), data), bytes.fromhex('33333341')*128)
