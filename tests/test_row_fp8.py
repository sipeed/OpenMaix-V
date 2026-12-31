import unittest
import numpy as np

from optional.row_fp8 import pack, project


class RowProjection(unittest.TestCase):
    def test_nearest_even_and_zero_row(self):
        codes, scales = pack([[240, 1.0625, 1.1875], [-120, -0.5, 0], [0, 0, 0]])
        np.testing.assert_array_equal(scales, [1, 0.5, 1])
        np.testing.assert_array_equal(codes, [[119, 56, 58], [247, 184, 0], [0, 0, 0]])

    def test_channel_order_and_subnormal_weight(self):
        c = np.array([[56, 0], [0, 184], [1, 56]], dtype='u1')
        y = project([2, 3], c, [0.5, 1, 2])
        np.testing.assert_array_equal(y, [1, -3, 6 + 2**-7])

    def test_unscaled_rounding_and_tail(self):
        # 16 + 2**-20 is a midpoint. FP32 rounds to 16 before multiplying.
        x = np.zeros(172, dtype='f')
        x[:16] = 1
        x[-1] = 2**-20
        c = np.full((1, 172), 56, dtype='u1')
        self.assertEqual(project(x, c, [0.7]).view('<u4')[0], 0x41333333)
        late = np.float32((16 + 2**-20) * float(np.float32(0.7)))
        self.assertEqual(late.view('<u4'), 0x41333334)

    def test_invalid_inputs(self):
        for w in ([], [[]], [[np.inf]], [[np.nan]]):
            with self.assertRaises(ValueError):
                pack(w)
        c = np.array([[56, 56]], dtype='u1')
        for x, w, s in [([1], c, [1]), ([1, 2], c.T, [1]), ([1, 2], c, [[1]]),
                        ([1, 2], c.astype('i'), [1]), ([1, 2], c, [np.inf]),
                        ([1, np.nan], c, [1]), ([1, 2], np.array([[127, 56]], 'u1'), [1])]:
            with self.assertRaises(ValueError):
                project(x, w, s)
