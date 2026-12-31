import struct
import unittest
from tools.readback import run


class Readback(unittest.TestCase):
    def test_each_word_can_replace_last(self):
        for i in range(8):
            self.assertEqual(run(i), struct.pack("<8f", 1, 2, 4, 8, 16, 32, 64, 2**i))

    def test_bad_index(self):
        for bad in (-1, 8, 1.0, True):
            with self.assertRaises(ValueError):
                run(bad)
