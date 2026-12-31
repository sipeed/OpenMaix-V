import tempfile
import unittest
from pathlib import Path
from story import attend, generate, norm, rotate


class StoryTest(unittest.TestCase):
    def test_grouped(self):
        keys = [0.]*32
        values = [float(i) for i in range(32)]
        result = attend([1.]*64,[(keys,values),(keys,[v+2 for v in values])])
        for head in range(8):
            start = (head//2)*8
            self.assertEqual(result[head*8:head*8+8],
                             [v+1 for v in values[start:start+8]])

    def test_rotation_and_norm(self):
        x = list(range(64))
        self.assertEqual(rotate(x,0),x)
        self.assertAlmostEqual(sum(v*v for v in rotate(x,7)),sum(v*v for v in x))
        self.assertEqual(norm([0.,0.],[2.,3.]),[0.,0.])

    def test_bad_model(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            with self.assertRaises(ValueError):
                generate(path,1)
            (path/"stories260K.bin").write_bytes(bytes(1056540))
            with self.assertRaisesRegex(ValueError,"SHA-256"):
                generate(path,1)
