import tempfile
from pathlib import Path
import unittest
import struct
from compare_story import TARGET, compare, matrix


class Scores(unittest.TestCase):
    def test_ranking(self):
        x = [[float(j==i) for j in range(512)] for i in TARGET]
        y = [a.copy() for a in x]
        y[1][0] = 1.5
        y[3][0] = .5
        r = compare(x,y)
        self.assertEqual(r["matches"],7)
        self.assertEqual(r["max_abs"],1.5)
        self.assertFalse(r["rows"][3]["stable_by_bound"])
        with self.assertRaises(ValueError):
            compare(y,x)

    def test_size_and_finiteness(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"output"
            for s in [bytes(1),bytes(16385),struct.pack("<f",float("nan"))+bytes(16380)]:
                path.write_bytes(s)
                with self.assertRaises(ValueError):
                    matrix(path,"f")
            path.write_bytes(bytes(8192))
            self.assertEqual(len(matrix(path,"e")),8)
