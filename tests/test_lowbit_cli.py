import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from tools.lowbit import FORMATS


class ProjectionCLI(unittest.TestCase):
    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'cases'
            text = subprocess.check_output(
                [sys.executable, '-B', '-m', 'optional.check_lowbit', '--out', str(root)],
                cwd=Path(__file__).resolve().parents[1], text=True)
            pairs = [(f[0], int(f[1])) for f in map(str.split, text.splitlines())]
            expected = [(m, k) for m in ('s8', 'g128', 'g16', 'fp4')
                        for k in (128, 256, 512, 1024, 1536)]
            if 'fp8' not in FORMATS:
                self.assertCountEqual(pairs, expected)
                return
            expected += [('fp8', k) for k in (64, 128, 192)]
            self.assertCountEqual(pairs, expected)
            self.assertEqual((root/'fp8'/'X.bin').stat().st_size, 17664)
            self.assertEqual((root/'fp8'/'want_Y.bin').stat().st_size, 512)
