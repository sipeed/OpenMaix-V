import unittest,importlib.util,tempfile
from pathlib import Path

@unittest.skipUnless(importlib.util.find_spec('numpy'),'requires numpy')
class VLText(unittest.TestCase):
    def test_bounds(self):
        from optional.vl_text import packet,PROMPT,TextWeights,entries
        from optional.prompt_reference import request
        self.assertEqual(len(list(entries())),398)
        self.assertEqual(TextWeights.rope_theta,5000000)
        self.assertEqual(len(PROMPT),14)
        self.assertEqual(request(packet(115)),(115,PROMPT))
        for n in (0,116):
            with self.assertRaises(ValueError):packet(n)

    def test_reference(self):
        from optional.vl_audit import choices,packet,np
        with tempfile.TemporaryDirectory() as d:
            ref=Path(d)/'reference'
            a=np.zeros(14*36*2560+151936,'<f4')
            a[-151936+151645]=1
            a.tofile(ref)
            self.assertEqual(choices(packet(115),ref)['predictions'],[151645])
            with self.assertRaises(ValueError):choices(packet(1)[:-4]+bytes(4),ref)
            with ref.open('ab') as f:f.write(b'X')
            with self.assertRaises(ValueError):choices(packet(1),ref)
            a[0]=np.nan
            a.tofile(ref)
            with self.assertRaises(ValueError):choices(packet(1),ref)
            ref.write_bytes(b'')
            with self.assertRaises(ValueError):choices(packet(1),ref)
