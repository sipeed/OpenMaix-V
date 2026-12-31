import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from tools import engine_audit,pair_audit
ROOT=Path(__file__).resolve().parents[1]/'data/timing'

class TimingTests(unittest.TestCase):
    def test_data(self):
        pairs=pair_audit.audit(ROOT/'head_pairs.txt')
        self.assertAlmostEqual(pairs['median_combined_saved_us'],1072.146,places=3)
        table=engine_audit.audit(ROOT/'probe.txt',['both','sdma_only','conv_only'],30)
        self.assertEqual(table['both minus conv_only']['positive'],30)
        self.assertEqual(engine_audit.audit(ROOT/'mlp.txt',['fused_mlp'],200)['fused_mlp']['p95_us'],689.792)

    def test_corrupt(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'times'
            raw=(ROOT/'probe.txt').read_text()
            for sample in [raw[:-12],raw.replace('slot 0','slot 1',1),raw.replace('531.812','331.812'),raw.replace('810.875','nan',1)]:
                p.write_text(sample)
                with self.assertRaises(ValueError):
                    engine_audit.audit(p,['both','sdma_only','conv_only'],30)
            p.write_text((ROOT/'head_pairs.txt').read_text().replace('bytes 40960','bytes 4096',1))
            with self.assertRaises(ValueError):pair_audit.audit(p)
