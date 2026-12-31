import unittest
from optional.proj_audit import audit,SHAPES

class TestProjAudit(unittest.TestCase):
    def test_strict(self):
        names=list(SHAPES)
        lines=[]
        for name,(k,t) in SHAPES.items():
            for i in range(23):
                for j in range(2):
                    m=('v2','super')[(i+j)%2]
                    us=(200 if m=='v2' else 120)+i
                    lines.append(f'pair {name} round {i} slot {j} mode {m} w_bytes {4*k*t*37376} out_bytes {2048*t} sync_us {us}.000')
        lines.append('proj_pairs_ok 230')
        log='\n'.join(lines)
        a=audit(log,names)
        for r in a.values():
            self.assertEqual((r['faster_pairs'],r['median_saved_us'],r['super']['p95_us']),(20,80,141))
        for bad in [lines[:-1],lines[1:],lines+[lines[1]],[lines[1]]+lines[1:],lines[::-1]]:
            with self.assertRaises(ValueError):audit('\n'.join(bad),names)
        for old,new in [('round 0','round 1'),('slot 0','slot 1'),('v2','super'),('200.000','nan'),
                        ('200.000','0.000'),('5980160','5980161'),('16384','16385'),('ok 230','ok 229')]:
            with self.assertRaises(ValueError):audit(log.replace(old,new,1),names)
