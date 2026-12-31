import unittest
from pathlib import Path

class Schedule(unittest.TestCase):
    def setUp(self):
        try:from optional.full_timing import summarize
        except ModuleNotFoundError as e:
            if e.name!='numpy':raise
            self.skipTest(e.name)
        self.audit=summarize
        self.log=(Path(__file__).resolve().parents[1]/'data/qwen/grouped_host.log').read_text()

    def test_complete(self):
        d=self.audit(self.log)
        self.assertEqual(d['calls'],60872)
        self.assertEqual(len(d['positions_ms']),31)
        self.assertAlmostEqual(d['total_ms'],d['first_prediction_ms']+d['following_seven_ms'])

    def test_reject(self):
        for before,after in [('verified_bytes 16289792','verified_bytes 0'),('position 0 calls 1944','position 0 calls 1'),
                             ('position 30','position 29'),('rms 2240','rms 42'),('predicted 151645','predicted 0'),
                             ('projection_flushes 24036','projection_flushes 24037'),('init_us ','init_us nan ')]:
            self.assertIn(before,self.log)
            with self.assertRaises(ValueError):self.audit(self.log.replace(before,after))

    def test_measured_is_not_verified(self):
        rows=[f'compare {i} {j} 0 0 1 0' for i in range(31) for j in range(36+int(i>=23))]
        rows[36]='compare 1 0 1 1e-8 1 1e-7'
        trial=self.log.replace('verified_bytes','compared_bytes')+'\n'+'\n'.join(rows)
        r=self.audit(trial)
        self.assertEqual((r['validation'],r['rows_different'],r['values_different']),('measured',1,1))
        self.assertEqual(r['first_difference']['position'],1)
        for bad in [trial.replace('compared_bytes','verified_bytes'),trial.replace('1e-8','nan'),
                    trial.replace('compare 1 0 ','compare 1 1 '),trial.rsplit('\n',1)[0]]:
            with self.assertRaises(ValueError):self.audit(bad)

    def test_parts(self):
        d=self.audit(self.log)
        rest=d['other_ms']*1000
        log=self.log+f'\nparts_us pack 0 flush 0 guards 0 readback 0 compare 0 other {rest:.1f}\n'
        self.assertAlmostEqual(self.audit(log)['parts_ms']['other'],d['other_ms'],places=3)
        for bad in (log.replace('pack 0','pack 60'),log.replace('flush 0','flush nan'),log.replace('guards 0','pack 0')):
            with self.assertRaises(ValueError):self.audit(bad)

    def test_wide_projection_schedule(self):
        # Reuse timings only as placeholders. This is a synthetic counter test.
        src=Path(__file__).resolve().parents[1]/'data/qwen/table_device.txt'
        log=src.read_text().replace('calls 1332 ','calls 1044 ').replace('calls 1408 ','calls 1083 ')
        log=log.replace('24036 bytes 209915904','14812 bytes 127262720')
        for key,n in [('linear2560x4',11752),('linear4096x2',1116),('linear4096x3',1116),('linear9728',5580)]:
            log=log.replace(f'{key} {n} sync_us',f'{key} {1116 if key=="linear9728" else 0} sync_us')
        log+='linear2560x8 5876 sync_us 0.0\nlinear4096x5 1116 sync_us 0.0\nlinear9728x2 2232 sync_us 0.0\n'
        self.assertEqual(self.audit(log)['calls'],32676)
        for a,b in [('14812','24036'),('5876','5875'),('calls 1083','calls 1408')]:
            with self.assertRaises(ValueError):self.audit(log.replace(a,b))

    def test_strict_generate(self):
        from optional.qwen_audit import EXPECTED
        case=dict(prompt_count=24,limit=9,predictions=list(EXPECTED))
        with self.assertRaises(ValueError):self.audit(self.log,case)
        log=self.log+'\ngeneration prompt 24 predicted 8 stop eos\n'
        r=self.audit(log,case)
        self.assertEqual(r['verified_bytes'],16289792)
        self.assertAlmostEqual(r['following_content_per_s'],self.audit(self.log)['following_six_without_end_per_s'])
        for bad in [dict(limit=7),dict(limit=106),dict(prompt_count=1),dict(predictions=[151645,12]),dict(predictions=[-1])]:
            with self.assertRaises(ValueError):self.audit(log,dict(case,**bad))
        for bad in ['eos','choice','wrong length']:
            with self.assertRaises(ValueError):self.audit(log.replace('stop eos','stop limit') if bad=='eos'
                else log.replace('predicted 785','predicted 10') if bad=='choice'
                else log.replace('16289792','976384'),case)

    def test_folded(self):
        src=Path(__file__).resolve().parents[1]/'data/qwen/table_device.txt'
        log=src.read_text().replace('calls 1332 ','calls 1260 ').replace('calls 1408 ','calls 1336 ')
        log=log.replace('add 2232 sync_us','add 0 sync_us')
        for key,n in [('linear4096x2',1116),('linear4096x3',1116),('linear9728',5580)]:
            log=log.replace(f'{key} {n} sync_us',f'{key} 0 sync_us')
            log+=f'{key}r {n} sync_us 0.0\n'
        with self.assertRaises(ValueError):self.audit(log)
        log+='residual_flushes 7812 bytes 22855680\n'
        self.assertEqual(self.audit(log)['calls'],39668)
        for bad in ['7812','22855680','linear9728r 5580']:
            with self.assertRaises(ValueError):self.audit(log.replace(bad,'0'))

    def test_recorded_strict_schedules(self):
        import json
        root=Path(__file__).resolve().parents[1]
        city=json.loads((root/'examples/qwen-city.json').read_text())
        for name,count in [('wide_host.log',32676),('fold_host.log',39668),('both_host.log',30444),
                           ('city_host.log',58264),('city_wide_host.log',45399),('city_device.txt',58264)]:
            x=self.audit((root/'data/qwen'/name).read_text(),city if name.startswith('city') else None)
            self.assertEqual(x['calls'],count)
            self.assertEqual(x['validation'],'byte_exact')
