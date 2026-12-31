import struct,unittest
from types import SimpleNamespace
from optional.short_prompt import encode,decode

class Prompt(unittest.TestCase):
    def encode(self,question,add_special_tokens):
        self.assertFalse(add_special_tokens)
        return SimpleNamespace(ids=[44]*len(question))
    def decode(self,ids,skip_special_tokens):
        self.assertTrue(skip_special_tokens)
        return ids
    def test_limits(self):
        request=encode(self,'a'*116,1)
        self.assertEqual(len(request),516)
        self.assertEqual(struct.unpack('<4I',request[:16]),(1,151644,872,198))
        for s,m in [('x',0),('x'*116,2),('x'*117,1),(' ',1)]:
            with self.assertRaises(ValueError):encode(self,s,m)
    def test_decode(self):
        lines='position 0 calls 4 us 33 predicted -1\nposition 1 calls 5 us 44 predicted 151645\ngeneration prompt 2 predicted 1 stop eos\n'
        self.assertEqual(decode(self,lines),[151645])
        self.assertEqual(decode(self,lines.replace('151645','10').replace('eos','limit')),[10])
        for bad in [lines.replace('eos','limit'),lines.replace('position 1','position 0'),lines.split('generation')[0]]:
            with self.assertRaises(ValueError):decode(self,bad)
    def test_early_stop(self):
        lines='position 0 calls 4 us 33 predicted 151643\nposition 1 calls 5 us 44 predicted 10\ngeneration prompt 1 predicted 2 stop limit\n'
        for bad in [lines,lines.replace('1 predicted 2','0 predicted 3'),lines.replace('151643','151936')]:
            with self.assertRaises(ValueError):decode(self,bad)
    def test_packet(self):
        from optional.prompt_reference import request
        packet=struct.pack('<II',128,123)
        self.assertEqual(request(packet),(128,[123]))
        for bad in [packet[:4],packet+b'a',packet+b'aaaa',struct.pack('<II',1,151936),struct.pack('<II',0,9)]:
            with self.assertRaises(ValueError):request(bad)
    def test_order(self):
        import tempfile
        import numpy as np
        from pathlib import Path
        from optional.prompt_reference import collect
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            (path/'input.json').write_text('[11,12]')
            for j in range(36):
                a=np.zeros((2,2560),'<f4')
                a[:,0]=[j,100+j]
                np.save(path/f'0_layer{j}.npy',a)
            scores=np.zeros(151936,'<f4')
            scores[151645]=10
            np.save(path/'0_logits.npy',scores)
            states,logits=collect(path,struct.pack('<III',2,11,12))
            self.assertEqual(logits,scores.tobytes())
            x=np.frombuffer(states,'<f4').reshape(2,36,2560)
            self.assertEqual(x[1,35,0],135)
            self.assertEqual(x[0,1,0],1)
            with self.assertRaises(ValueError):list(collect(path,struct.pack('<III',2,12,11)))
