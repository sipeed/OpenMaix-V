import unittest

class TableNormalization(unittest.TestCase):
    def test_inputs(self):
        try:
            from optional.table_norm import source,extra,replicate,transform
            from optional.device_sim import parse
        except ModuleNotFoundError as e:
            if e.name not in ('numpy','onnx','flatbuffers'):raise
            self.skipTest(e.name)
        for name,size,out in [('rms',24032,10240),('rot2',24448,8192),('value2',162304,8192)]:
            text=source(name)
            self.assertNotIn('sqrt ',text)
            self.assertNotIn('recip ',text)
            self.assertEqual(len(extra(name)),3488)
            blob=replicate(text,1 if name=='rms' else 4)
            self.assertEqual(parse(blob)[1:3],(size,out))
        with self.assertRaises(ValueError):transform('return X','rms')
