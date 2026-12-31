import unittest
import importlib.util
from pathlib import Path
from tools.graphc import compile_source

class Graph(unittest.TestCase):
    def test_parameter(self):
        text='input a f32 $N\nmul z a a\nreturn a z'
        self.assertEqual(compile_source(text,['N=64'])[2:],(256,512))
        for defs in ([],['N=0'],['N=1'],['N=64','N=32'],['N=64','M=8']):
            with self.assertRaises(ValueError):
                compile_source(text,defs)
    def test_shapes(self):
        for bad in ('add z a b','mul z a c','project z a b b','fma z a a','mul a a a','sum z c'):
            with self.assertRaises(ValueError):
                compile_source('input a f32 64\ninput b f32 128\ninput c bf16 64\n'+bad+'\nreturn z')
    def test_outputs(self):
        for bad in ('','return x','return z z','return a\nreturn z'):
            with self.assertRaises(ValueError):
                compile_source('input a f32 64\nmul z a a\n'+bad)

    @unittest.skipUnless(all(importlib.util.find_spec(x) for x in ('flatbuffers','onnx','numpy')),'optional packages')
    def test_examples(self):
        from optional.check_graph import check_graph
        for name in ('residual','vector'):
            check_graph(name,128)
