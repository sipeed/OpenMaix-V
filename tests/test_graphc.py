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

    def test_view_diagnostics(self):
        # Intervening tensor named in noncontiguous view error
        src = 'input a f32 8\ninput b f32 8\nmul x a a\nmul gap b b\nmul y b b\nview v 0 16 x y\nreturn v'
        with self.assertRaises(ValueError) as cm:
            compile_source(src)
        self.assertIn('noncontiguous view', str(cm.exception))
        self.assertIn('intervening: gap(32B)', str(cm.exception))

        # Duplicate source named
        dup = 'input a f32 8\nmul x a a\nview v 0 16 x x\nreturn v'
        with self.assertRaises(ValueError) as cm:
            compile_source(dup)
        self.assertIn('noncontiguous view', str(cm.exception))
        self.assertIn('duplicate source x', str(cm.exception))

        # Out-of-order sources named
        rev = 'input a f32 8\ninput b f32 8\nview v 0 16 b a\nreturn v'
        with self.assertRaises(ValueError) as cm:
            compile_source(rev)
        self.assertIn('noncontiguous view', str(cm.exception))
        self.assertIn('precedes b', str(cm.exception))

        # Dtype mismatch named
        dt = 'input a f32 8\ninput b bf16 16\nview v 0 8 a b\nreturn v'
        with self.assertRaises(ValueError) as cm:
            compile_source(dt)
        self.assertIn('dtype mismatch', str(cm.exception))

        # Bounds error prints requested vs available bytes
        oob = 'input a f32 8\nview v 0 16 a\nreturn v'
        with self.assertRaises(ValueError) as cm:
            compile_source(oob)
        self.assertIn('view bounds', str(cm.exception))
        self.assertIn('exceeds 32B', str(cm.exception))

    def test_fuse_safety_and_invariants(self):
        from tools.fuse import fuse_tables
        # Dependent activations must NOT fuse
        dep = (
            'input x f32 8\ninput t u8 1728\n'
            'mul a x x\nexp2 y1 a t\nmul b y1 y1\nexp2 y2 b t\nreturn y1 y2'
        )
        self.assertEqual(fuse_tables(dep), dep)
        # Different tables must NOT fuse
        diff_tbl = (
            'input x f32 8\ninput t1 u8 1728\ninput t2 u8 1728\n'
            'mul a x x\nmul b x x\nexp2 y1 a t1\nexp2 y2 b t2\nreturn y1 y2'
        )
        self.assertEqual(fuse_tables(diff_tbl), diff_tbl)
        # Independent activations sharing one table DO fuse and compile cleanly
        twin = (Path(__file__).resolve().parents[1] / 'examples' / 'flow' / 'twin.omk').read_text()
        fused = fuse_tables(twin)
        self.assertEqual(fused.count('exp2 '), 1)
        self.assertEqual(compile_source(twin)[2:], compile_source(twin, fuse=True)[2:])

    @unittest.skipUnless(all(importlib.util.find_spec(x) for x in ('flatbuffers','onnx','numpy')),'optional packages')
    def test_fuse_byte_exact_and_cheaper(self):
        import numpy as np
        from optional.graph import build
        from optional.parallel_graph import build as replicate
        from optional.device_sim import plan, evaluate
        from optional.graph_trace import trace
        from optional.table_norm import source as tn_source, extra as tn_extra
        from optional.fraction import table as frac_table

        # 1. twin.omk (1-core and 4-core)
        twin = (Path(__file__).resolve().parents[1] / 'examples' / 'flow' / 'twin.omk').read_text()
        b0 = build(twin, fuse=False)
        b1 = build(twin, fuse=True)
        t0, t1 = trace(b0), trace(b1)
        self.assertEqual(t0['cores'][0]['table_bytes'], 3424)
        self.assertEqual(t1['cores'][0]['table_bytes'], 1712)
        self.assertLess(t1['span'], t0['span'])

        rng = np.random.default_rng(2027)
        p0, p1 = plan(b0), plan(b1)
        tbl = frac_table('exp2') + bytes(16)
        for _ in range(5):
            arr = rng.normal(0.0, 1.5, size=168).astype('<f4')
            arr[144:152] = rng.uniform(0.1, 0.5, size=8).astype('<f4')
            arr[160:168] = rng.uniform(0.05, 1.0, size=8).astype('<f4')
            x = arr.tobytes() + tbl
            self.assertEqual(evaluate(p0, x), evaluate(p1, x))

        # 2. table_norm rot2 & value2 (preserves existing multi-source views + saves 2 table loads/core)
        for name in ('rot2', 'value2'):
            src = tn_source(name)
            m0 = replicate(src, 4, fuse=False)
            m1 = replicate(src, 4, fuse=True)
            tr0, tr1 = trace(m0), trace(m1)
            self.assertEqual(tr0['cores'][0]['table_bytes'] - tr1['cores'][0]['table_bytes'], 3424)
            self.assertLess(tr1['span'], tr0['span'])
