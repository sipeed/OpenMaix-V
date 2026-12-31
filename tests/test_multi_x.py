import unittest

class TestMulti(unittest.TestCase):
    def test_tiles(self):
        try:from optional.shared_x import build,plan
        except ModuleNotFoundError as e:
            if e.name not in ("numpy","onnx","flatbuffers"):raise
            self.skipTest(e.name)
        for k,t in ((5,2),(5,3),(5,4),(8,2),(8,3),(5,8),(8,5),(19,2)):
            plan(build(k,t))
        for k,t in ((5,9),(19,3),(8,6),(5,0),(5,True)):
            with self.assertRaises(ValueError):build(k,t)

    def test_folded_shapes(self):
        try:from optional.shared_x import build,plan
        except ModuleNotFoundError as e:
            if e.name not in ("numpy","onnx","flatbuffers"):raise
            self.skipTest(e.name)
        for k,t in ((8,2),(8,3),(19,1),(8,5),(19,2)):
            plan(build(k,t,True))
        for k,t in ((5,4),(8,1),(8,4),(19,3)):
            with self.assertRaises(ValueError):build(k,t,True)
