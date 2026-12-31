import unittest
import importlib.util
from tools.idma import crc,encode,program,load
from tools.projection import compile_tile
import struct

class Loader(unittest.TestCase):
    def test_crc(self):
        self.assertEqual(crc(b'123456789'),0x0376e6e7)
    def test_lengths(self):
        for n in (1,127,128,129,255,256,257):
            coded=encode(bytes(n))
            self.assertEqual(len(coded),n+(n+127)//128)
    def test_corrupt(self):
        lanes,sections=program(compile_tile(64))
        payload=bytearray(struct.pack('<%dQ'%len(sections),*sections))
        mem={}
        load(lanes[0],payload,0,mem)
        load(lanes[1],payload,1,mem)
        self.assertTrue(0x800 in mem and 0xbc00 in mem)
        payload[8]^=1
        with self.assertRaisesRegex(ValueError,'packed CRC'):
            load(lanes[0],payload,0,{})
        with self.assertRaises(ValueError):
            load(lanes[1],payload,0,{})

@unittest.skipUnless(all(importlib.util.find_spec(x) for x in ('flatbuffers','onnx','numpy')),'optional packages')
class Device(unittest.TestCase):
    def test_lowbit(self):
        from optional.check_lowbit import case
        for name in ('s8','fp4','g16','g128'):
            with self.subTest(name=name):
                case(name,256)
        from optional.check_group_round import check
        check(graph=True)
        from optional.check_double_buf import check as check_dbuf
        check_dbuf(shapes=((5,1,False),(5,2,False),(8,5,True),(19,2,True)))

    def test_actual_words(self):
        from optional.project_idma import build
        from optional.device_sim import plan,evaluate
        from optional.project_test import packed,reference
        import numpy as np
        for k in (64,192):
            data=packed(np.arange(k),np.eye(128,k))
            op=plan(build(k))
            self.assertEqual(evaluate(op,data),reference(data,k).tobytes())
            with self.assertRaises(ValueError):
                evaluate(op,data[32:])
            op[2][2][0][5]=0x90000
            self.assertRaises((KeyError,ValueError),evaluate,op,data)
