import unittest,math
from tools.weight_lut import E2M1,decode,unpack


class Lookup(unittest.TestCase):
    def test_all_finite_and_specials(self):
        nums=[decode(c) for c in range(256)]
        self.assertEqual([i for i,x in enumerate(nums) if math.isnan(x)],[127,255])
        for i in range(127):
            self.assertEqual(nums[i],-nums[128+i])
            if i:self.assertGreater(nums[i],nums[i-1])
        self.assertEqual(math.copysign(1,nums[128]),-1)
        self.assertEqual((nums[1],nums[8],nums[56],nums[126]),(2**-9,2**-6,1,448))

    def test_all_pairs(self):
        levels=[0,.5,1,1.5,2,3,4,6]
        levels+= [-x for x in levels]
        out=unpack(bytes(range(256)),E2M1,[56]*32)
        for i in range(256):
            self.assertEqual(out[2*i:2*i+2],[levels[i%16],levels[i//16]])

    def test_scale_and_replacement(self):
        p=bytes([0x21]*16)
        a=unpack(p,E2M1,[48,64],.5)
        self.assertEqual(a,[.125,.25]*8+[.5,1]*8)
        b=unpack(p,[0,64,*E2M1[2:]],[48,64],.5)
        self.assertEqual(b[1::2],a[1::2])
        self.assertEqual(b[::2],[.5]*8+[2]*8)

    def test_reject(self):
        for args in [(b'1',E2M1,[56]),(bytes(8),E2M1,[127]),(bytes(8),E2M1,[184]),
                     (bytes(8),[255]*16,[0]),(bytes(8),E2M1,[0],math.inf)]:
            with self.assertRaises(ValueError):unpack(*args)
