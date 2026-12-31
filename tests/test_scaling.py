import unittest
from tools.scaling import fit


class ScalingTest(unittest.TestCase):
    def test_recover(self):
        a=fit(9,5,3)
        self.assertEqual((a["fixed_ms"],a["parallel_ms"],a["predicted_two_ms"]),(1,8,5))
        self.assertEqual(a["residual_pct"],0)
        self.assertEqual(fit(9,4,3)["residual_pct"],-20)

    def test_outside_model(self):
        self.assertFalse(fit(1,2,3)["nonnegative_terms"])
        self.assertFalse(fit(1,.5,.2)["nonnegative_terms"])
        for x in [0,-1,False,None,float("inf"),float("nan")]:
            self.assertRaises(ValueError,fit,4,x,1)
