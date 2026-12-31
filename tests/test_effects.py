"""Observable effects in the serial interpreter only. No device access."""
import unittest
from tools.dispatch import assemble,simulate


class SerialEffects(unittest.TestCase):
    def test_add_wrap(self):
        for n,want in ((0,0xffffffff),(1,0),(2,1)):
            d=simulate(assemble(f"ADD target=2 immediate=0xffffffff\nADD mode=1 target=2 immediate={n}\nEXIT"))
            self.assertEqual(d["registers"][2],want)

    def test_ldi(self):
        for v in (0,0x80000000,0xffffffff):
            d=simulate(assemble(f"LDI eu=1 address=85 value={v}\nEXIT"))
            self.assertEqual(d["descriptors"],{"CONV0":{85:v}})

    def test_partial_mv_range(self):
        for start in (0,1):
            d=simulate(assemble("ADD target=0 immediate=51\nADD target=1 immediate=34\n"
                                f"MV eu=1 reg={start} address=85 mask=0xffffffff\nEXIT"))
            self.assertEqual(d["descriptors"],{"CONV0":{85:51-17*start}})

    def test_word_address_and_guards(self):
        for offset in (0,1):
            initial={12:6,16:17,20:18,24:19,28:23,32:33,36:9}
            d=simulate(assemble("ADD target=0 immediate=16\n"
                                f"LDM base=0 reg=2 offset_words={offset} count_minus_one=1\n"
                                "STM base=0 reg=2 offset_words=3 count_minus_one=1\nEXIT"),initial=initial)
            self.assertEqual(d["registers"][2:4],[17+offset,18+offset])
            self.assertEqual(d["memory"],{**initial,28:17+offset,32:18+offset})

    def test_sync_threshold(self):
        for n in (6,7,8):
            words=assemble(f"SYNC index=3 value={n}\nSYNC wait=1 index=3 value=7\nEXIT")
            if n==6:
                with self.assertRaisesRegex(ValueError,"blocked on local sync"):
                    simulate(words)
            else:
                self.assertEqual(simulate(words)["signals"],{3:n})

    def test_wait_scope(self):
        self.assertEqual(simulate(assemble("WAIT\nEXIT"))["counts"],{"WAIT":1,"EXIT":1})
        for mask in (1,2,128,255):
            with self.assertRaisesRegex(ValueError,"unsupported wait mask"):
                simulate(assemble(f"WAIT disable={mask}\nEXIT"))
