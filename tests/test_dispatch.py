import unittest
from pathlib import Path
from tools.dispatch import assemble,disassemble,little_endian,simulate
from tools.control import fields,unpack
from tools.flowasm import OPS

SOURCE=(Path(__file__).resolve().parents[1]/"examples/flow/branch.ctrl").read_text()


class DispatcherTest(unittest.TestCase):
    def test_words(self):
        words=assemble("LDI eu=3 address=18 value=0x12345678\nEXIT")
        self.assertEqual(little_endian(words).hex(),"a103120078563412ad00000000000000")
        for op in OPS:
            line=op+" "+" ".join(f"{k}={m}" for k,_,m in fields(op))
            program=assemble(line)
            self.assertEqual(assemble(*disassemble(program)),program)
            self.assertEqual(unpack(program[0])["other"],0)

    def test_branch(self):
        for arg,want,path in [(22,42,6),(0xffffffec,99,8)]:
            text=SOURCE.replace("immediate=22",f"immediate={arg}")
            words=assemble(*text.split("zero:")[:1],"zero:"+text.split("zero:")[1])
            out=simulate(words)
            self.assertEqual(out["descriptors"]["TENG0"][12],want)
            self.assertEqual(out["memory"][16],(20+arg)&0xffffffff)
            self.assertEqual(out["counts"]["NOP"],1)
            self.assertEqual(words.count(0),2)
            self.assertEqual(out["events"][6]["pc"],path)

    def test_multiload(self):
        code="ADD target=0\nLDM reg=2 count_minus_one=1\nMV reg=2 count_minus_one=1 eu=1 address=10 mask=0xffffffff\nEXIT"
        out=simulate(assemble(code),initial={0:7,4:10})
        self.assertEqual(out["descriptors"]["CONV0"],{10:7,11:10})

    def test_invalid(self):
        for text in ["JUMP offset=@bad","x: NOP\nx: EXIT","ADD target=1 target=2",
                     "LDI missing=1","BRANCH_Z offset=@end\nend:", "LDI value=-1",
                     "loop: NOP\nBRANCH_Z offset=@loop","JUMP forward=1 offset=@x\nx: EXIT"]:
            with self.assertRaises(ValueError):
                assemble(text)
        for text in ["ADD mode=3", "NOP", "SYNC wait=1","WAIT disable=1","LDM",
                     "ADD target=0\nloop: JUMP offset=@loop","LDI eu=22","MV reg=32 mask=0xffffffff",
                     "ADD target=0 immediate=1\nSTM reg=0 base=0","INTERRUPT"]:
            with self.assertRaises(ValueError):
                simulate(assemble(text+"\nEXIT" if text!="NOP" else text),limit=30)

    def test_opaque(self):
        with self.assertRaises(ValueError):
            simulate([0x100,0xad])
        with self.assertRaises(ValueError):
            list(disassemble([0x100]))
