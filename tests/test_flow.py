import unittest
import struct
from pathlib import Path
from tools.flowasm import link,encode,decode,listing,OPS
from tools.flowsim import run,Stopped
from tools.control import pack,unpack,eu_name,fields

EX=Path(__file__).resolve().parents[1]/"examples"/"flow"


class TestFlow(unittest.TestCase):
    def test_fields(self):
        for op,(n,_) in OPS.items():
            for j in range(8,64):
                word=(1<<j)|n
                self.assertEqual(pack(**unpack(word)),word)
            for k,_,mask in fields(op):
                sample=unpack(n)
                sample["values"][k]=mask+1
                with self.assertRaises(ValueError):
                    pack(**sample)
        self.assertEqual(eu_name(9),"SDMA0")
        with self.assertRaises(ValueError):
            unpack(255)

    def test_vectors(self):
        self.assertEqual(pack("LDI",dict(eu=3,address=18,value=305419896)),0x12345678001203a1)
        self.assertEqual(unpack(0x20a8)["values"]["count_minus_one"],1)
        self.assertEqual(unpack(0x1a2)["values"]["wait"],1)
        self.assertEqual(unpack(0x1a7)["values"]["count_minus_one"],1)
        self.assertEqual(unpack(0x100)["other"],256)

    def test_pair(self):
        progs=[link((EX/(n+".flow")).read_text()) for n in ("send","receive")]
        for p in progs:
            self.assertEqual(decode(encode(p)),p)
            self.assertEqual(link("\n".join(listing(p))),p)
        out=run(progs)
        self.assertEqual(out["memory"],{8:42})
        self.assertEqual(out["registers"][1][3],42)
        self.assertEqual(out["cycles"],20)
        self.assertEqual(set(e['name'] for e in out['events'] if e['unit']!='stall'),set(OPS))
        self.assertEqual(out['permits'][2],0)
        self.assertEqual(out['interrupts'],[3])
        self.assertEqual(run(progs,costs={"LDM":7})["cycles"],24)

    def test_link_and_branch(self):
        for value,want in [(0,0),(1,55)]:
            code=link(f"LDI r1 {value}\nBRANCH_Z r1 end", "LDI r2 55\nend: EXIT\nNOP")
            out=run([code])
            self.assertEqual(out["registers"][0][2],want)
            self.assertNotIn('NOP',[e['name'] for e in out['events']])
        self.assertEqual(run([link('LDI r0 -1\nADD r0 r0 1\nEXIT')])['registers'][0][0],0)

    def test_rejections(self):
        for source in ["", "A: NOP\nA: EXIT","JUMP missing","ADD r16 r0 0","unknown","NOP 5",
                       "SEMAPHORE 2 0","SLEEP 0","JUMP 1","STM r0 -1","LDI r0 2147483648"]:
            with self.assertRaises(ValueError):
                link(source)
        code=encode(link("NOP\nEXIT"))
        for bad in [b"",code[:-1],code+b"0",code[:12]+b"\xff"+code[13:],code[:13]+b"\x01"+code[14:]]:
            with self.assertRaises(ValueError):
                decode(bad)

    def test_deadlock(self):
        for source in ["WAIT 1 1","WAIT_AUTH 3","SEMAPHORE 0 -1","LDM r0 12","NOP","JUMP 0"]:
            with self.assertRaises(Stopped):
                run([link(source)],limit=7)
        for a,b in [("BARRIER 1","BARRIER 2"),("STM r0 8","STM r1 8")]:
            with self.assertRaises(Stopped):
                run([link(a),link(b)])
