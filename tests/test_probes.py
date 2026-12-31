import unittest
from tools.probes import experiment,handshake
from tools.dispatch import assemble
from tools.control import pack,unpack


class ProbeTest(unittest.TestCase):
    def test_each_pair(self):
        data=experiment()
        self.assertFalse(data["hardware"])
        self.assertEqual({r["name"] for r in data["tests"]},set(
            "NOP JUMP BRANCH_Z STM EXIT SLEEP INTERRUPT WAIT_AUTH BARRIER SEMAPHORE".split()))
        for row in data["tests"]:
            a,b=row["trials"]
            self.assertNotEqual(a["measured"],b["measured"])
            for t in (a,b):
                for source,words in zip(t["sources"],t["words"],strict=True):
                    cmd=assemble(source)
                    self.assertEqual(tuple(int(w,16) for w in words),cmd)
                    for word in cmd:
                        self.assertEqual(pack(**unpack(word)),word)
                for step in t["events"]:
                    word=int(t["words"][step["core"]][step["pc"]],16)
                    self.assertEqual(unpack(word)["op"],step["name"])

    def test_limit(self):
        blocked=handshake([assemble("WAIT_AUTH units=1\nEXIT")],grant=0,limit=3)
        self.assertEqual((blocked["status"],blocked["pc"],blocked["cycles"]),("limit",[0],3))
        for bad in ["SEMAPHORE","LDI","NOP"]:
            with self.assertRaises(ValueError):
                handshake([assemble(bad)])

    def test_semaphore_direction(self):
        # Untagged mode posts. Setting bit 8 changes the operation to wait.
        post=0x00000203000000af
        wait=post|0x100
        self.assertEqual(assemble("SEMAPHORE shared=1 index=3 mode=0"),(post,))
        self.assertEqual(assemble("SEMAPHORE shared=1 index=3 mode=1"),(wait,))
        self.assertEqual(handshake([[post,0xad]])["slots"],{3:1})
        self.assertEqual(handshake([[wait,0xad]])["status"],"limit")
        pair=handshake([[wait,0xad],[post,0xad]])
        self.assertEqual(pair["slots"],{3:0})
        self.assertEqual(pair["status"],"exited")

    def test_wait_mask_and_delay(self):
        self.assertEqual(assemble("WAIT_AUTH units=5"),(0x5aa,))
        self.assertEqual(assemble("SLEEP delay_minus_one=2"),(0x2000000a4,))
        self.assertEqual(handshake([[0x5aa,0xad]],grant=4)["status"],"limit")
        self.assertEqual(handshake([[0x5aa,0xad]],grant=7)["status"],"exited")
