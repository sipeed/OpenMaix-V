import hashlib
import json
from pathlib import Path
import shutil
import struct
import tempfile
import unittest

from check_cache import audit, KV, STATIC, TARGET


class CacheTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.ref = Path(temp.name)/"ref"
        self.actual = Path(temp.name)/"actual"
        self.ref.mkdir()
        hashes = {}

        def save(stem,values):
            raw=struct.pack(f"<{len(values)}f",*values)
            name=stem+".f32le"
            (self.ref/name).write_bytes(raw)
            hashes[name]=hashlib.sha256(raw).hexdigest()

        for i,token in enumerate(TARGET):
            for name,size in STATIC.items():
                save(f"{i}_in_{name}",[0 if j<i or j==7 else -10000 for j in range(8)]
                     if name=="mask" else [i]*size)
            for k,name in enumerate(KV):
                save(f"{i}_in_past_{name}",[j+k+1 if j<i else 0 for j in range(7) for _ in range(32)])
                save(f"{i}_out_{name}",[i+k+1]*32)
            save(f"{i}_out_logits",[int(j==token) for j in range(512)])
        (self.ref/"manifest.json").write_text(json.dumps(dict(origin="onnx_cpu_decode",sha256=hashes)))
        shutil.copytree(self.ref,self.actual)

    def test_feedback(self):
        self.assertTrue(audit(self.ref,self.actual,0)["ok"])
        y = self.actual/"0_out_key0.f32le"
        y.write_bytes(struct.pack("<32f",*([3.]*32)))
        with self.assertRaisesRegex(ValueError,"1_in_past_key0 row 0"):
            audit(self.ref,self.actual)
        for i in range(1,8):
            x = self.actual/f"{i}_in_past_key0.f32le"
            x.write_bytes(y.read_bytes()+x.read_bytes()[128:])
        self.assertTrue(audit(self.ref,self.actual)["ok"])
        self.assertFalse(audit(self.ref,self.actual,1)["ok"])

    def test_wrong_token(self):
        p = self.actual/"3_out_logits.f32le"
        p.write_bytes(bytes(2048))
        r = audit(self.ref,self.actual)
        self.assertFalse(r["ok"])
        self.assertEqual(r["steps"][-1]["step"],3)

    def test_malformed(self):
        p = self.actual/"0_in_mask.f32le"
        for bad in (bytes(32), bytes(31), struct.pack("<f",float("inf"))+bytes(28)):
            p.write_bytes(bad)
            with self.assertRaises(ValueError):
                audit(self.ref,self.actual)
