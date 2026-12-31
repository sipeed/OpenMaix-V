"""End-to-end loopback test. Run from the repo root via python3 client/test_tile_link.py."""
from pathlib import Path
import json
import tempfile
import subprocess
import sys
import struct
from client import Device,NpuError

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def make(path,fixture,config):
    doc=dict(rows=len(fixture["x"]),weight=fixture["weight"],bias=fixture["bias"],source=config)
    path.write_bytes(b"MV-TILES-V1\n"+json.dumps(doc).encode())


def test(port,folder):
    config=(ROOT/"examples/flow/projection.tile").read_text()
    case=json.loads((ROOT/"examples/linear.json").read_text())
    make(folder/"first.mv",case,config)
    make(folder/"second.mv",dict(x=[[0,0]]*2,weight=[[1,1]],bias=[1]),config)
    make(folder/"small.mv",case,config.replace("ocm=64","ocm=27"))
    peer=Device(f"127.0.0.1:{port}",timeout=5)
    try:
        try:
            peer.load(folder/"small.mv")
        except NpuError as ex:
            if "budget" not in str(ex):
                raise
        else:
            raise ValueError("unexpected acceptance")
        a=peer.load(folder/"first.mv")
        b=peer.load(folder/"second.mv")
        b.join("X",a,"Y")
        raw=struct.pack("<6f",*sum(case["x"],[]))
        x=a.run({"X":raw},calls=3)["Y"].tolist()
        if x!=case["expected"] or a.differ:
            raise ValueError("wrong projection")
        times=peer.series([a,b],rounds=4)
        first=b.run(calls=0)["Y"].tolist()
        a.run({"X":bytes(24)})
        second=b.run()["Y"].tolist()
        if first!=[[-1],[9]] or second!=[[1],[1]] or len(times)!=4:
            raise ValueError("stale or incorrect chained output")
        print(json.dumps(dict(origin="local_sim",projection=x,joined=first,changed=second,rounds=len(times))))
    finally:
        peer.close()


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        cmd=[sys.executable,"-B",str(HERE/"stand_in.py"),"--port","0","--folder",tmp,
             "--with",str(HERE/"tile_backend.py")]
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,text=True) as process:
            try:
                line=process.stdout.readline().strip()
                if not line.startswith("ready on 127.0.0.1:"):
                    raise RuntimeError("stand-in startup failed")
                test(int(line.rsplit(":",1)[1]),Path(tmp))
            finally:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
