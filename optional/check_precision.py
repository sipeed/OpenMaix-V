"""Regression hashes for K64, verified against board outputs on 2026-12-31."""
import hashlib
from .precision_cases import inputs
from .precision_pairs import cases
from .project_idma import build
from .device_sim import plan,evaluate

EXPECTED={
    'cancel':'fabb97b76dae03eab000bc6a4dfd15b6c976f4a88ad28d51150d6cc4008b22b0',
    'flat':'1fdb1fbddc4489e8814ddb6501e7f0ccfa3e10cf962ffe91fee4712c7079dee2',
    'fresh':'ded81505b5184cecda50eeffd20c32a9479fc59da5a205b788d74ed0056ea796',
    'place':'9867e6955bae72225ca17fdd1b881ce4c461a1c8dd56d3e1cf03abcd4fa68e56',
    'spread':'9afcfcff446579c510873c6637aab8e13a360cc5f791b4b0194f3d85f9353393',
    'far':'9af7e76a0bc3f0f15b4f8bf568c9e760db95cb9ad747eaff0275742774f48f32',
    'fraction':'cb1b344109cb03baca41dabaeb9b8b66cd8d0ec35f3050fce527a7f35d458833',
    'mixed':'43feff628363ee6746d57f37133c539954214d4e6f6a127a6b9866ff0bd72445',
    'near':'a8e65c7c129508258d541e223ba31bb5001594cf5c116ee4c99ce3b632876858',
    'single':'86a97baaf14dbea353c722678b9aafcd68d08adc9a90e3e76f98ceb78e06d3d7',
    'swap':'a8e65c7c129508258d541e223ba31bb5001594cf5c116ee4c99ce3b632876858',
}

if __name__=='__main__':
    prog=plan(build(64))
    rows=dict([*inputs(),*cases()])
    if rows.keys()!=EXPECTED.keys():raise ValueError('incomplete cases')
    for name,x in rows.items():
        result=evaluate(prog,x)
        if hashlib.sha256(result).hexdigest()!=EXPECTED[name]:raise ValueError(name)
        print(name,len(result),'bytes match')
