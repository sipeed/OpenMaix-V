import numpy as np

class Switch:
    inputs=[('flag',6,[1]),('X',3,[256,256]),('W',3,[256,256])]
    outputs=[('Y',3,[256,256])]
    def __init__(self,stale):
        self.stale=stale
        self.mats=None

    def run(self,data):
        values=(data['X'],data['W'])
        if self.mats is None: self.mats=values
        if self.mats!=values:raise ValueError('inputs changed')
        a=np.frombuffer(data['X'],dtype='<f4').reshape(256,256)
        if int.from_bytes(data['flag'],'little') and not self.stale:
            w=np.frombuffer(data['W'],dtype='<f4').reshape(256,256)
            a=a@np.linalg.matrix_power(w,32)
        return {'Y':a.tobytes()}

def load(data):
    if data in (b'switch-good',b'switch-stale'):return Switch(data==b'switch-stale')
