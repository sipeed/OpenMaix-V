import importlib.util,unittest
from unittest.mock import patch

@unittest.skipUnless(all(importlib.util.find_spec(x) for x in ('flatbuffers','onnx','numpy')),'optional packages')
class DoubleLoad(unittest.TestCase):
    def test_shared(self):
        import onnx
        from optional.shared_x import build
        from optional.device_backend import DeviceProgram
        from optional import qwen_backend
        for n,t,r in ((5,2,False),(19,1,True)):
            for double in (False,True):
                image=build(n,t,r,double_buf=double)
                DeviceProgram(image)
                with patch.object(qwen_backend,'Linear') as fast:
                    qwen_backend.load(image)
                    fast.assert_called_once()
                    self.assertEqual(fast.call_args.args[:4],(image,n,'shared',t))
                changed=onnx.load_model_from_string(image)
                changed.doc_string='not the generated model'
                with self.assertRaisesRegex(ValueError,'canonical stream'):
                    DeviceProgram(changed.SerializeToString())
