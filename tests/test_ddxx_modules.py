"""CPU synthetic validation; no data, pretrained weights, or GPU needed."""
import unittest
import io
import copy
import torch
from torch import nn
from lib.ddxx_module1 import Module1
from lib.ddxx_module2 import Module2
from lib.networks import EMCADNet
from lib.ddxx_options import DEFAULTS

class TestDDXX(unittest.TestCase):
    def inspect(self, m, args):
        for mode in [True,False]:
            m.train(mode)
            y=m(*args)
            self.assertEqual(y.shape,args[0].shape)
            self.assertTrue(torch.isfinite(y).all())
        m.train()
        m.zero_grad()
        y=m(*args)
        y.square().mean().backward()
        for name,p in m.named_parameters():
            self.assertIsNotNone(p.grad,name)
            self.assertTrue(torch.isfinite(p.grad).all(),name)
        state=io.BytesIO()
        torch.save(m.state_dict(),state)
        state.seek(0)
        m2=copy.deepcopy(m)
        m2.load_state_dict(torch.load(state,weights_only=True),strict=True)
        m.eval(); m2.eval()
        torch.testing.assert_close(m(*args),m2(*args),rtol=0,atol=0)

    def test_independent(self):
        for h,w in [(8,12),(12,16)]:
            m=Module1((8,12,16,24),4)
            self.inspect(m,(torch.randn(2,8,h,w),torch.randn(2,12,h//2,w//2),torch.randn(2,16,h//4,w//4)))
            for k,c in [(1,3),(4,1),(9,1)]:
                m=Module2(k)
                self.inspect(m,(torch.randn(2,k,4*h,4*w),torch.randn(2,k,h,w),torch.randn(2,c,4*h,4*w)))

    def test_network(self):
        # B0, 64x64: valid SR ratio for PVT and four full outputs.
        kwargs=dict(encoder="pvt_v2_b0",pretrain=False,num_classes=4)
        torch.manual_seed(10)
        base=EMCADNet(**kwargs)
        expected=base.eval()(torch.ones(1,1,64,64))
        for a,b in [(0,0),(1,0),(0,1),(1,1)]:
            torch.manual_seed(10)
            model=EMCADNet(**kwargs,research=dict(DEFAULTS,use_module1=a,use_module2=b))
            self.assertEqual(hasattr(model,"ddxx_module1"),bool(a))
            self.assertEqual(hasattr(model,"ddxx_module2"),bool(b))
            if not(a or b):
                self.assertEqual(list(base.state_dict()),list(model.state_dict()))
                model.load_state_dict(base.state_dict(),strict=True)
                actual=model.eval()(torch.ones(1,1,64,64))
                for x,y in zip(expected,actual):
                    torch.testing.assert_close(x,y,rtol=0,atol=0)
            else:
                model.train()
                opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
                ys=model(torch.randn(2,1,64,64))
                self.assertEqual(len(ys),4)
                self.assertTrue(all(y.shape==(2,4,64,64) for y in ys))
                sum(y.square().mean() for y in ys).backward()
                for name,p in model.named_parameters():
                    if name.startswith("ddxx_"):
                        self.assertIsNotNone(p.grad,name)
                        self.assertTrue(torch.isfinite(p.grad).all(),name)
                opt.step()
                model.load_state_dict(model.state_dict(),strict=True)

if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
