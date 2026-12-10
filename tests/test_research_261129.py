"""CPU tests for original decoder and the optional content-aware upsampler."""
import unittest
import torch
from lib.networks import EMCADNet
from lib.research_261129 import DySample

class ResearchSmoke(unittest.TestCase):
    def test_upsampling(self):
        for c in (3, 32, 64):
            m = DySample(c)
            x = torch.randn(2,c,7,11,requires_grad=True)
            y = m(x)
            self.assertEqual(y.shape,(2,c,14,22))
            y.square().mean().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            for p in m.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())

    def test_model(self):
        torch.set_num_threads(1)
        for classes in (1,4,9):
            for enabled in (0,1):
                flags = {"DySample": enabled, "PixelReliability": 0}
                m = EMCADNet(num_classes=classes,encoder="pvt_v2_b0",pretrain=False,research_flags=flags)
                x = torch.randn(2,1 if classes>1 else 3,64,64)
                out = m(x,mode="train")
                self.assertEqual(len(out),4)
                self.assertTrue(all(z.shape==(2,classes,64,64) for z in out))
                self.assertEqual(hasattr(m,"research_pair"),bool(enabled))
                sum(z.float().square().mean() for z in out).backward()
                if enabled:
                    for p in m.research_pair.parameters():
                        self.assertIsNotNone(p.grad)
                        self.assertTrue(torch.isfinite(p.grad).all())
                clone = EMCADNet(num_classes=classes,encoder="pvt_v2_b0",pretrain=False,research_flags=flags)
                clone.load_state_dict(m.state_dict(),strict=True)
                m.eval()
                with torch.no_grad():
                    self.assertTrue(all(torch.isfinite(z).all() for z in m(x)))

if __name__ == "__main__":
    unittest.main()
