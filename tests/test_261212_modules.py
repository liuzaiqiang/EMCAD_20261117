import unittest
import io
import torch
from lib.research_module1 import Module1
from lib.research_module2 import Module2


class ResearchModulesTest(unittest.TestCase):
    def test_modules(self):
        for channels, classes, h, w in [(128,9,28,28),(32,1,13,17),(64,4,16,20),(8,1,2,3)]:
            for first in (True, False):
                with self.subTest(shape=(channels,classes,h,w), module1=first):
                    m = Module1(channels) if first else Module2(channels, classes)
                    x = torch.randn(2, channels, h, w, requires_grad=True)
                    p = torch.randn(2, classes, h, w, requires_grad=True)
                    y = m(x) if first else m(x,p)
                    self.assertEqual(y.shape, x.shape if first else p.shape)
                    self.assertTrue(torch.isfinite(y).all())
                    y.square().mean().backward()
                    self.assertIsNotNone(x.grad)
                    self.assertTrue(torch.isfinite(x.grad).all())
                    for v in m.parameters():
                        self.assertIsNotNone(v.grad)
                        self.assertTrue(torch.isfinite(v.grad).all())
                    if not first:
                        self.assertIsNotNone(p.grad)
                        self.assertTrue(torch.isfinite(p.grad).all())
                    m.eval()
                    buf = io.BytesIO()
                    torch.save(m.state_dict(), buf)
                    buf.seek(0)
                    other = Module1(channels) if first else Module2(channels, classes)
                    other.load_state_dict(torch.load(buf, map_location="cpu"), strict=True)
                    other.eval()
                    with torch.no_grad():
                        self.assertTrue(torch.equal(m(x) if first else m(x,p), other(x) if first else other(x,p)))


if __name__ == "__main__":
    unittest.main()
