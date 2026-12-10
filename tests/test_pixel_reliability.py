"""Test independent construction, finite gradients, and four-head integration."""
import unittest
import torch
from lib.networks import EMCADNet
from lib.pixel_reliability import PixelReliabilityFusion, reliability_loss, train_forward

class PixelFusionTests(unittest.TestCase):
    def test_binary_multiclass(self):
        for k in (1,4,9):
            for size in ((1,1),(17,19)):
                m = PixelReliabilityFusion(k)
                xs = [torch.randn(2,k,*size,requires_grad=True) for _ in range(4)]
                y = m(xs)
                self.assertEqual(y.shape,xs[-1].shape)
                self.assertTrue(torch.isfinite(y).all())
                y.square().mean().backward()
                for p in [*xs,*m.parameters()]:
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(torch.isfinite(p.grad).all())
                with torch.no_grad():
                    same = [xs[-1]] * 4
                    actual = m(same)
                    if k == 1:
                        torch.testing.assert_close(actual.sigmoid(),same[0].sigmoid(),atol=2e-6,rtol=1e-5)
                    else:
                        torch.testing.assert_close(actual.softmax(1),same[0].softmax(1),atol=2e-6,rtol=1e-5)

    def test_supervised_quality(self):
        for k in (1, 4, 9):
            m = PixelReliabilityFusion(k)
            xs = [torch.randn(2, k, 9, 11, requires_grad=True) for _ in range(4)]
            out, aux = m(xs, return_aux=True)
            target = torch.randint(0, max(k, 2), (2, 9, 11))
            loss = reliability_loss(aux, target)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            # Detached target/evidence: only the scorer gets quality-loss gradients.
            self.assertTrue(all(x.grad is None for x in xs))
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in m.reliability.parameters()))
            with torch.no_grad():
                torch.testing.assert_close(out, m(xs), atol=0, rtol=0)

    def test_four_modes(self):
        torch.set_num_threads(1)
        for k in (1,4,9):
            for a in (0,1):
                models = []
                for b in (0,1):
                    torch.manual_seed(2222)
                    model = EMCADNet(num_classes=k,encoder="pvt_v2_b0",pretrain=False,
                                     research_flags={"DySample":a,"PixelReliability":b}).eval()
                    self.assertEqual(hasattr(model,"research_pair"),bool(a))
                    self.assertEqual(hasattr(model,"pixel_reliability"),bool(b))
                    if models:
                        for name, v in models[0].state_dict().items():
                            torch.testing.assert_close(v,model.state_dict()[name],rtol=0,atol=0)
                    models.append(model)
                x = torch.randn(2,1,64,64)
                raw, fused = [m(x) for m in models]
                self.assertEqual(len(fused),4)
                for r,f in zip(raw[:3],fused[:3]):
                    torch.testing.assert_close(r,f,rtol=0,atol=0)
                for f in fused:
                    self.assertEqual(f.shape,(2,k,64,64))
                    self.assertTrue(torch.isfinite(f).all())
                fused[-1].square().mean().backward()
                for p in models[-1].pixel_reliability.parameters():
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(torch.isfinite(p.grad).all())
                clone = EMCADNet(num_classes=k,encoder="pvt_v2_b0",pretrain=False,
                                 research_flags={"DySample":a,"PixelReliability":1})
                clone.load_state_dict(models[-1].state_dict(),strict=True)

if __name__ == "__main__":
    unittest.main()
